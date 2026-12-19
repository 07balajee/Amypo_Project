"""Semantic response cache and unified exact+semantic cache wrapper (CLAUDE.md §7).

- Same `scope` and `index_version` isolation as ExactCache: per-user answers cached under
  `scope=user_id` never match another user or `global`, and bumping `index_version` invalidates all
  entries.
- Uses the shared Embedder (`Qwen3-Embedding-0.6B` in Docker, `HashEmbedder` in tests) to embed
  queries with the query instruction prefix and compares L2-normalised vectors by dot product.
- Skips requests that supply `messages` (e.g. Q&A's grounded `[S1]..[S4]` prompt or multi-turn
  histories), since semantic similarity on `query` alone cannot verify identical prompt context.
- Degrades gracefully if the embedding server is unavailable: logs a warning and acts as a miss.
"""
from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from app.core.cache.exact import CacheEntry, CacheHit, ExactCache
from app.core.cache.keys import cache_key, normalize
from app.core.embed import Embedder, EmbedderError

log = logging.getLogger(__name__)


@dataclass
class _SemanticRecord:
    scope: str
    vector: np.ndarray
    entry: CacheEntry


class SemanticCache:
    """In-process scope-partitioned LRU/TTL vector cache over query embeddings."""

    def __init__(
        self,
        embedder: Embedder,
        threshold: float = 0.92,
        max_entries: int = 5000,
        ttl_s: float = 24 * 3600,
        index_version: str = "0",
        clock=time.time,
    ) -> None:
        self._embedder = embedder
        self.threshold = threshold
        self._max = max_entries
        self._ttl = ttl_s
        self.index_version = index_version
        self._clock = clock
        self._entries: OrderedDict[str, _SemanticRecord] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, rec in self._entries.items() if rec.entry.expires_at <= now]
        for k in expired:
            del self._entries[k]

    async def lookup(self, query: str, scope: str) -> CacheHit | None:
        now = self._clock()
        self._evict_expired(now)
        candidates = [(k, rec) for k, rec in self._entries.items() if rec.scope == scope]
        if not candidates:
            return None
        try:
            q_vec = (await self._embedder.embed_queries([normalize(query)]))[0]
        except EmbedderError as exc:
            log.warning("semantic cache lookup skipped (embedder unavailable): %s", exc)
            return None

        best_key: str | None = None
        best_rec: _SemanticRecord | None = None
        best_score: tuple[float, int] = (-1.0, -1)
        best_cos = 0.0
        matrix = np.stack([rec.vector for _, rec in candidates])
        sims = matrix @ q_vec
        for (key, rec), sim in zip(candidates, sims.tolist(), strict=True):
            if sim < self.threshold:
                continue
            # Prefer highest similarity (rounded to 5dp so identical queries prefer higher-quality tier).
            score = (round(float(sim), 5), rec.entry.quality)
            if score > best_score:
                best_score = score
                best_key = key
                best_rec = rec
                best_cos = float(sim)

        if best_key is None or best_rec is None:
            return None
        self._entries.move_to_end(best_key)
        return CacheHit(best_rec.entry, "semantic", best_key, similarity=round(best_cos, 4))

    async def store(
        self, query: str, scope: str, tier: str, response: str, quality: int,
        key: str | None = None,
    ) -> str | None:
        now = self._clock()
        try:
            vec = (await self._embedder.embed_queries([normalize(query)]))[0]
        except EmbedderError as exc:
            log.warning("semantic cache store skipped (embedder unavailable): %s", exc)
            return None

        k = key or cache_key(query, scope, self.index_version, tier)
        entry = CacheEntry(response, quality, tier, now, now + self._ttl)
        self._entries[k] = _SemanticRecord(scope=scope, vector=vec, entry=entry)
        self._entries.move_to_end(k)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)
        return k

    def bump_index_version(self, version: str) -> None:
        self.index_version = version
        self._entries.clear()


class ResponseCache:
    """Two-level cache: fast exact lookup first, then semantic lookup when no `messages` are given."""

    def __init__(self, exact: ExactCache, semantic: SemanticCache | None = None) -> None:
        self.exact = exact
        self.semantic = semantic

    def __len__(self) -> int:
        return len(self.exact)

    async def lookup(
        self, query: str, scope: str, messages: list[dict[str, str]] | None = None,
    ) -> CacheHit | None:
        hit = self.exact.lookup(query, scope, messages)
        if hit is not None:
            return hit
        if self.semantic is not None and not messages:
            return await self.semantic.lookup(query, scope)
        return None

    async def store(
        self, query: str, scope: str, tier: str, response: str, quality: int,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        key = self.exact.store(query, scope, tier, response, quality, messages)
        if self.semantic is not None and not messages:
            await self.semantic.store(query, scope, tier, response, quality, key=key)
        return key

    def bump_index_version(self, version: str) -> None:
        self.exact.bump_index_version(version)
        if self.semantic is not None:
            self.semantic.bump_index_version(version)
