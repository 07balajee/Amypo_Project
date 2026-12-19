"""In-flight request coalescing (single-flight) for concurrent identical & paraphrased queries.

When multiple students ask the same question (or a close semantic paraphrase in the same
`user_scope`) before the first generation finishes and warms the cache, followers await the
leader's in-flight `Future` instead of stampeding the local/remote llama.cpp slots.

Lazy embedding: the first request in a scope pays 0 ms (no embed call). An embedding call is
made only when a second concurrent request arrives in the same `user_scope` and misses exact
matching. Never coalesces across scopes, when `messages` is supplied, or on `dry_run`.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import numpy as np

from app.core.cache.keys import normalize, query_hash
from app.core.embed import Embedder, EmbedderError

log = logging.getLogger(__name__)


@dataclass
class InFlightEntry:
    key: str
    query: str
    scope: str
    max_tokens: int
    required_quality: int
    vector: np.ndarray | None
    future: asyncio.Future


class RequestCoalescer:
    """Single-flight registry keyed by (normalized query hash, scope) + lazy semantic match."""

    def __init__(self, embedder: Embedder | None = None, semantic_threshold: float = 0.92) -> None:
        self._embedder = embedder
        self.semantic_threshold = semantic_threshold
        self._active: dict[str, InFlightEntry] = {}

    def __len__(self) -> int:
        return len(self._active)

    def _find_exact(self, key: str, max_tokens: int, required_quality: int) -> InFlightEntry | None:
        entry = self._active.get(key)
        if (
            entry is not None
            and not entry.future.done()
            and entry.max_tokens >= max_tokens
            and entry.required_quality >= required_quality
        ):
            return entry
        return None

    def _eligible_peers(self, scope: str, max_tokens: int, required_quality: int) -> list[InFlightEntry]:
        return [
            e for e in self._active.values()
            if (
                e.scope == scope
                and not e.future.done()
                and e.max_tokens >= max_tokens
                and e.required_quality >= required_quality
            )
        ]

    async def acquire(
        self, query: str, scope: str, max_tokens: int, required_quality: int,
    ) -> tuple[InFlightEntry, bool, str | None]:
        """Return `(entry, is_leader, match_level)` where `match_level` is `'exact'|'semantic'|None`."""
        key = f"{query_hash(query)}|{scope}"
        hit = self._find_exact(key, max_tokens, required_quality)
        if hit is not None:
            return hit, False, "exact"

        peers = self._eligible_peers(scope, max_tokens, required_quality)
        q_vec: np.ndarray | None = None
        if peers and self._embedder is not None:
            need_vec = [e for e in peers if e.vector is None]
            texts = [normalize(query)] + [normalize(e.query) for e in need_vec]
            try:
                vecs = await self._embedder.embed_queries(texts)
                q_vec = vecs[0]
                for peer, pvec in zip(need_vec, vecs[1:], strict=True):
                    peer.vector = pvec
            except EmbedderError as exc:
                log.warning("coalescer embedding skipped: %s", exc)

            # Re-check exact match after the async embed call.
            hit = self._find_exact(key, max_tokens, required_quality)
            if hit is not None:
                return hit, False, "exact"

            if q_vec is not None:
                best: InFlightEntry | None = None
                best_sim = -1.0
                for e in self._eligible_peers(scope, max_tokens, required_quality):
                    if e.vector is None:
                        continue
                    sim = float(e.vector @ q_vec)
                    if sim >= self.semantic_threshold and sim > best_sim:
                        best_sim = sim
                        best = e
                if best is not None:
                    return best, False, "semantic"

        loop = asyncio.get_running_loop()
        entry = InFlightEntry(
            key=key,
            query=query,
            scope=scope,
            max_tokens=max_tokens,
            required_quality=required_quality,
            vector=q_vec,
            future=loop.create_future(),
        )
        self._active[key] = entry
        return entry, True, None

    def release(self, entry: InFlightEntry, outcome: object | None = None) -> None:
        if self._active.get(entry.key) is entry:
            del self._active[entry.key]
        if not entry.future.done():
            entry.future.set_result(outcome)
