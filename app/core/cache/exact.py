"""Exact response cache: in-process LRU with TTL (CLAUDE.md §7). Semantic lookup is added in M5
behind the same `lookup`/`store` surface.

- One entry per tier that produced it; `lookup` returns the highest-quality live entry, and the
  decision engine uses it only if that quality meets what the query's complexity requires.
- Scope is part of the key: per-user answers are stored under scope=user_id and never served to
  another scope.
- `index_version` is part of the key, so bumping it (on reindex) invalidates everything at once.
- Admission (non-truncated outputs only) is the caller's job; this class stores what it is given.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

from app.core.cache.keys import cache_key

TIERS = ("remote", "local")  # lookup order only; the best quality wins regardless


@dataclass(frozen=True)
class CacheEntry:
    response: str
    quality: int
    tier: str
    created_at: float
    expires_at: float


@dataclass(frozen=True)
class CacheHit:
    entry: CacheEntry
    level: str  # "exact" | "semantic"
    key: str
    similarity: float | None = None


class ExactCache:
    def __init__(
        self, max_entries: int = 5000, ttl_s: float = 24 * 3600, index_version: str = "0",
        clock=time.time,
    ) -> None:
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._max = max_entries
        self._ttl = ttl_s
        self._clock = clock
        self.index_version = index_version

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(
        self, query: str, scope: str, messages: list[dict[str, str]] | None = None,
    ) -> CacheHit | None:
        now = self._clock()
        best: CacheHit | None = None
        for tier in TIERS:
            key = cache_key(query, scope, self.index_version, tier, messages)
            entry = self._entries.get(key)
            if entry is None:
                continue
            if entry.expires_at <= now:
                del self._entries[key]
                continue
            self._entries.move_to_end(key)
            if best is None or entry.quality > best.entry.quality:
                best = CacheHit(entry, "exact", key)
        return best

    def store(
        self, query: str, scope: str, tier: str, response: str, quality: int,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        now = self._clock()
        key = cache_key(query, scope, self.index_version, tier, messages)
        self._entries[key] = CacheEntry(response, quality, tier, now, now + self._ttl)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)
        return key

    def bump_index_version(self, version: str) -> None:
        """Reindex happened: every existing key becomes unreachable; drop them to free memory."""
        self.index_version = version
        self._entries.clear()
