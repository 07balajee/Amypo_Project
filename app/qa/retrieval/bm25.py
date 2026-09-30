"""BM25 over chunks (rank-bm25, Okapi). In memory: ~150 chunks build in milliseconds, so it is
rebuilt from the `chunks` table on startup and reindex instead of being persisted."""
from __future__ import annotations

from rank_bm25 import BM25Okapi

from app.qa.retrieval.text import content_words


class BM25Index:
    def __init__(self, chunk_ids: list[str], texts: list[str]) -> None:
        self._ids = chunk_ids
        # rank-bm25 divides by the corpus size; an empty corpus is handled in search().
        self._bm25 = BM25Okapi([content_words(t) or ["_"] for t in texts]) if texts else None

    def __len__(self) -> int:
        return len(self._ids)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top-k (chunk_id, score), best first; only chunks sharing at least one query term."""
        terms = content_words(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self._ids[i], float(scores[i])) for i in ranked[:k] if scores[i] > 0]
