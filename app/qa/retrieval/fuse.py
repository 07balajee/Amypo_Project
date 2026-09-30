"""Reciprocal Rank Fusion (CLAUDE.md §8): score(d) = sum over rankings of 1 / (k + rank(d)), rank
starting at 1. Rank-based, so BM25 scores and cosines never have to be put on one scale."""
from __future__ import annotations


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """rankings: lists of ids, best first. Returns (id, fused score), best first; ties keep the
    order in which ids were first seen, so the result is deterministic."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
