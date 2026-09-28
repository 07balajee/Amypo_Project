"""Reranker: scores (query, passage) pairs with Qwen3-Reranker-0.6B served by the `reranker`
llama.cpp container (`--rerank`, /v1/rerank).

Optional stage (CLAUDE.md §8): RRF top-12 -> rerank -> top-4, used only when qa.retrieval.rerank is
on. It stays off unless the eval shows precision@k improves and the RAM budget allows it.
OverlapReranker is the deterministic no-weights stand-in for tests.
"""
from __future__ import annotations

import re
from typing import Protocol

import httpx


class RerankerError(Exception):
    pass


class Reranker(Protocol):
    async def scores(self, query: str, passages: list[str]) -> list[float]:
        """Relevance score per passage, in the input order (higher = more relevant)."""
        ...

    async def aclose(self) -> None: ...


class HttpReranker:
    def __init__(
        self, url: str, timeout_s: float = 30.0, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._url = url
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    async def scores(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        try:
            resp = await self._client.post(
                f"{self._url}/v1/rerank",
                json={"query": query, "documents": passages, "top_n": len(passages)},
            )
            resp.raise_for_status()
            results = resp.json()["results"]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise RerankerError(f"reranker failed: {exc!r}") from exc
        by_index = {r["index"]: float(r["relevance_score"]) for r in results}
        return [by_index.get(i, float("-inf")) for i in range(len(passages))]

    async def health(self) -> bool:
        try:
            return (await self._client.get(f"{self._url}/health", timeout=2.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


_WORD = re.compile(r"[a-z0-9]+")


class OverlapReranker:
    """Test stand-in: fraction of the query's words that appear in the passage."""

    async def scores(self, query: str, passages: list[str]) -> list[float]:
        q = set(_WORD.findall(query.lower()))
        return [len(q & set(_WORD.findall(p.lower()))) / max(1, len(q)) for p in passages]

    async def aclose(self) -> None:
        return None


async def rerank(reranker: Reranker, query: str, passages: list[str], top_k: int) -> list[int]:
    """Indices of the top_k passages, best first (stable for ties)."""
    s = await reranker.scores(query, passages)
    return sorted(range(len(passages)), key=lambda i: (-s[i], i))[:top_k]
