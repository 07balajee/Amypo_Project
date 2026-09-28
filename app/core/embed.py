"""Embedder: text -> L2-normalised vectors, shared by the router (semantic cache) and the Q&A
service (retrieval, verifier support check, intent classifier).

The real model is Qwen3-Embedding-0.6B served by the `embedding` llama.cpp container (one copy for
the whole stack instead of one per service). Qwen3-Embedding is instruction-aware: *queries* get an
`Instruct: <task>\\nQuery:` prefix, *documents* are embedded as-is. Using the wrong side costs a few
points of retrieval quality, so callers must say which one they're embedding.

HashEmbedder is the deterministic no-weights stand-in for tests (like MockGateway): bag-of-words
feature hashing, so texts sharing words get high cosine similarity.
"""
from __future__ import annotations

import hashlib
import re
from itertools import pairwise
from typing import Protocol

import httpx
import numpy as np

DEFAULT_QUERY_INSTRUCTION = (
    "Given a question from a student or staff member, retrieve passages from college records and "
    "documents that answer the question"
)


class EmbedderError(Exception):
    pass


class Embedder(Protocol):
    dim: int

    async def embed_queries(self, texts: list[str]) -> np.ndarray: ...

    async def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    async def aclose(self) -> None: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def format_query(text: str, instruction: str) -> str:
    return f"Instruct: {instruction}\nQuery:{text}"


class HttpEmbedder:
    """Calls a llama.cpp server started with `--embedding --pooling last` (/v1/embeddings)."""

    def __init__(
        self,
        url: str,
        instruction: str = DEFAULT_QUERY_INSTRUCTION,
        batch_size: int = 16,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = url
        self._instruction = instruction
        self._batch = batch_size
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)
        self.dim = 0  # learned from the first response

    async def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            batch = texts[i : i + self._batch]
            try:
                resp = await self._client.post(f"{self._url}/v1/embeddings", json={"input": batch})
                resp.raise_for_status()
                data = sorted(resp.json()["data"], key=lambda d: d["index"])
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                raise EmbedderError(f"embedding server failed: {exc!r}") from exc
            out += [d["embedding"] for d in data]
        vectors = _normalise(np.asarray(out, dtype=np.float32))
        self.dim = vectors.shape[1]
        return vectors

    async def embed_queries(self, texts: list[str]) -> np.ndarray:
        return await self._embed([format_query(t, self._instruction) for t in texts])

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        return await self._embed(texts)

    async def health(self) -> bool:
        try:
            return (await self._client.get(f"{self._url}/health", timeout=2.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


_WORD = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic test embedder: hashed unigrams + bigrams, signed, L2-normalised."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        words = _WORD.findall(text.lower())
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in words + [f"{a}_{b}" for a, b in pairwise(words)]:
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        return vec

    async def embed_queries(self, texts: list[str]) -> np.ndarray:
        return await self.embed_documents(texts)

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))

    async def aclose(self) -> None:
        return None


def build_embedder(use_mock: bool, url: str, instruction: str = DEFAULT_QUERY_INSTRUCTION) -> Embedder:
    return HashEmbedder() if use_mock else HttpEmbedder(url, instruction=instruction)
