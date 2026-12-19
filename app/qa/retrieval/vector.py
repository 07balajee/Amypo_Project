"""Vector search over chunks: Chroma (persistent, local) with vectors from our own embedder.

Chroma is used strictly as a store: `embedding_function=None` so it never loads its default ONNX
model (which it would download at runtime), and telemetry is off, so it works with no network.

One collection per (index_version, embedder): a reindex with new content, or switching between the
real embedder and the test HashEmbedder, gets a fresh collection; stale ones are deleted. Startup
reuses a complete existing collection, so the chunks are embedded once, not on every boot.
"""
from __future__ import annotations

import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.embed import Embedder

log = logging.getLogger(__name__)
PREFIX = "chunks_"


class VectorIndex:
    def __init__(self, index_dir: str, embedder: Embedder) -> None:
        path = Path(index_dir).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        self._embedder = embedder
        self._col = None

    def __len__(self) -> int:
        return self._col.count() if self._col is not None else 0

    @property
    def ready(self) -> bool:
        return self._col is not None

    def _name(self, index_version: str) -> str:
        return f"{PREFIX}{index_version}_{type(self._embedder).__name__.lower()}"[:63]

    async def build(self, index_version: str, chunk_ids: list[str], texts: list[str]) -> bool:
        """Make the collection for `index_version` current. Returns True if it had to embed."""
        name = self._name(index_version)
        existing = {c.name for c in self._client.list_collections()}
        if name in existing:
            col = self._client.get_collection(name, embedding_function=None)
            if col.count() == len(chunk_ids):
                self._col = col
                self._drop_others(name)
                return False
            self._client.delete_collection(name)  # partial build (interrupted): start over
        vectors = await self._embedder.embed_documents(texts)
        col = self._client.create_collection(
            name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
            metadata={"index_version": index_version})
        if chunk_ids:
            col.add(ids=chunk_ids, embeddings=vectors.tolist())
        self._col = col
        self._drop_others(name)
        return True

    def _drop_others(self, keep: str) -> None:
        for c in self._client.list_collections():
            if c.name.startswith(PREFIX) and c.name != keep:
                self._client.delete_collection(c.name)

    async def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top-k (chunk_id, cosine similarity), best first."""
        if self._col is None or not len(self):
            return []
        qv = await self._embedder.embed_queries([query])
        res = self._col.query(query_embeddings=qv.tolist(), n_results=min(k, len(self)),
                              include=["distances"])
        return [(cid, 1.0 - float(d)) for cid, d in zip(res["ids"][0], res["distances"][0], strict=True)]

    async def upsert(self, chunk_ids: list[str], texts: list[str]) -> None:
        """Incrementally embed and upsert chunks into the active collection (ADR-2)."""
        if self._col is None or not chunk_ids:
            return
        vectors = await self._embedder.embed_documents(texts)
        self._col.upsert(ids=chunk_ids, embeddings=vectors.tolist())
