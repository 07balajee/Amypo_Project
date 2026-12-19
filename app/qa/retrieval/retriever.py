"""Hybrid retriever (CLAUDE.md §8): BM25 top-k + vector top-k -> RRF -> top `context_k` chunks
within `context_max_tokens`.

Degrades instead of failing: if the embedding server is down, or vectors are still being built in
the background, retrieval is BM25-only and says so (`mode`), and vice versa.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from app.core.config import RetrievalConfig
from app.core.db.conn import DBConn
from app.core.embed import EmbedderError
from app.qa.retrieval.bm25 import BM25Index
from app.qa.retrieval.fuse import rrf
from app.qa.retrieval.quarantine import injection_match
from app.qa.retrieval.rerank import Reranker, RerankerError, rerank
from app.qa.retrieval.vector import VectorIndex

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    token_count: int
    rrf: float
    bm25_rank: int | None
    vec_rank: int | None
    cosine: float | None   # question <-> chunk, when the vector side ran


@dataclass(frozen=True)
class Retrieval:
    passages: list[Passage]
    mode: str             # hybrid | bm25_only | vector_only | none


class HybridRetriever:
    def __init__(self, cfg: RetrievalConfig, vectors: VectorIndex,
                 reranker: Reranker | None = None) -> None:
        self._cfg = cfg
        self.vectors = vectors
        self._reranker = reranker
        self.bm25 = BM25Index([], [])
        self.index_version: str | None = None
        self._chunks: dict[str, dict] = {}
        self.quarantined: dict[str, str] = {}   # chunk_id -> matched injection phrase
        self.vector_status = "empty"   # empty | building | ready | failed
        self._build_task: asyncio.Task | None = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def load(self, conn: DBConn) -> None:
        """(Re)read chunks from the amypo database and rebuild BM25. Vectors: see build_vectors().
        Chunks that look like prompt injection are quarantined: never indexed, never retrieved."""
        rows = conn.execute(
            """SELECT c.chunk_id, c.doc_id, c.text, c.token_count, c.index_version, d.title
               FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
               ORDER BY c.doc_id, c.ordinal""").fetchall()
        self._chunks, self.quarantined = {}, {}
        for r in rows:
            hit = injection_match(r["text"])
            if hit:
                self.quarantined[r["chunk_id"]] = hit
                log.warning("quarantined %s (prompt injection: %r)", r["chunk_id"], hit)
            else:
                self._chunks[r["chunk_id"]] = dict(r)
        versions = {r["index_version"] for r in rows}
        self.index_version = versions.pop() if len(versions) == 1 else (None if not versions else "mixed")
        self.bm25 = BM25Index(list(self._chunks), [c["text"] for c in self._chunks.values()])

    async def build_vectors(self) -> None:
        if not self._chunks or self.index_version is None:
            self.vector_status = "empty"
            return
        self.vector_status = "building"
        try:
            embedded = await self.vectors.build(
                self.index_version, list(self._chunks), [c["text"] for c in self._chunks.values()])
            self.vector_status = "ready"
            log.info("vector index %s: %s (%d chunks)", self.index_version,
                     "embedded" if embedded else "reused", len(self._chunks))
        except EmbedderError as exc:
            self.vector_status = "failed"
            log.warning("vector index build failed, serving BM25-only: %s", exc)

    def start_background_build(self) -> None:
        self._build_task = asyncio.create_task(self.build_vectors(), name="vector-index-build")

    async def stop(self) -> None:
        if self._build_task and not self._build_task.done():
            self._build_task.cancel()
            try:
                await self._build_task
            except asyncio.CancelledError:
                pass

    async def retrieve(self, question: str) -> Retrieval:
        cfg = self._cfg
        bm25_hits = self.bm25.search(question, cfg.bm25_k)
        vec_hits: list[tuple[str, float]] = []
        if self.vector_status == "ready":
            try:
                vec_hits = await self.vectors.search(question, cfg.vec_k)
            except EmbedderError as exc:
                log.warning("vector search failed, BM25-only for this question: %s", exc)
        mode = {(True, True): "hybrid", (True, False): "bm25_only",
                (False, True): "vector_only", (False, False): "none"}[(bool(bm25_hits), bool(vec_hits))]

        bm25_rank = {cid: i for i, (cid, _) in enumerate(bm25_hits, start=1)}
        vec_rank = {cid: i for i, (cid, _) in enumerate(vec_hits, start=1)}
        cosine = dict(vec_hits)
        fused = rrf([[c for c, _ in bm25_hits], [c for c, _ in vec_hits]], k=cfg.rrf_k)

        if cfg.rerank and self._reranker is not None and fused:
            pool = [(cid, score) for cid, score in fused[:12] if cid in self._chunks]
            if len(pool) > 1:
                try:
                    order = await rerank(
                        self._reranker, question, [self._chunks[cid]["text"] for cid, _ in pool], len(pool)
                    )
                    fused = [pool[i] for i in order] + fused[12:]
                except RerankerError as exc:
                    log.warning("reranker failed, keeping RRF order: %s", exc)

        passages: list[Passage] = []
        budget = cfg.context_max_tokens
        for cid, score in fused:
            chunk = self._chunks.get(cid)
            if chunk is None:
                continue  # index older than the table (reindex in progress)
            if passages and chunk["token_count"] > budget:
                continue  # always keep the best one; after that, respect the context budget
            passages.append(Passage(cid, chunk["doc_id"], chunk["title"], chunk["text"],
                                    chunk["token_count"], score, bm25_rank.get(cid),
                                    vec_rank.get(cid), cosine.get(cid)))
            budget -= chunk["token_count"]
            if len(passages) == cfg.context_k:
                break
        return Retrieval(passages, mode)

    async def add_chunks(self, chunks: list[dict]) -> None:
        """Incrementally add chunks (ADR-2 JD upsert) without a full reindex."""
        clean_ids: list[str] = []
        clean_texts: list[str] = []
        for ch in chunks:
            cid = ch["chunk_id"]
            hit = injection_match(ch["text"])
            if hit:
                self.quarantined[cid] = hit
                continue
            self._chunks[cid] = dict(ch)
            clean_ids.append(cid)
            clean_texts.append(ch["text"])
        if clean_ids:
            self.bm25 = BM25Index(list(self._chunks), [c["text"] for c in self._chunks.values()])
            if self.vector_status == "ready":
                try:
                    await self.vectors.upsert(clean_ids, clean_texts)
                except EmbedderError as exc:
                    log.warning("incremental vector upsert failed (BM25 updated): %s", exc)
