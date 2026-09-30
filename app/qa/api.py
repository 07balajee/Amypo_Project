"""Q&A service — POST /api/v1/ask, GET /api/v1/health, POST /api/v1/admin/reindex (CLAUDE.md §6).

M4 scope: every question takes the knowledge (RAG) path in app/qa/pipeline.py; answers are cited
chunks or an abstention (hard constraint #6). The classifier, SQL templates, access control and
placement logic (M6) will route structured questions away from it.

Startup: BM25 is built from the `chunks` table right away; vectors are built (or reused from the
persistent Chroma index) in the background unless qa.index_on_startup = blocking, so the service
never waits on the embedding server to come up.
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.db.conn import get_amypo_conn, get_ops_conn
from app.core.embed import build_embedder
from app.qa.pipeline import KnowledgePipeline, Trace
from app.qa.retrieval.retriever import HybridRetriever
from app.qa.retrieval.vector import VectorIndex
from app.qa.router_client import HttpRouterClient
from app.qa.schemas import AskRequest, AskResponse

SERVICE_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    get_ops_conn().close()  # applies schemas on startup
    embedder = build_embedder(settings.gateway.use_mock, settings.gateway.embed_url,
                              settings.gateway.embed_query_instruction)
    retriever = HybridRetriever(settings.qa.retrieval, VectorIndex(settings.qa.index_dir, embedder))
    with get_amypo_conn() as conn:
        retriever.load(conn)
    if settings.qa.index_on_startup == "blocking":
        await retriever.build_vectors()
    else:
        retriever.start_background_build()
    router = HttpRouterClient(settings.services.router_url, settings.qa.generation.router_timeout_s)
    app.state.router_client = router
    app.state.pipeline = KnowledgePipeline(settings.qa, retriever, router, embedder)
    yield
    await retriever.stop()
    await router.aclose()
    await embedder.aclose()


app = FastAPI(title="Local DB Q&A", version=SERVICE_VERSION, lifespan=lifespan)


@app.get("/api/v1/health")
async def health() -> JSONResponse:
    retriever = app.state.pipeline.retriever
    router_up = await app.state.router_client.health()
    components = {
        "amypo_db": "ok",
        "ops_db": "ok",
        "bm25": f"ok ({retriever.chunk_count} chunks)" if retriever.chunk_count else "empty",
        "vectors": retriever.vector_status,
        "quarantined_chunks": sorted(retriever.quarantined),
        "router": "ok" if router_up else "down",
    }
    # No chunks: nothing can be answered (down). No router or no vectors only degrades: answers
    # fall back to extractive / BM25-only.
    if not retriever.chunk_count:
        status = "down"
    elif router_up and retriever.vector_status == "ready":
        status = "ok"
    else:
        status = "degraded"
    body = {"status": status, "components": components, "version": SERVICE_VERSION}
    return JSONResponse(content=body, status_code=503 if status == "down" else 200)


@app.post("/api/v1/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    start = time.perf_counter()
    resp, trace = await app.state.pipeline.answer(req.question, req.user_id)
    _log_ask(req, resp, trace, int((time.perf_counter() - start) * 1000))
    return resp


def _log_ask(req: AskRequest, resp: AskResponse, trace: Trace, latency_ms: int) -> None:
    detail = {"sources": [s.model_dump() for s in resp.sources], "latency_ms": latency_ms,
              "retrieval_mode": trace.retrieval_mode, "retrieved": trace.retrieved,
              "dropped": trace.dropped, "abstain_reason": trace.abstain_reason,
              "raw_answer": trace.raw_answer, "route_reasoning": trace.route_reasoning}
    with get_ops_conn() as conn:
        conn.execute(
            """INSERT INTO qa_log
               (ts, user_id, conversation_id, question, intent, path, answer, confidence, abstained,
                route_request_id, sources_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(UTC).isoformat(),
                req.user_id,
                req.conversation_id,
                req.question,
                resp.meta.intent,
                resp.meta.path,
                resp.answer,
                resp.confidence,
                int(resp.meta.abstained),
                resp.meta.route_request_id,
                json.dumps(detail),
            ),
        )


@app.post("/api/v1/admin/reindex")
async def admin_reindex() -> dict:
    """Re-read chunks (after `python -m app.ingest.cli`) and rebuild BM25 + vectors. Old router
    cache entries can't be served for the new content: their key includes the grounded prompt."""
    retriever = app.state.pipeline.retriever
    start = time.perf_counter()
    with get_amypo_conn() as conn:
        retriever.load(conn)
    await retriever.build_vectors()
    return {"ok": retriever.vector_status in ("ready", "empty"), "index_version": retriever.index_version,
            "chunks": retriever.chunk_count, "vectors": retriever.vector_status,
            "seconds": round(time.perf_counter() - start, 2)}
