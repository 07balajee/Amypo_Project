"""Q&A service — POST /api/v1/ask, GET /api/v1/health, POST /api/v1/admin/reindex,
POST /api/v1/admin/companies (CLAUDE.md §2a, §6, §8).

Routes every incoming question through the two-stage IntentClassifier:
  - knowledge      -> KnowledgePipeline (hybrid BM25 + Chroma RRF -> Router /route -> verifier)
  - record_lookup  -> access control -> parameterized SQL templates
  - eligibility_check / match_students / skill_gap -> access control -> deterministic placement SQL
  - out_of_scope   -> polite abstention (zero fabrication)
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.db.conn import get_amypo_conn, get_ops_conn
from app.core.embed import build_embedder
from app.qa.classify import ExtractedEntities, IntentClassifier, load_companies
from app.qa.pipeline import KnowledgePipeline, Trace
from app.qa.retrieval.rerank import HttpReranker, OverlapReranker
from app.qa.retrieval.retriever import HybridRetriever
from app.qa.retrieval.vector import VectorIndex
from app.qa.router_client import HttpRouterClient
from app.qa.schemas import AddCompanyRequest, AskMeta, AskRequest, AskResponse, abstain_response
from app.qa.structured.access import authorize, resolve_user
from app.qa.structured.companies import _slugify, extract_jd_draft, normalise_skills, upsert_company
from app.qa.structured.eligibility import run_eligibility_check
from app.qa.structured.matching import run_match_students
from app.qa.structured.skill_gap import run_skill_gap
from app.qa.structured.sql_templates import run_record_lookup

SERVICE_VERSION = "1.0.0"
MAX_CONVERSATIONS = 500


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    get_ops_conn().close()  # applies schemas on startup
    embedder = build_embedder(settings.gateway.use_mock, settings.gateway.embed_url,
                              settings.gateway.embed_query_instruction)
    reranker = None
    if settings.qa.retrieval.rerank:
        reranker = OverlapReranker() if settings.gateway.use_mock else HttpReranker(settings.gateway.rerank_url)
    retriever = HybridRetriever(settings.qa.retrieval, VectorIndex(settings.qa.index_dir, embedder),
                                reranker=reranker)
    with get_amypo_conn() as conn:
        retriever.load(conn)
        companies = load_companies(conn)
    if settings.qa.index_on_startup == "blocking":
        await retriever.build_vectors()
    else:
        retriever.start_background_build()
    router = HttpRouterClient(settings.services.router_url, settings.qa.generation.router_timeout_s)
    app.state.router_client = router
    app.state.reranker = reranker
    app.state.classifier = IntentClassifier(companies, embedder)
    app.state.pipeline = KnowledgePipeline(settings.qa, retriever, router, embedder)
    app.state.conversations = OrderedDict()  # conversation_id -> ExtractedEntities
    yield
    await retriever.stop()
    await router.aclose()
    await embedder.aclose()
    if reranker is not None:
        await reranker.aclose()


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
    if not retriever.chunk_count:
        status = "down"
    elif router_up and retriever.vector_status == "ready":
        status = "ok"
    else:
        status = "degraded"
    body = {"status": status, "components": components, "version": SERVICE_VERSION}
    return JSONResponse(content=body, status_code=503 if status == "down" else 200)


def _remember_entities(app: FastAPI, conversation_id: str | None, ent: ExtractedEntities) -> None:
    if not conversation_id:
        return
    mem: OrderedDict[str, ExtractedEntities] = app.state.conversations
    mem[conversation_id] = ent
    mem.move_to_end(conversation_id)
    while len(mem) > MAX_CONVERSATIONS:
        mem.popitem(last=False)


@app.post("/api/v1/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    start = time.perf_counter()
    mem: OrderedDict[str, ExtractedEntities] = app.state.conversations
    last_ent = mem.get(req.conversation_id) if req.conversation_id else None

    cls = await app.state.classifier.classify(req.question, last_ent)
    _remember_entities(app, req.conversation_id, cls.entities)

    if cls.intent == "out_of_scope":
        resp = abstain_response(intent="out_of_scope")
        trace = Trace(abstain_reason="out_of_scope")
    elif cls.intent == "knowledge":
        resp, trace = await app.state.pipeline.answer(
            cls.rewritten_question, req.user_id, complexity_hint=cls.complexity_hint
        )
    else:
        resp, trace = _answer_structured(app, cls, req.user_id)

    _log_ask(req, resp, trace, int((time.perf_counter() - start) * 1000))
    return resp


def _answer_structured(app: FastAPI, cls, user_id: str | None) -> tuple[AskResponse, Trace]:
    with get_amypo_conn() as conn:
        user = resolve_user(conn, user_id)
        chk = authorize(user, cls.intent, cls.entities)
        if not chk.allowed:
            resp = AskResponse(
                answer=chk.message,
                sources=[],
                confidence=1.0,
                meta=AskMeta(path="sql", intent=cls.intent, routed_to=None, abstained=False),
            )
            return resp, Trace(abstain_reason=f"access denied: {chk.reason}")

        if cls.intent == "record_lookup":
            res = run_record_lookup(conn, cls.entities, chk.target_student_id)
        elif cls.intent == "eligibility_check":
            res = run_eligibility_check(conn, cls.entities.company_id, chk.target_student_id,
                                        cls.entities.all_students)
        elif cls.intent == "match_students":
            res = run_match_students(conn, cls.entities.company_id, app.state.settings.placement.weights,
                                     cls.entities.top_n or 5)
        else:  # skill_gap
            res = run_skill_gap(conn, chk.target_student_id, cls.entities.company_id)

    return res.response, Trace(abstain_reason=res.trace_note if res.response.meta.abstained else "")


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
    """Re-read chunks & companies (after `python -m app.ingest.cli`) and rebuild BM25 + vectors."""
    retriever = app.state.pipeline.retriever
    start = time.perf_counter()
    with get_amypo_conn() as conn:
        retriever.load(conn)
        app.state.classifier.update_companies(load_companies(conn))
    await retriever.build_vectors()
    return {"ok": retriever.vector_status in ("ready", "empty"), "index_version": retriever.index_version,
            "chunks": retriever.chunk_count, "vectors": retriever.vector_status,
            "seconds": round(time.perf_counter() - start, 2)}


@app.post("/api/v1/admin/companies")
async def admin_add_company(req: AddCompanyRequest) -> dict:
    """Staff-only incremental company + JD ingestion (CLAUDE.md §2a, ADR-2)."""
    with get_amypo_conn() as conn:
        user = resolve_user(conn, req.user_id)
        if user.role != "staff":
            raise HTTPException(status_code=403, detail="staff role required")

        if not req.confirm:
            draft = req.draft or await extract_jd_draft(
                req.jd_text, app.state.router_client, req.name, req.role
            )
            norm = await normalise_skills(
                conn, draft.get("required_skills", []), app.state.pipeline._embedder, req.jd_text
            )
            draft["required_skills"] = norm.mapped
            cid = req.company_id or _slugify(f"{draft['name']}_{draft['role']}")
            return {
                "status": "draft",
                "company_id": cid,
                "draft": draft,
                "unmapped_skills": norm.unmapped,
            }

        draft = req.draft or await extract_jd_draft(
            req.jd_text, app.state.router_client, req.name, req.role
        )
        cid = req.company_id or _slugify(f"{draft['name']}_{draft['role']}")
        new_chunks = upsert_company(conn, cid, draft, req.jd_text)
        companies = load_companies(conn)

    await app.state.pipeline.retriever.add_chunks(new_chunks)
    app.state.classifier.update_companies(companies)
    return {"status": "saved", "company_id": cid, "chunks_added": len(new_chunks)}
