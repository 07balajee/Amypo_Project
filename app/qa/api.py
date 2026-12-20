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
import re
import time
import uuid
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.auth import (
    AuthUser,
    authenticate_user,
    create_token,
    optional_user_from_header,
    require_staff_from_header,
    require_user_from_header,
)
from app.core.config import get_settings
from app.core.conversation import ConversationStore
from app.core.db.conn import get_amypo_conn, get_ops_conn
from app.core.embed import build_embedder
from app.core.rate_limit import SlidingWindowLimiter
from app.qa.classify import ExtractedEntities, IntentClassifier, load_companies, load_courses
from app.qa.pipeline import KnowledgePipeline, Trace
from app.qa.retrieval.rerank import HttpReranker, OverlapReranker
from app.qa.retrieval.retriever import HybridRetriever
from app.qa.retrieval.vector import VectorIndex
from app.qa.router_client import HttpRouterClient, RouterUnavailable
from app.qa.schemas import (
    AddCompanyRequest,
    AskMeta,
    AskRequest,
    AskResponse,
    ChatRequest,
    ChatResponse,
    LoginRequest,
    LoginResponse,
    abstain_response,
)
from app.qa.structured.access import authorize, resolve_user
from app.qa.structured.companies import _slugify, extract_jd_draft, normalise_skills, upsert_company
from app.qa.structured.db_context import gather_db_passages
from app.qa.structured.eligibility import run_eligibility_check
from app.qa.structured.matching import run_match_students
from app.qa.structured.skill_gap import run_skill_gap
from app.qa.structured.sql_templates import _company_criteria_lookup, run_record_lookup

SERVICE_VERSION = "1.0.0"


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
        courses = load_courses(conn)
    if settings.qa.index_on_startup == "blocking":
        await retriever.build_vectors()
    else:
        retriever.start_background_build()
    router = HttpRouterClient(settings.services.router_url, settings.qa.generation.router_timeout_s)
    app.state.router_client = router
    app.state.reranker = reranker
    app.state.classifier = IntentClassifier(
        companies, embedder, courses=courses, router_client=lambda: app.state.router_client
    )
    app.state.pipeline = KnowledgePipeline(settings.qa, retriever, router, embedder)
    app.state.conversations = ConversationStore(
        max_recent_turns=settings.conversation.max_recent_turns,
        max_history_tokens=settings.conversation.max_history_tokens,
        max_summary_chars=settings.conversation.max_summary_chars,
    )
    app.state.limiter = SlidingWindowLimiter(
        settings.router.rate_limit.requests, settings.router.rate_limit.window_s
    )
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


def _enforce_rate_limit(request: Request, user_id: str | None) -> None:
    cfg = app.state.settings.router.rate_limit
    if not cfg.enabled:
        return
    client_host = request.client.host if request.client else "unknown"
    key = user_id or f"ip:{client_host}"
    allowed, retry_after = app.state.limiter.allow(key)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded; please slow down",
            headers={"Retry-After": str(retry_after)},
        )


@app.post("/api/v1/auth/login", response_model=LoginResponse)
async def auth_login(req: LoginRequest) -> LoginResponse:
    auth_cfg = app.state.settings.auth
    with get_amypo_conn() as conn:
        user = authenticate_user(conn, req.user_id, req.passcode, auth_cfg)
    if user is None:
        raise HTTPException(status_code=401, detail="invalid user_id or passcode")
    token = create_token(user, auth_cfg.secret, auth_cfg.token_ttl_s)
    return LoginResponse(
        access_token=token,
        user_id=user.user_id,
        role=user.role,
        student_id=user.student_id,
        expires_in=auth_cfg.token_ttl_s,
    )


@app.get("/api/v1/auth/me")
async def auth_me(authorization: str | None = Header(default=None)) -> dict:
    user = require_user_from_header(authorization, app.state.settings.auth)
    return {"user_id": user.user_id, "role": user.role, "student_id": user.student_id}


_UNLISTED_CAMPUS_RE = re.compile(
    r"\b(canteen|cafeteria|mess menu|menu this|new auditorium|sports day|parking fee|"
    r"academic calendar|holidays?|phd programme|gate cut-?off|salary is .* offering|"
    r"dean|principal|warden|college timing)\b",
    re.IGNORECASE,
)
_PLACEMENT_OUTCOME_CHAT_RE = re.compile(
    r"\b((got|were)\s+placed|placed\s+students?|placement\s+(results?|records?|count|list|details|stats?)|"
    r"selected\s+students?|job\s+offers?)\b",
    re.IGNORECASE,
)
_OPEN_PREP_RE = re.compile(
    r"\b(prepare|preparation|road\s*map|study\s+plan|interview\s+(tips|rounds|prep)|"
    r"type\s+of\s+rounds|how\s+(should|do|can)\s+i\s+(prepare|crack|clear|start)|"
    r"explain\s+(?!the\s+(policy|rule|grading))|compare\s+)\b",
    re.IGNORECASE,
)
_INSTITUTIONAL_GUARD_RE = re.compile(
    r"\b(policy|rule|syllabus|unit\s*\d|prerequisite|condonation|tuition|hostel|"
    r"library|hall\s*ticket|re-?evaluation|my\s+(attendance|grade|grades|cgpa|backlogs|skills))\b",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_CHAT_MSG = (
    "I can't complete assignments, essays, or coursework directly for you, "
    "though I can explain the concepts or point you to the relevant syllabus topics."
)
_UNHANDLEABLE_CHAT_MSG = (
    "I cannot handle this request because it asks for unlisted, live, or non-existent institutional records "
    "(such as unpublished campus events, unknown course/student IDs, or external third-party figures) that AMYPO does not track."
)
_OFFLINE_CHAT_MSG = (
    "I'm unable to answer this request right now because the language model service is temporarily unavailable; please try again shortly."
)


def _should_try_db_context(question: str, cls, resp: AskResponse) -> bool:
    if not resp.meta.abstained:
        return False
    if cls.entities.all_students or _PLACEMENT_OUTCOME_CHAT_RE.search(question):
        return False
    if cls.intent == "record_lookup":
        return True
    if cls.intent in ("eligibility_check", "match_students", "skill_gap") and cls.entities.company_id is not None:
        return True
    return cls.intent == "knowledge" and bool(
        cls.entities.company_id or cls.entities.course_codes or cls.entities.record_kind
    )


def _chat_unhandleable_message(question: str, cls) -> str | None:
    if cls.intent == "out_of_scope":
        return _OUT_OF_SCOPE_CHAT_MSG
    if _PLACEMENT_OUTCOME_CHAT_RE.search(question):
        return (
            "AMYPO's database tracks student profiles, company criteria, placement eligibility, and match rankings, "
            "but does not store final placement offer outcomes (which students got placed). "
            "Staff can query e.g. 'Which students are eligible for Zoho SDE?' or 'Rank top 5 students for TCS Digital'."
        )
    if cls.entities.all_students:
        return (
            "I don't have a predefined report for that student-cohort query. Staff can ask for course attendance "
            "('attendance of all students in CS301'), backlogs ('students with backlogs'), "
            "company eligibility ('who are eligible for Freshworks'), or candidate rankings ('Rank top 5 students for TCS Digital')."
        )
    if _UNLISTED_CAMPUS_RE.search(question):
        return _UNHANDLEABLE_CHAT_MSG
    with get_amypo_conn() as conn:
        for code in cls.entities.course_codes:
            if conn.execute("SELECT 1 FROM courses WHERE code = ?", (code,)).fetchone() is None:
                return _UNHANDLEABLE_CHAT_MSG
        for sid in cls.entities.student_ids:
            if conn.execute("SELECT 1 FROM students WHERE id = ?", (sid,)).fetchone() is None:
                return _UNHANDLEABLE_CHAT_MSG
    if cls.intent in ("eligibility_check", "match_students", "skill_gap") and cls.entities.company_id is None:
        return _UNHANDLEABLE_CHAT_MSG
    return None


async def _run_ask_core(question: str, user_id: str | None, conversation_id: str | None) -> tuple[AskResponse, int, object]:
    start = time.perf_counter()
    conv_lock = app.state.conversations.lock_for(conversation_id) if conversation_id else nullcontext()
    async with conv_lock:
        last_ent: ExtractedEntities | None = None
        last_q: str | None = None
        if conversation_id:
            rec = app.state.conversations.load(conversation_id)
            last_ent = ExtractedEntities.from_dict(rec.entities)
            last_user_msgs = [m["content"] for m in rec.turns if m.get("role") == "user"]
            last_q = last_user_msgs[-1] if last_user_msgs else None

        cls = await app.state.classifier.classify(question, last_ent, last_question=last_q)

        if cls.intent == "out_of_scope":
            resp = abstain_response(intent="out_of_scope")
            trace = Trace(abstain_reason="out_of_scope")
        elif cls.intent == "knowledge":
            resp, trace = await app.state.pipeline.answer(
                cls.rewritten_question, user_id, complexity_hint=cls.complexity_hint
            )
            if _should_try_db_context(cls.rewritten_question, cls, resp):
                db_resp, db_trace = await _answer_with_db_context(cls.rewritten_question, cls, user_id)
                if not db_resp.meta.abstained:
                    resp, trace = db_resp, db_trace
        else:
            resp, trace, access_denied = _answer_structured(app, cls, user_id)
            if not access_denied and _should_try_db_context(cls.rewritten_question, cls, resp):
                db_resp, db_trace = await _answer_with_db_context(cls.rewritten_question, cls, user_id)
                if not db_resp.meta.abstained:
                    resp, trace = db_resp, db_trace
                elif not cls.entities.student_ids and not cls.entities.all_students and cls.entities.record_kind not in (
                    "attendance", "grade", "cgpa", "backlogs", "skills"
                ):
                    rag_resp, rag_trace = await app.state.pipeline.answer(
                        cls.rewritten_question, user_id, complexity_hint=cls.complexity_hint
                    )
                    if not rag_resp.meta.abstained:
                        resp, trace = rag_resp, rag_trace

        if conversation_id:
            app.state.conversations.append_turn(
                conversation_id, cls.rewritten_question, resp.answer, entities=cls.entities.to_dict()
            )

    latency_ms = int((time.perf_counter() - start) * 1000)
    _log_ask(AskRequest(question=question, user_id=user_id, conversation_id=conversation_id), resp, trace, latency_ms)
    return resp, latency_ms, cls


async def _answer_with_db_context(question: str, cls, user_id: str | None) -> tuple[AskResponse, Trace]:
    with get_amypo_conn() as conn:
        user = resolve_user(conn, user_id)
        chk = authorize(user, cls.intent, cls.entities) if cls.intent != "knowledge" else None
        if chk is not None and not chk.allowed:
            return abstain_response(intent=cls.intent), Trace(abstain_reason=f"access denied: {chk.reason}")
        target_sid = chk.target_student_id if chk is not None else user.student_id
        passages = gather_db_passages(conn, question, user, cls.entities, target_student_id=target_sid)
    if not passages:
        return abstain_response(intent=cls.intent), Trace(abstain_reason="no scoped DB passages")
    scope = user_id if (cls.entities.record_kind in ("attendance", "grade", "cgpa", "backlogs", "skills") and user_id) else "global"
    return await app.state.pipeline.answer_over_passages(
        question, passages, user_scope=scope, complexity_hint=cls.complexity_hint, intent=cls.intent
    )


async def _route_chat_fallback(
    req: ChatRequest, user: AuthUser, authorization: str | None,
    fallback_to_model: bool = False, extra_context: str | None = None,
) -> ChatResponse:
    rid = f"chat-{uuid.uuid4().hex[:10]}"
    router_client = app.state.router_client
    query = req.message
    max_tokens = req.max_tokens
    if fallback_to_model:
        max_tokens = max(req.max_tokens, 320)
        suffix = (
            f"\n\n[AMYPO context: {extra_context}]" if extra_context else ""
        ) + "\n(Answer concisely and completely within ~200 words so every section finishes cleanly.)"
        query = f"{req.message}{suffix}"
    try:
        if hasattr(router_client, "route_chat"):
            data = await router_client.route_chat(
                rid, query, max_tokens, user.user_id,
                complexity_hint=req.complexity_hint,
                conversation_id=req.conversation_id,
                authorization=authorization,
            )
            meta = dict(data.get("meta") or {})
            if fallback_to_model:
                meta["fallback_to_model"] = True
            return ChatResponse(
                mode="router",
                answer=data.get("response") or _OFFLINE_CHAT_MSG,
                user_id=user.user_id,
                role=user.role,
                routed_to=data.get("routed_to"),
                reasoning=data.get("reasoning"),
                latency_ms=int(data.get("latency_ms", 0)),
                estimated_cost=float(data.get("estimated_cost", 0.0)),
                meta=meta,
            )
        rr = await router_client.route(
            rid, query, [{"role": "user", "content": query}],
            max_tokens, user.user_id, complexity_hint=req.complexity_hint,
        )
        return ChatResponse(
            mode="router",
            answer=rr.response or _OFFLINE_CHAT_MSG,
            user_id=user.user_id,
            role=user.role,
            routed_to=rr.routed_to,
            reasoning=rr.reasoning,
            meta={"fallback_to_model": fallback_to_model} if fallback_to_model else {},
        )
    except RouterUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"router unavailable: {exc}") from exc


def _build_chat_company_context(question: str, cls) -> str | None:
    if not cls.entities.company_id:
        return None
    with get_amypo_conn() as conn:
        res = _company_criteria_lookup(conn, cls.entities.company_id)
    if res.response.meta.abstained:
        return None
    return res.response.answer[:500]


@app.post("/api/v1/ask", response_model=AskResponse)
async def ask(
    req: AskRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> AskResponse:
    user = optional_user_from_header(authorization, app.state.settings.auth)
    effective_uid = req.user_id
    if user is not None:
        if user.role == "student" and req.user_id and req.user_id.lower() != user.user_id.lower():
            raise HTTPException(status_code=403, detail="cannot query under another user's identity")
        if effective_uid is None or user.role == "student":
            effective_uid = user.user_id
    _enforce_rate_limit(request, effective_uid)
    resp, _, _ = await _run_ask_core(req.question, effective_uid, req.conversation_id)
    return resp


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> ChatResponse:
    """Dedicated authenticated Chat endpoint shared by both students and staff."""
    user: AuthUser = require_user_from_header(authorization, app.state.settings.auth)
    _enforce_rate_limit(request, user.user_id)

    if req.mode == "qa":
        if _OPEN_PREP_RE.search(req.message) and not _INSTITUTIONAL_GUARD_RE.search(req.message):
            cls_fast = await app.state.classifier.classify(req.message)
            if cls_fast.intent == "knowledge":
                ctx = _build_chat_company_context(req.message, cls_fast)
                return await _route_chat_fallback(
                    req, user, authorization, fallback_to_model=True, extra_context=ctx
                )
        resp, latency_ms, cls = await _run_ask_core(req.message, user.user_id, req.conversation_id)
        if not resp.meta.abstained:
            return ChatResponse(
                mode="qa",
                answer=resp.answer,
                user_id=user.user_id,
                role=user.role,
                sources=resp.sources,
                confidence=resp.confidence,
                routed_to=resp.meta.routed_to,
                latency_ms=latency_ms,
                meta=resp.meta.model_dump(),
            )
        reason_msg = _chat_unhandleable_message(req.message, cls)
        if reason_msg is not None:
            meta = resp.meta.model_dump()
            meta["cannot_handle"] = True
            return ChatResponse(
                mode="qa",
                answer=reason_msg,
                user_id=user.user_id,
                role=user.role,
                sources=[],
                confidence=0.0,
                routed_to=resp.meta.routed_to,
                latency_ms=latency_ms,
                meta=meta,
            )
        ctx = _build_chat_company_context(req.message, cls)
        return await _route_chat_fallback(req, user, authorization, fallback_to_model=True, extra_context=ctx)

    return await _route_chat_fallback(req, user, authorization, fallback_to_model=False)


@app.post("/api/v1/chat/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> StreamingResponse:
    """Dedicated SSE streaming Chat endpoint for both students and staff."""
    user: AuthUser = require_user_from_header(authorization, app.state.settings.auth)
    _enforce_rate_limit(request, user.user_id)

    async def event_stream():
        if req.mode == "qa":
            resp, latency_ms, cls = await _run_ask_core(req.message, user.user_id, req.conversation_id)
            if not resp.meta.abstained:
                if resp.answer:
                    yield f"data: {json.dumps({'delta': resp.answer})}\n\n"
                payload = ChatResponse(
                    mode="qa",
                    answer=resp.answer,
                    user_id=user.user_id,
                    role=user.role,
                    sources=resp.sources,
                    confidence=resp.confidence,
                    routed_to=resp.meta.routed_to,
                    latency_ms=latency_ms,
                    meta=resp.meta.model_dump(),
                ).model_dump()
                yield f"data: {json.dumps({'done': True, **payload})}\n\n"
                return

            reason_msg = _chat_unhandleable_message(req.message, cls)
            if reason_msg is not None:
                meta = resp.meta.model_dump()
                meta["cannot_handle"] = True
                yield f"data: {json.dumps({'delta': reason_msg})}\n\n"
                payload = ChatResponse(
                    mode="qa",
                    answer=reason_msg,
                    user_id=user.user_id,
                    role=user.role,
                    sources=[],
                    confidence=0.0,
                    routed_to=resp.meta.routed_to,
                    latency_ms=latency_ms,
                    meta=meta,
                ).model_dump()
                yield f"data: {json.dumps({'done': True, **payload})}\n\n"
                return

        rid = f"chat-{uuid.uuid4().hex[:10]}"
        router_client = app.state.router_client
        try:
            if hasattr(router_client, "stream_chat"):
                async for ev in router_client.stream_chat(
                    rid, req.message, req.max_tokens, user.user_id,
                    complexity_hint=req.complexity_hint,
                    conversation_id=req.conversation_id,
                    authorization=authorization,
                ):
                    if ev.get("done"):
                        done_payload = ChatResponse(
                            mode="router",
                            answer=ev.get("response") or "",
                            user_id=user.user_id,
                            role=user.role,
                            routed_to=ev.get("routed_to"),
                            reasoning=ev.get("reasoning"),
                            latency_ms=int(ev.get("latency_ms", 0)),
                            estimated_cost=float(ev.get("estimated_cost", 0.0)),
                            meta=ev.get("meta") or {},
                        ).model_dump()
                        yield f"data: {json.dumps({'done': True, **done_payload})}\n\n"
                    elif "delta" in ev:
                        yield f"data: {json.dumps({'delta': ev['delta']})}\n\n"
                return
            rr = await router_client.route(
                rid, req.message, [{"role": "user", "content": req.message}],
                req.max_tokens, user.user_id, complexity_hint=req.complexity_hint,
            )
            if rr.response:
                yield f"data: {json.dumps({'delta': rr.response})}\n\n"
            payload = ChatResponse(
                mode="router",
                answer=rr.response,
                user_id=user.user_id,
                role=user.role,
                routed_to=rr.routed_to,
                reasoning=rr.reasoning,
            ).model_dump()
            yield f"data: {json.dumps({'done': True, **payload})}\n\n"
        except RouterUnavailable as exc:
            yield f"data: {json.dumps({'done': True, 'error': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _answer_structured(app: FastAPI, cls, user_id: str | None) -> tuple[AskResponse, Trace, bool]:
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
            return resp, Trace(abstain_reason=f"access denied: {chk.reason}"), True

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

    return res.response, Trace(abstain_reason=res.trace_note if res.response.meta.abstained else ""), False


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
async def admin_reindex(authorization: str | None = Header(default=None)) -> dict:
    """Re-read chunks & companies (after `python -m app.ingest.cli`) and rebuild BM25 + vectors."""
    require_staff_from_header(authorization, app.state.settings.auth)
    retriever = app.state.pipeline.retriever
    start = time.perf_counter()
    with get_amypo_conn() as conn:
        retriever.load(conn)
        app.state.classifier.update_companies(load_companies(conn), load_courses(conn))
    await retriever.build_vectors()
    return {"ok": retriever.vector_status in ("ready", "empty"), "index_version": retriever.index_version,
            "chunks": retriever.chunk_count, "vectors": retriever.vector_status,
            "seconds": round(time.perf_counter() - start, 2)}


@app.post("/api/v1/admin/companies")
async def admin_add_company(
    req: AddCompanyRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    """Staff-only incremental company + JD ingestion (CLAUDE.md §2a, ADR-2)."""
    auth_user = require_staff_from_header(authorization, app.state.settings.auth)
    effective_uid = auth_user.user_id if auth_user is not None else req.user_id
    with get_amypo_conn() as conn:
        user = resolve_user(conn, effective_uid)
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
