"""Knowledge (RAG) path of /ask (CLAUDE.md §8), M4 scope:

    retrieve (BM25 + vectors, RRF) -> grounded prompt -> Router /route -> verify citations
    -> confidence -> answer with sources, or abstain

When no model can answer (router down, or it routed to offline_fallback), the top passage is used
as an extractive answer with its record_id (CLAUDE.md §7 offline fallback, step 2) — still cited,
still gated by confidence. Structured questions (SQL templates, eligibility, access control) are
M6; until then they go through this path and abstain unless the documents answer them.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from app.core.config import QAConfig
from app.core.embed import Embedder
from app.qa.grounding.confidence import extractive_confidence, grounded_confidence
from app.qa.grounding.prompt import build_messages
from app.qa.grounding.verify import Verification, best_snippet, verify
from app.qa.retrieval.retriever import HybridRetriever
from app.qa.router_client import RouterClient, RouterUnavailable
from app.qa.schemas import AskMeta, AskResponse, Source, abstain_response

log = logging.getLogger(__name__)


@dataclass
class Trace:
    """What happened, for qa_log and debugging; not part of the response contract."""
    retrieval_mode: str = ""
    retrieved: list[str] = field(default_factory=list)
    route_reasoning: str = ""
    estimated_cost: float = 0.0
    raw_answer: str = ""
    dropped: list[dict] = field(default_factory=list)
    abstain_reason: str = ""


class KnowledgePipeline:
    def __init__(self, cfg: QAConfig, retriever: HybridRetriever, router: RouterClient,
                 embedder: Embedder | None) -> None:
        self._cfg = cfg
        self.retriever = retriever
        self.router = router
        self._embedder = embedder

    async def answer(self, question: str, user_id: str | None,
                     complexity_hint: str | None = None) -> tuple[AskResponse, Trace]:
        trace = Trace()
        retrieval = await self.retriever.retrieve(question)
        trace.retrieval_mode = retrieval.mode
        trace.retrieved = [p.chunk_id for p in retrieval.passages]
        if not retrieval.passages:
            trace.abstain_reason = "nothing retrieved"
            return abstain_response(intent="knowledge"), trace

        return await self._generate_grounded(
            question, retrieval.passages, user_scope="global",
            complexity_hint=complexity_hint, trace=trace, intent="knowledge",
        )

    async def answer_over_passages(
        self,
        question: str,
        passages,
        user_scope: str = "global",
        complexity_hint: str | None = None,
        intent: str = "record_lookup",
    ) -> tuple[AskResponse, Trace]:
        """Answer a question over pre-fetched RBAC-scoped DB passages via grounded generation."""
        trace = Trace(retrieval_mode="sql_context", retrieved=[p.chunk_id for p in passages])
        if not passages:
            trace.abstain_reason = "no scoped DB passages"
            return abstain_response(intent=intent), trace
        return await self._generate_grounded(
            question, passages, user_scope=user_scope,
            complexity_hint=complexity_hint, trace=trace, intent=intent,
        )

    async def _generate_grounded(
        self,
        question: str,
        passages,
        user_scope: str,
        complexity_hint: str | None,
        trace: Trace,
        intent: str,
    ) -> tuple[AskResponse, Trace]:
        request_id = f"qa-{uuid.uuid4().hex[:12]}"
        messages = build_messages(question, passages)
        try:
            routed = await self.router.route(request_id, question, messages,
                                              self._cfg.generation.max_tokens, user_scope=user_scope,
                                              complexity_hint=complexity_hint)
        except RouterUnavailable as exc:
            log.warning("router unavailable, extractive fallback: %s", exc)
            trace.route_reasoning = f"router unavailable: {exc}"
            return self._extractive(question, passages[0], None, trace, intent=intent)

        trace.route_reasoning = routed.reasoning
        trace.estimated_cost = float(getattr(routed, "estimated_cost", 0.0) or 0.0)
        if routed.routed_to == "offline_fallback":
            return self._extractive(question, passages[0], routed.request_id, trace, intent=intent)

        trace.raw_answer = routed.response
        g = self._cfg.grounding
        v = await verify(routed.response, passages, self._embedder, g.support_cosine, g.overlap_min)
        trace.dropped = [{"sentence": s.text, "reason": s.reason} for s in v.sentences if not s.kept]
        if v.not_found or not v.kept:
            trace.abstain_reason = "model said NOT_FOUND" if v.not_found else "no sentence survived verification"
            return _abstain(routed.routed_to, routed.request_id, intent=intent), trace

        conf = grounded_confidence(question, v)
        if conf < g.abstain_below:
            trace.abstain_reason = f"confidence {conf} < {g.abstain_below}"
            return _abstain(routed.routed_to, routed.request_id, conf, intent=intent), trace
        return _grounded_response(v, conf, routed.routed_to, routed.request_id, intent=intent), trace

    def _extractive(self, question: str, top, route_request_id: str | None,
                    trace: Trace, intent: str = "knowledge") -> tuple[AskResponse, Trace]:
        snippet = best_snippet(top.text, [question])
        conf = extractive_confidence(question, top, snippet)
        if conf < self._cfg.grounding.abstain_below:
            trace.abstain_reason = f"extractive confidence {conf} < {self._cfg.grounding.abstain_below}"
            return _abstain("offline_fallback", route_request_id, conf, intent=intent), trace
        resp = AskResponse(
            answer=f"{snippet} [S1]",
            sources=[Source(record_id=top.chunk_id, snippet=snippet)],
            confidence=conf,
            meta=AskMeta(path="rag", intent=intent, routed_to="offline_fallback", abstained=False,
                         route_request_id=route_request_id),
        )
        return resp, trace


def _grounded_response(v: Verification, conf: float, routed_to: str, request_id: str,
                       intent: str = "knowledge") -> AskResponse:
    sources = []
    for i, p in enumerate(v.cited, start=1):
        citing = [s.text for s in v.kept if i in s.final_cites]
        sources.append(Source(record_id=p.chunk_id, snippet=best_snippet(p.text, citing or [v.answer])))
    return AskResponse(
        answer=v.answer, sources=sources, confidence=conf,
        meta=AskMeta(path="rag", intent=intent, routed_to=routed_to, abstained=False,
                     route_request_id=request_id),
    )


def _abstain(routed_to: str | None, request_id: str | None, conf: float = 0.0,
             intent: str = "knowledge") -> AskResponse:
    r = abstain_response(intent=intent)
    r.confidence = conf  # below the abstain threshold by construction; 0.0 when never scored
    r.meta.routed_to = routed_to
    r.meta.route_request_id = request_id
    return r
    r.meta.route_request_id = request_id
    return r
