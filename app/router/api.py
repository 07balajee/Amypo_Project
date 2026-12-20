"""Router service — POST /api/v1/route, GET /api/v1/resource-status, GET /api/v1/health,
/api/v1/admin/*. See CLAUDE.md §6 for the exact contract.

Per request: latest Snapshot -> complexity -> cache lookup -> decide() -> Executor -> route_log.
cloud_api is the simulated remote tier (ADR-1): priced and rationed from gateway.pricing_file, with a
persisted daily quota ledger and a circuit breaker. RAM / CPU / bandwidth feasibility is smoothed
by hysteresis in the sampler. The semantic cache lands later in M5.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.auth import optional_user_from_header, require_staff_from_header
from app.core.cache.exact import CacheEntry, CacheHit, ExactCache
from app.core.cache.semantic import ResponseCache, SemanticCache
from app.core.config import REPO_ROOT, Settings, get_settings
from app.core.conversation import ConversationStore
from app.core.db.conn import get_ops_conn
from app.core.embed import build_embedder
from app.core.inference.client import GatewayClient, build_gateway_client
from app.core.inference.remote import RemotePricing, estimate_tokens
from app.core.monitor.hysteresis import Hysteresis
from app.core.monitor.sampler import ResourceSampler
from app.core.monitor.simulator import ScenarioTrace, Simulator, resolve_scenario
from app.core.rate_limit import SlidingWindowLimiter
from app.router import complexity
from app.router.breaker import CircuitBreaker
from app.router.coalesce import RequestCoalescer
from app.router.decision import decide
from app.router.executor import OFFLINE_MESSAGE, Executor, Outcome
from app.router.fallback import OfflineFallback
from app.router.quota import QuotaLedger
from app.router.schemas import (
    DecisionLogEntry,
    HealthResponse,
    ResourceStatus,
    RouteMeta,
    RouteRequest,
    RouteResponse,
    SimulateRequest,
)

SERVICE_VERSION = "1.0.0"

log = logging.getLogger(__name__)


def _scenarios_dir(settings: Settings):
    return (REPO_ROOT / settings.simulator.scenario_file).parent


def _load_pricing(settings: Settings) -> RemotePricing:
    path = REPO_ROOT / settings.gateway.pricing_file
    if not path.is_file():
        log.warning("pricing file %s missing; using built-in remote-tier defaults", path)
        return RemotePricing()
    return RemotePricing.from_yaml(path)


def _build_sampler(settings: Settings, gateway: GatewayClient, quota: QuotaLedger) -> ResourceSampler:
    sim_cfg = settings.simulator
    simulator = Simulator(loop=sim_cfg.loop)
    if sim_cfg.mode == "scenario":
        try:
            path = resolve_scenario(sim_cfg.scenario_file, _scenarios_dir(settings))
            simulator.set_scenario(ScenarioTrace.from_csv(path))
        except ValueError as exc:  # missing/bad trace: serve live readings rather than not start
            log.warning("simulator falling back to live mode: %s", exc)
    return ResourceSampler(
        simulator, gateway, live_bandwidth_kbps=sim_cfg.live_bandwidth_kbps,
        live_quota_remaining=quota.remaining, interval_s=sim_cfg.sample_interval_s,
        hysteresis=Hysteresis(settings.router.thresholds, settings.router.hysteresis),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    gw = settings.gateway
    app.state.gateway = build_gateway_client(
        use_mock=gw.use_mock, local_url=gw.local_url, remote_url=gw.remote_url,
        timeout_s=gw.timeout_s, tps_prior=gw.tps_prior, tps_alpha=gw.tps_alpha,
        temperature=gw.temperature, local_model=gw.local_model,
        remote_model=gw.remote_model, remote_api_key=gw.remote_api_key,
    )
    get_ops_conn().close()  # applies schema on startup
    app.state.pricing = _load_pricing(settings)
    app.state.quota = QuotaLedger(app.state.pricing.daily_limit, settings.router.quota_unit)
    app.state.breaker = CircuitBreaker(settings.router.breaker)
    app.state.sampler = _build_sampler(settings, app.state.gateway, app.state.quota)
    app.state.embedder = build_embedder(
        gw.use_mock, gw.embed_url, gw.embed_query_instruction
    )
    exact_cache = ExactCache(
        max_entries=settings.cache.max_entries, ttl_s=settings.cache.ttl_hours * 3600,
        index_version=settings.cache.index_version,
    )
    semantic_cache = SemanticCache(
        app.state.embedder, threshold=settings.cache.semantic_threshold,
        max_entries=settings.cache.max_entries, ttl_s=settings.cache.ttl_hours * 3600,
        index_version=settings.cache.index_version,
    )
    app.state.cache = ResponseCache(exact_cache, semantic_cache)
    app.state.coalescer = RequestCoalescer(
        app.state.embedder, semantic_threshold=settings.cache.semantic_threshold
    )
    app.state.conversations = ConversationStore(
        max_recent_turns=settings.conversation.max_recent_turns,
        max_history_tokens=settings.conversation.max_history_tokens,
        max_summary_chars=settings.conversation.max_summary_chars,
    )
    app.state.complexity = complexity.load_or_train(
        REPO_ROOT / settings.router.complexity.model_path, settings.router.complexity.hint_weight
    )
    app.state.limiter = SlidingWindowLimiter(
        settings.router.rate_limit.requests, settings.router.rate_limit.window_s
    )
    log.info("complexity scorer: %s", app.state.complexity.source)
    try:
        app.state.fallback = OfflineFallback.from_adapter()
    except Exception as exc:  # noqa: BLE001 - missing adapter data degrades to generic offline message
        log.warning("offline fallback index unavailable (%s); using static message", exc)
        app.state.fallback = None
    app.state.executor = Executor(
        app.state.gateway, app.state.cache, settings.router,
        pricing=app.state.pricing, breaker=app.state.breaker, quota=app.state.quota,
        fallback=app.state.fallback,
    )
    await app.state.sampler.start()
    yield
    await app.state.sampler.stop()
    await app.state.gateway.aclose()
    await app.state.embedder.aclose()


app = FastAPI(title="AI Request Router", version=SERVICE_VERSION, lifespan=lifespan)


@app.get("/api/v1/health")
async def health() -> JSONResponse:
    gateway = app.state.gateway
    tiers = {tier: await gateway.health(tier) for tier in ("local", "remote")}
    components = {"ops_db": "ok", **{f"{t}_tier": "ok" if up else "down" for t, up in tiers.items()},
                  "remote_breaker": app.state.breaker.state}
    # A tier being down is degraded, not down: the router can still serve cache / offline fallback.
    status = "ok" if all(tiers.values()) else "degraded"
    body = HealthResponse(status=status, components=components, version=SERVICE_VERSION)
    return JSONResponse(content=body.model_dump(), status_code=200)


@app.get("/api/v1/resource-status", response_model=ResourceStatus)
async def resource_status() -> ResourceStatus:
    return ResourceStatus(**app.state.sampler.latest.contract_dict())


def _enforce_rate_limit(request: Request, scope: str) -> None:
    cfg = app.state.settings.router.rate_limit
    if not cfg.enabled:
        return
    client_host = request.client.host if request.client else "unknown"
    key = scope if scope and scope != "global" else f"ip:{client_host}"
    allowed, retry_after = app.state.limiter.allow(key)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded; please slow down",
            headers={"Retry-After": str(retry_after)},
        )


def _bind_scope(req: RouteRequest, authorization: str | None) -> RouteRequest:
    user = optional_user_from_header(authorization, app.state.settings.auth)
    if user is None or user.role == "staff":
        return req
    if req.user_scope not in ("global", user.user_id):
        raise HTTPException(status_code=403, detail="cannot route under another user's scope")
    return req.model_copy(update={"user_scope": user.user_id})


@app.post("/api/v1/route")
async def route(
    req: RouteRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    settings = app.state.settings
    req = _bind_scope(req, authorization)
    _enforce_rate_limit(request, req.user_scope)
    start = time.perf_counter()

    conv_lock = (
        app.state.conversations.lock_for(req.conversation_id)
        if req.conversation_id and req.messages is None
        else nullcontext()
    )
    async with conv_lock:
        # If a conversation_id is supplied without explicit messages, inject bounded thread history.
        conv_messages = (
            app.state.conversations.build_router_messages(req.conversation_id, req.query)
            if req.conversation_id and req.messages is None
            else None
        )
        eff_req = req.model_copy(update={"messages": conv_messages}) if conv_messages is not None else req

        comp = app.state.complexity.score(eff_req.query, eff_req.complexity_hint)
        hit = await app.state.cache.lookup(eff_req.query, eff_req.user_scope, eff_req.messages)
        required = getattr(settings.router.required, comp.label)

        leader_entry = None
        coalesced_outcome: Outcome | None = None
        if hit is None and not eff_req.dry_run and not eff_req.messages:
            entry, is_leader, match_level = await app.state.coalescer.acquire(
                eff_req.query, eff_req.user_scope, eff_req.max_tokens, required
            )
            if is_leader:
                leader_entry = entry
            else:
                wait_s = settings.router.timeouts.local_max_s + settings.router.timeouts.remote_s
                try:
                    shared = await asyncio.wait_for(asyncio.shield(entry.future), timeout=wait_s)
                except TimeoutError:
                    shared = None
                if isinstance(shared, Outcome) and shared.response:
                    if shared.decision.path == "offline_fallback":
                        coalesced_outcome = shared
                    else:
                        q = shared.decision.chosen.quality if shared.decision.chosen else required
                        tier = "remote" if shared.decision.path == "cloud_api" else "local"
                        hit = CacheHit(
                            CacheEntry(shared.response, q, tier, time.time(), time.time() + 3600),
                            match_level or "exact",
                            shared.cached_key or entry.key,
                        )

        snap = app.state.executor.overlay_snapshot(app.state.sampler.latest)
        prompt = " ".join(m.get("content", "") for m in eff_req.messages) if eff_req.messages else eff_req.query
        remote = app.state.executor.remote_context(estimate_tokens(prompt))
        fb_q = app.state.executor.fallback_quality(eff_req)
        decision = decide(comp, snap, settings.router, hit, eff_req.max_tokens, remote=remote,
                          fallback_quality=fb_q)
        decision_ms = round((time.perf_counter() - start) * 1000, 2)

        outcome: Outcome | None = None
        try:
            if coalesced_outcome is not None:
                outcome = Outcome(
                    coalesced_outcome.decision,
                    coalesced_outcome.response,
                    f"{coalesced_outcome.reasoning} (coalesced in-flight)",
                )
            elif eff_req.dry_run:  # decide only (used by the eval)
                outcome = Outcome(decision, "", decision.reasoning)
            else:
                outcome = await app.state.executor.run(eff_req, comp, snap, decision, remote)
        finally:
            if leader_entry is not None:
                app.state.coalescer.release(leader_entry, outcome)

        if (
            eff_req.conversation_id
            and not eff_req.dry_run
            and req.messages is None
            and outcome.response
            and outcome.response != OFFLINE_MESSAGE
        ):
            app.state.conversations.append_turn(eff_req.conversation_id, eff_req.query, outcome.response)

    final = outcome.decision
    body = RouteResponse(
        request_id=req.request_id,
        routed_to=final.path,
        reasoning=outcome.reasoning,
        latency_ms=int((time.perf_counter() - start) * 1000),
        # INR: charged price after a real call, the metered estimate on a dry run; 0 off-remote.
        estimated_cost=outcome.cost if not req.dry_run else (final.chosen.price if final.chosen else 0.0),
        response=outcome.response,
        meta=RouteMeta(
            complexity=comp.label,
            complexity_prob=comp.prob,
            candidates=[c.path for c in final.candidates],
            replanned=outcome.replanned,
            cache_level=final.cache_hit.level if final.cache_hit else None,
            tokens_in=outcome.tokens_in,
            tokens_out=outcome.tokens_out,
        ),
    )
    trace = {
        "candidates": [c.to_dict() for c in decision.candidates],
        "infeasible": decision.infeasible,
        "decision_ms": decision_ms,
        "cached_key": outcome.cached_key,
    }
    if outcome.replanned:
        trace["replan_candidates"] = [c.to_dict() for c in final.candidates]
    _log_decision(req, body, trace, snap.to_dict())

    payload = body.model_dump()
    if settings.strict_contract:
        payload.pop("response", None)
        payload.pop("meta", None)
    return JSONResponse(content=payload, status_code=200)


@app.post("/api/v1/route/stream")
async def route_stream(
    req: RouteRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> StreamingResponse:
    settings = app.state.settings
    req = _bind_scope(req, authorization)
    _enforce_rate_limit(request, req.user_scope)
    start = time.perf_counter()

    async def event_stream():
        conv_lock = (
            app.state.conversations.lock_for(req.conversation_id)
            if req.conversation_id and req.messages is None
            else nullcontext()
        )
        async with conv_lock:
            conv_messages = (
                app.state.conversations.build_router_messages(req.conversation_id, req.query)
                if req.conversation_id and req.messages is None
                else None
            )
            eff_req = req.model_copy(update={"messages": conv_messages}) if conv_messages is not None else req
            comp = app.state.complexity.score(eff_req.query, eff_req.complexity_hint)
            hit = await app.state.cache.lookup(eff_req.query, eff_req.user_scope, eff_req.messages)
            snap = app.state.executor.overlay_snapshot(app.state.sampler.latest)
            prompt = " ".join(m.get("content", "") for m in eff_req.messages) if eff_req.messages else eff_req.query
            remote = app.state.executor.remote_context(estimate_tokens(prompt))
            fb_q = app.state.executor.fallback_quality(eff_req)
            decision = decide(comp, snap, settings.router, hit, eff_req.max_tokens, remote=remote,
                              fallback_quality=fb_q)
            decision_ms = round((time.perf_counter() - start) * 1000, 2)

            outcome: Outcome | None = None
            async for ev in app.state.executor.stream(eff_req, comp, snap, decision, remote):
                if "delta" in ev:
                    yield f"data: {json.dumps({'delta': ev['delta']})}\n\n"
                elif "outcome" in ev:
                    outcome = ev["outcome"]

            assert outcome is not None
            if (
                eff_req.conversation_id
                and not eff_req.dry_run
                and req.messages is None
                and outcome.response
                and outcome.response != OFFLINE_MESSAGE
            ):
                app.state.conversations.append_turn(eff_req.conversation_id, eff_req.query, outcome.response)

            final = outcome.decision
            body = RouteResponse(
                request_id=req.request_id,
                routed_to=final.path,
                reasoning=outcome.reasoning,
                latency_ms=int((time.perf_counter() - start) * 1000),
                estimated_cost=outcome.cost if not req.dry_run else (final.chosen.price if final.chosen else 0.0),
                response=outcome.response,
                meta=RouteMeta(
                    complexity=comp.label,
                    complexity_prob=comp.prob,
                    candidates=[c.path for c in final.candidates],
                    replanned=outcome.replanned,
                    cache_level=final.cache_hit.level if final.cache_hit else None,
                    tokens_in=outcome.tokens_in,
                    tokens_out=outcome.tokens_out,
                ),
            )
            trace = {
                "candidates": [c.to_dict() for c in decision.candidates],
                "infeasible": decision.infeasible,
                "decision_ms": decision_ms,
                "cached_key": outcome.cached_key,
            }
            if outcome.replanned:
                trace["replan_candidates"] = [c.to_dict() for c in final.candidates]
            _log_decision(req, body, trace, snap.to_dict())
            yield f"data: {json.dumps({'done': True, **body.model_dump()})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _log_decision(req: RouteRequest, resp: RouteResponse, trace: dict, snapshot: dict) -> None:
    with get_ops_conn() as conn:
        conn.execute(
            """REPLACE INTO route_log
               (request_id, ts, query, complexity_hint, complexity, complexity_prob, user_scope,
                dry_run, routed_to, reasoning, latency_ms, estimated_cost, tokens_in, tokens_out,
                cache_level, replanned, candidates_json, snapshot_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                req.request_id,
                datetime.now(UTC).isoformat(),
                req.query,
                req.complexity_hint,
                resp.meta.complexity,
                resp.meta.complexity_prob,
                req.user_scope,
                int(req.dry_run),
                resp.routed_to,
                resp.reasoning,
                resp.latency_ms,
                resp.estimated_cost,
                resp.meta.tokens_in,
                resp.meta.tokens_out,
                resp.meta.cache_level,
                int(resp.meta.replanned),
                json.dumps(trace),
                json.dumps(snapshot),
            ),
        )


@app.post("/api/v1/admin/simulate")
async def admin_simulate(
    req: SimulateRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    """live: clear everything. scenario: replay `scenario_file` (default from config) from t=0, or
    hold it at `t_sec`; clears manual overrides. manual: override the given fields on top of whatever
    is running. Returns the resulting snapshot."""
    require_staff_from_header(authorization, app.state.settings.auth)
    sampler: ResourceSampler = app.state.sampler
    sim = sampler.simulator
    if req.mode == "live":
        sim.set_live()
    elif req.mode == "scenario":
        name = req.scenario_file or app.state.settings.simulator.scenario_file
        try:
            path = resolve_scenario(name, _scenarios_dir(app.state.settings))
            trace = ScenarioTrace.from_csv(path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        sim.set_scenario(trace, t_sec=req.t_sec)
    else:
        sim.set_manual(
            ram_available_mb=req.ram_available_mb,
            bandwidth_kbps=req.bandwidth_kbps,
            api_quota_remaining=req.api_quota_remaining,
            cpu_load_pct=req.cpu_load_pct,
        )
    snap = await sampler.sample()
    return {"ok": True, "mode": req.mode, "snapshot": snap.to_dict()}


@app.get("/api/v1/admin/decisions", response_model=list[DecisionLogEntry])
async def admin_decisions(
    since: str | None = Query(default=None),
    limit: int = Query(default=50),
    authorization: str | None = Header(default=None),
) -> list[DecisionLogEntry]:
    require_staff_from_header(authorization, app.state.settings.auth)
    with get_ops_conn() as conn:
        if since:
            rows = conn.execute(
                "SELECT * FROM route_log WHERE ts >= ? ORDER BY ts DESC LIMIT ?", (since, limit)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM route_log ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
    return [
        DecisionLogEntry(
            request_id=r["request_id"],
            ts=r["ts"],
            query=r["query"],
            routed_to=r["routed_to"],
            reasoning=r["reasoning"],
            latency_ms=r["latency_ms"],
            estimated_cost=r["estimated_cost"],
        )
        for r in rows
    ]


@app.get("/api/v1/admin/telemetry")
async def admin_telemetry(
    limit: int = Query(default=200, ge=1, le=1000),
    authorization: str | None = Header(default=None),
) -> dict:
    """Staff-only overview telemetry feed covering route_log and qa_log."""
    require_staff_from_header(authorization, app.state.settings.auth)
    with get_ops_conn() as conn:
        routes = [
            dict(r)
            for r in conn.execute(
                "SELECT request_id, ts, query, routed_to, reasoning, latency_ms, estimated_cost, "
                "tokens_in, tokens_out, cache_level, replanned "
                "FROM route_log WHERE dry_run = 0 ORDER BY ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        ]
        qas = [
            dict(r)
            for r in conn.execute(
                "SELECT id, ts, user_id, conversation_id, question, intent, path, confidence, abstained "
                "FROM qa_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        ]
    return {"routes": routes, "qas": qas}
