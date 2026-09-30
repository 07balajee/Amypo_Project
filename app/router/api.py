"""Router service — POST /api/v1/route, GET /api/v1/resource-status, GET /api/v1/health,
/api/v1/admin/*. See CLAUDE.md §6 for the exact contract and §14 M0 for this milestone's scope:
a working skeleton with stub decision logic (always local_model) — the real decision engine
(cache/remote/offline candidates, feasibility, hysteresis, breaker) lands in M3/M5.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from app.core.config import REPO_ROOT, Settings, get_settings
from app.core.db.conn import get_ops_conn
from app.core.inference.client import GatewayClient, GatewayError, build_gateway_client
from app.core.monitor.sampler import ResourceSampler
from app.core.monitor.simulator import ScenarioTrace, Simulator, resolve_scenario
from app.router import complexity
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
OFFLINE_MESSAGE = "This request needs a model and none is available right now; please try again shortly."

log = logging.getLogger(__name__)


def _scenarios_dir(settings: Settings):
    return (REPO_ROOT / settings.simulator.scenario_file).parent


def _build_sampler(settings: Settings, gateway: GatewayClient) -> ResourceSampler:
    sim_cfg = settings.simulator
    pricing_path = REPO_ROOT / settings.gateway.pricing_file
    daily_quota = 0.0
    if pricing_path.is_file():
        pricing = yaml.safe_load(pricing_path.read_text(encoding="utf-8")) or {}
        daily_quota = float(pricing.get("quota", {}).get("daily_limit", 0))
    simulator = Simulator(loop=sim_cfg.loop)
    if sim_cfg.mode == "scenario":
        try:
            path = resolve_scenario(sim_cfg.scenario_file, _scenarios_dir(settings))
            simulator.set_scenario(ScenarioTrace.from_csv(path))
        except ValueError as exc:  # missing/bad trace: serve live readings rather than not start
            log.warning("simulator falling back to live mode: %s", exc)
    return ResourceSampler(
        simulator, gateway, live_bandwidth_kbps=sim_cfg.live_bandwidth_kbps,
        live_quota_remaining=daily_quota, interval_s=sim_cfg.sample_interval_s,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    gw = settings.gateway
    app.state.gateway = build_gateway_client(
        use_mock=gw.use_mock, local_url=gw.local_url, remote_url=gw.remote_url,
        timeout_s=gw.timeout_s, tps_prior=gw.tps_prior, tps_alpha=gw.tps_alpha,
    )
    get_ops_conn().close()  # applies schema on startup
    app.state.sampler = _build_sampler(settings, app.state.gateway)
    await app.state.sampler.start()
    yield
    await app.state.sampler.stop()
    await app.state.gateway.aclose()


app = FastAPI(title="AI Request Router", version=SERVICE_VERSION, lifespan=lifespan)


@app.get("/api/v1/health")
async def health() -> JSONResponse:
    gateway = app.state.gateway
    tiers = {tier: await gateway.health(tier) for tier in ("local", "remote")}
    components = {"ops_db": "ok", **{f"{t}_tier": "ok" if up else "down" for t, up in tiers.items()}}
    # A tier being down is degraded, not down: the router can still serve cache / offline fallback.
    status = "ok" if all(tiers.values()) else "degraded"
    body = HealthResponse(status=status, components=components, version=SERVICE_VERSION)
    return JSONResponse(content=body.model_dump(), status_code=200)


@app.get("/api/v1/resource-status", response_model=ResourceStatus)
async def resource_status() -> ResourceStatus:
    return ResourceStatus(**app.state.sampler.latest.contract_dict())


@app.post("/api/v1/route")
async def route(req: RouteRequest) -> JSONResponse:
    settings = app.state.settings
    start = time.perf_counter()

    snap = app.state.sampler.latest
    comp = complexity.score(req.query, req.complexity_hint)
    routed_to = "local_model"
    reasoning = (
        f"M0 stub decision engine: always routes to local_model "
        f"(complexity={comp.label}, prob={comp.prob}); full candidate scoring lands in M5."
    )

    tokens_in = tokens_out = 0
    response_text = ""
    if not req.dry_run:
        messages = req.messages or [{"role": "user", "content": req.query}]
        try:
            result = await app.state.gateway.generate("local", messages, req.max_tokens)
            response_text = result.text
            tokens_in, tokens_out = result.tokens_in, result.tokens_out
        except GatewayError as exc:
            # Until the M5 executor (re-plan, breaker) exists: never 500, never fabricate.
            routed_to = "offline_fallback"
            reasoning = f"local_model failed ({exc.kind}: {exc}) -> offline_fallback; no other tier yet (M5)."
            response_text = OFFLINE_MESSAGE

    latency_ms = int((time.perf_counter() - start) * 1000)
    estimated_cost = 0.0

    body = RouteResponse(
        request_id=req.request_id,
        routed_to=routed_to,
        reasoning=reasoning,
        latency_ms=latency_ms,
        estimated_cost=estimated_cost,
        response=response_text,
        meta=RouteMeta(
            complexity=comp.label,
            complexity_prob=comp.prob,
            candidates=[routed_to],
            replanned=False,
            cache_level=None,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        ),
    )

    _log_decision(req, body, snap.to_dict())

    payload = body.model_dump()
    if settings.strict_contract:
        payload.pop("response", None)
        payload.pop("meta", None)
    return JSONResponse(content=payload, status_code=200)


def _log_decision(req: RouteRequest, resp: RouteResponse, snapshot: dict) -> None:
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
                ",".join(resp.meta.candidates),
                json.dumps(snapshot),
            ),
        )


@app.post("/api/v1/admin/simulate")
async def admin_simulate(req: SimulateRequest) -> dict:
    """live: clear everything. scenario: replay `scenario_file` (default from config) from t=0, or
    hold it at `t_sec`; clears manual overrides. manual: override the given fields on top of whatever
    is running. Returns the resulting snapshot."""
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
async def admin_decisions(since: str | None = Query(default=None), limit: int = Query(default=50)) -> list[DecisionLogEntry]:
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
