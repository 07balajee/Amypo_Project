"""Burst handling: inflight snapshot overlay, remote queue cap/semaphore, and single-flight coalescing."""
from __future__ import annotations

import asyncio

import httpx

from app.core.cache.exact import ExactCache
from app.core.config import BreakerConfig, RouterConfig
from app.core.embed import HashEmbedder
from app.core.inference.client import GenerateResult
from app.core.inference.mock import MockGateway
from app.core.inference.remote import RemotePricing
from app.core.monitor.snapshot import Snapshot
from app.router.breaker import CircuitBreaker
from app.router.coalesce import RequestCoalescer
from app.router.complexity import ComplexityResult
from app.router.decision import RemoteContext, decide, remote_feasibility
from app.router.executor import Executor
from app.router.schemas import RouteRequest

CFG = RouterConfig()
PRICING = RemotePricing()


def _snap(**kw) -> Snapshot:
    base = {
        "ram_available_mb": 3000, "cpu_load_pct": 30, "bandwidth_kbps": 900,
        "api_quota_remaining": 480, "source": "manual", "sampled_at": "t",
        "local_tps": 30.0, "remote_tps": 15.0,
    }
    return Snapshot(**{**base, **kw})


class SlowCountingGateway(MockGateway):
    def __init__(self, delay_s: float = 0.05) -> None:
        super().__init__()
        self.delay_s = delay_s
        self.calls: dict[str, int] = {"local": 0, "remote": 0}
        self.active_remote = 0
        self.peak_remote = 0

    async def generate(self, tier, messages, max_tokens, timeout_s=None) -> GenerateResult:
        self.calls[tier] += 1
        if tier == "remote":
            self.active_remote += 1
            self.peak_remote = max(self.peak_remote, self.active_remote)
            await asyncio.sleep(self.delay_s)
            self.active_remote -= 1
        else:
            await asyncio.sleep(self.delay_s)
        return await super().generate(tier, messages, max_tokens, timeout_s)


def test_remote_queue_cap_makes_cloud_infeasible():
    ctx = RemoteContext(PRICING, "closed", 20)
    ok, why = remote_feasibility(_snap(remote_queue=CFG.thresholds.remote_max_queue), CFG, ctx, "high")
    assert not ok
    assert f"queue {CFG.thresholds.remote_max_queue} >=" in why


def test_inflight_overlay_triggers_fast_backpressure():
    gw = SlowCountingGateway(delay_s=0.08)
    comp = ComplexityResult("low", 0.9)
    base_snap = _snap(local_queue=0, remote_queue=0)

    async def go(with_remote: bool):
        ex = Executor(gw, ExactCache(), CFG, pricing=PRICING, breaker=CircuitBreaker(BreakerConfig()))
        tasks = []
        decisions = []
        for i in range(6):
            live = ex.overlay_snapshot(base_snap)
            rem = ex.remote_context(20) if with_remote else None
            d = decide(comp, live, CFG, None, 64, remote=rem)
            decisions.append(d)
            r = RouteRequest(request_id=f"q-{with_remote}-{i}", query=f"unique query {with_remote} {i}", max_tokens=64)
            tasks.append(asyncio.create_task(ex.run(r, comp, live, d, rem)))
            await asyncio.sleep(0.005)
        await asyncio.gather(*tasks)
        return decisions

    async def run_all():
        return await go(False), await go(True)

    decs_no_remote, decs_with_remote = asyncio.run(run_all())

    # Without remote: first 4 enter local_model (queues 0..3), 5th & 6th fail fast at queue >= 4
    assert [d.path for d in decs_no_remote[:4]] == ["local_model"] * 4
    assert [d.path for d in decs_no_remote[4:]] == ["offline_fallback", "offline_fallback"]
    assert "queue 4 >= 4 max" in decs_no_remote[4].infeasible["local_model"]

    # With remote: real-time queue depth spills burst requests onto cloud_api cleanly
    assert "local_model" in [d.path for d in decs_with_remote]
    assert "cloud_api" in [d.path for d in decs_with_remote]


def test_remote_concurrency_semaphore_caps_at_one():
    gw = SlowCountingGateway(delay_s=0.04)
    ex = Executor(gw, ExactCache(), CFG, pricing=PRICING, breaker=CircuitBreaker(BreakerConfig()))
    comp = ComplexityResult("high", 0.9)
    s = _snap()

    async def go():
        remote = ex.remote_context(20)
        d = decide(comp, s, CFG, None, 64, remote=remote)
        reqs = [RouteRequest(request_id=f"r-{i}", query=f"high query {i}", max_tokens=64) for i in range(4)]
        await asyncio.gather(*(ex.run(r, comp, s, d, remote) for r in reqs))

    asyncio.run(go())
    assert gw.peak_remote == CFG.concurrency.remote == 1


def test_coalescer_deduplicates_exact_and_semantic_and_respects_scope():
    async def go():
        coal = RequestCoalescer(HashEmbedder(), semantic_threshold=0.65)
        e1, leader1, lvl1 = await coal.acquire("Explain HashMap in Java", "global", 100, 1)
        assert leader1 and lvl1 is None

        # Exact concurrent duplicate -> coalesced
        e2, leader2, lvl2 = await coal.acquire("explain hashmap in java?", "global", 100, 1)
        assert not leader2 and e2 is e1 and lvl2 == "exact"

        # Paraphrase in same scope -> semantic coalesced
        e3, leader3, lvl3 = await coal.acquire("Can you explain HashMap in Java?", "global", 100, 1)
        assert not leader3 and e3 is e1 and lvl3 == "semantic"

        # Different scope -> separate leader (no cross-scope leak)
        e4, leader4, _ = await coal.acquire("Explain HashMap in Java", "S2023CS041", 100, 1)
        assert leader4 and e4 is not e1

        coal.release(e1, "done")
        coal.release(e4, "done-user")
        assert len(coal) == 0

    asyncio.run(go())


def test_end_to_end_burst_coalesces_into_single_generation(isolated_settings):
    from app.router import api as router_api

    gw = SlowCountingGateway(delay_s=0.06)

    async def go():
        async with router_api.lifespan(router_api.app):
            router_api.app.state.gateway = gw
            router_api.app.state.executor._gateway = gw
            router_api.app.state.coalescer.semantic_threshold = 0.65
            transport = httpx.ASGITransport(app=router_api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                queries = [
                    "What is the difference between HashMap and Hashtable in Java?",
                    "What is the difference between HashMap and Hashtable in Java?",
                    "Can you tell me the difference between HashMap and Hashtable in Java?",
                    "what is the difference between hashmap and hashtable in java",
                    "What is the difference between HashMap and Hashtable in Java?",
                ]
                resps = await asyncio.gather(*(
                    client.post("/api/v1/route", json={"request_id": f"b-{i}", "query": q})
                    for i, q in enumerate(queries)
                ))
            return [r.json() for r in resps]

    bodies = asyncio.run(go())
    assert gw.calls["local"] == 1 and gw.calls["remote"] == 0
    assert sum(1 for b in bodies if b["routed_to"] == "local_model") == 1
    assert sum(1 for b in bodies if b["routed_to"] == "cache") == 4
    assert len({b["response"] for b in bodies}) == 1
