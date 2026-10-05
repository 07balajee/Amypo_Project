"""Executor: generation, cache admission, timeout -> one re-plan, local concurrency limit."""
import asyncio

import pytest

from app.core.cache.exact import ExactCache
from app.core.config import RouterConfig
from app.core.inference.client import GenerateResult
from app.core.inference.mock import MockGateway
from app.core.monitor.snapshot import Snapshot
from app.router.complexity import ComplexityResult
from app.router.decision import decide
from app.router.executor import OFFLINE_MESSAGE, Executor, local_timeout_s
from app.router.schemas import RouteRequest

CFG = RouterConfig()
SNAP = Snapshot(3000, 30, 900, 480, "manual", "t", local_tps=30.0)
LOW = ComplexityResult("low", 0.8)


def req(**kw) -> RouteRequest:
    return RouteRequest(**{"request_id": "r", "query": "Define an index", **kw})


async def run(gw, r, cache=None):
    cache = cache if cache is not None else ExactCache()  # empty ExactCache is falsy
    d = decide(LOW, SNAP, CFG, cache.lookup(r.query, r.user_scope, r.messages), r.max_tokens)
    return await Executor(gw, cache, CFG).run(r, LOW, SNAP, d), cache


@pytest.mark.parametrize("max_tokens, tps, expected", [
    (256, 30.0, 256 * 2 / 30),   # the 2 x max_tokens / tps rule
    (16, 30.0, 10.0),            # floored for prompt processing / cold model
    (4096, 30.0, 25.0),          # capped
    (256, 0.0, 25.0),            # no throughput estimate yet: cap, never divide by zero
])
def test_local_timeout(max_tokens, tps, expected):
    assert local_timeout_s(max_tokens, tps, CFG) == pytest.approx(expected)


def test_local_success_is_admitted_to_cache():
    out, cache = asyncio.run(run(MockGateway(), req()))
    assert out.decision.path == "local_model" and out.response.startswith("[mock:local:")
    assert out.cached_key and cache.lookup("define an index", "global").entry.quality == 3


def test_truncated_output_is_not_cached():
    out, cache = asyncio.run(run(MockGateway(), req(query="one two three four five six seven eight nine ten",
                                                    max_tokens=2)))
    assert out.cached_key is None and len(cache) == 0


def test_second_identical_request_served_from_cache():
    gw = MockGateway()
    _, cache = asyncio.run(run(gw, req()))
    out, _ = asyncio.run(run(gw, req(query="define an INDEX"), cache))
    assert out.decision.path == "cache" and out.tokens_out == 0


def test_local_failure_replans_to_offline():
    out, cache = asyncio.run(run(MockGateway(fail_tiers={"local"}), req()))
    assert out.replanned and out.decision.path == "offline_fallback"
    assert out.response == OFFLINE_MESSAGE
    assert "local_model failed (unavailable" in out.reasoning and "re-plan:" in out.reasoning
    assert len(cache) == 0


def test_local_timeout_replans_to_offline():
    cfg = RouterConfig(timeouts={"local_max_s": 0.05, "local_min_s": 0.05})
    gw = MockGateway(latency_s=1.0)
    r = req()

    async def go():
        d = decide(LOW, SNAP, cfg, None, r.max_tokens)
        return await Executor(gw, ExactCache(), cfg).run(r, LOW, SNAP, d)

    out = asyncio.run(go())
    assert out.replanned and out.decision.path == "offline_fallback"
    assert "timeout" in out.reasoning


class CountingGateway(MockGateway):
    def __init__(self) -> None:
        super().__init__()
        self.active = self.peak = 0

    async def generate(self, tier, messages, max_tokens, timeout_s=None) -> GenerateResult:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        return await super().generate(tier, messages, max_tokens, timeout_s)


def test_at_most_two_concurrent_local_generations():
    gw = CountingGateway()

    async def go():
        ex = Executor(gw, ExactCache(), CFG)
        reqs = [req(request_id=f"r{i}", query=f"question {i}") for i in range(6)]
        await asyncio.gather(*(ex.run(r, LOW, SNAP, decide(LOW, SNAP, CFG, None, 256)) for r in reqs))

    asyncio.run(go())
    assert gw.peak == CFG.concurrency.local == 2
