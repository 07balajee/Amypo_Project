"""Remote tier (cloud_api): pricing + RTT, circuit breaker, quota ledger, decision rules, executor."""
import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from app.core.cache.exact import ExactCache
from app.core.config import BreakerConfig, RouterConfig
from app.core.inference.mock import MockGateway
from app.core.inference.remote import RemotePricing, estimate_tokens
from app.core.monitor.snapshot import Snapshot
from app.router.breaker import CircuitBreaker
from app.router.complexity import ComplexityResult
from app.router.decision import RemoteContext, decide, remote_feasibility, scarcity
from app.router.executor import OFFLINE_MESSAGE, Executor
from app.router.quota import QuotaLedger
from app.router.schemas import RouteRequest

CFG = RouterConfig()
PRICING = RemotePricing()  # 0.25 / 1.0 INR per 1K in/out, min 0.02, 500 requests/day, 120 ms + 4 KB


def snap(**kw) -> Snapshot:
    base = {"ram_available_mb": 3000, "cpu_load_pct": 30, "bandwidth_kbps": 900,
            "api_quota_remaining": 480, "source": "manual", "sampled_at": "t",
            "local_tps": 30.0, "remote_tps": 15.0}
    return Snapshot(**{**base, **kw})


def comp(label: str) -> ComplexityResult:
    return ComplexityResult(label, 0.8)


def ctx(state: str = "closed", prompt_tokens: int = 20) -> RemoteContext:
    return RemoteContext(PRICING, state, prompt_tokens)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


# --- pricing / network --------------------------------------------------------------------------

def test_pricing_loads_the_synthetic_file():
    from app.core.config import REPO_ROOT

    p = RemotePricing.from_yaml(REPO_ROOT / "data/synthetic/pricing.yaml")
    assert (p.input_per_1k, p.output_per_1k, p.daily_limit, p.quota_unit) == (0.25, 1.0, 500, "requests")


@pytest.mark.parametrize("tin, tout, expected", [
    (1000, 1000, 1.25),
    (100, 256, 0.281),
    (1, 1, 0.02),            # the minimum charge applies
])
def test_price(tin, tout, expected):
    assert PRICING.price(tin, tout) == pytest.approx(expected)


@pytest.mark.parametrize("bw, expected", [(64, 0.12 + 32 / 64), (1000, 0.12 + 0.032), (0, None)])
def test_rtt_grows_as_bandwidth_falls(bw, expected):
    rtt = PRICING.rtt_s(bw)
    assert rtt == pytest.approx(expected) if expected else rtt > 1000  # 0 kbps: effectively never


def test_estimate_tokens():
    assert estimate_tokens("one two three four five six seven eight nine ten") == 13
    assert estimate_tokens("") == 1


# --- circuit breaker ----------------------------------------------------------------------------

def test_breaker_opens_after_three_failures_in_window_then_half_opens():
    clock = Clock()
    b = CircuitBreaker(BreakerConfig(), clock)
    for _ in range(2):
        b.record_failure()
        clock.t += 5
    assert b.state == "closed"
    b.record_failure()
    assert b.state == "open" and not b.allow()
    assert b.describe().startswith("open (3 failures in 30 s; retry in 20 s")
    clock.t += 20
    assert b.state == "half_open"
    assert b.allow() and not b.allow()  # exactly one trial at a time
    b.record_success()
    assert b.state == "closed" and b.allow()


def test_breaker_failures_outside_the_window_expire():
    clock = Clock()
    b = CircuitBreaker(BreakerConfig(), clock)
    b.record_failure()
    clock.t += 31
    b.record_failure()
    b.record_failure()
    assert b.state == "closed"


def test_failed_half_open_trial_reopens_for_a_full_cooldown():
    clock = Clock()
    b = CircuitBreaker(BreakerConfig(), clock)
    for _ in range(3):
        b.record_failure()
    clock.t += 20
    assert b.allow()
    b.record_failure()
    assert b.state == "open"
    clock.t += 19
    assert b.state == "open"
    clock.t += 1
    assert b.state == "half_open"


# --- quota ledger -------------------------------------------------------------------------------

def test_ledger_counts_persists_and_survives_restart(isolated_settings):
    q = QuotaLedger(500, "requests")
    assert q.remaining() == 500
    assert q.consume("r1", 40, 200) == 499
    assert q.consume("r2", 40, 200) == 498
    assert QuotaLedger(500, "requests").remaining() == 498  # restart re-reads today's rows


def test_ledger_token_unit(isolated_settings):
    q = QuotaLedger(10_000, "tokens")
    assert q.consume("r1", 40, 200) == 10_000 - 240


def test_ledger_resets_at_midnight_utc(isolated_settings):
    now = [datetime(2026, 10, 5, 23, 59, tzinfo=UTC)]
    q = QuotaLedger(500, "requests", clock=lambda: now[0])
    q.consume("r1", 1, 1)
    assert q.remaining() == 499
    now[0] += timedelta(minutes=2)
    assert q.remaining() == 500
    assert QuotaLedger(500, "requests", clock=lambda: now[0]).remaining() == 500


def test_ledger_rejects_unknown_unit(isolated_settings):
    with pytest.raises(ValueError, match="quota_unit"):
        QuotaLedger(500, "dollars")


# --- decision -----------------------------------------------------------------------------------

@pytest.mark.parametrize("kw, label, state, feasible, fragment", [
    ({}, "low", "closed", True, "bandwidth 900 kbps >= 64 kbps floor, quota 480/500, breaker closed"),
    ({"bandwidth_kbps": 64}, "low", "closed", True, "bandwidth 64 kbps >= 64"),     # exactly at floor
    ({"bandwidth_kbps": 48}, "low", "closed", False, "bandwidth 48 kbps < 64 kbps floor"),
    ({"api_quota_remaining": 0}, "high", "closed", False, "quota exhausted (0 of 500 requests left)"),
    ({"api_quota_remaining": 99}, "medium", "closed", False, "quota 99/500 (20%) < 20% reserve"),
    ({"api_quota_remaining": 99}, "high", "closed", True, "quota 99/500"),          # reserve is for high
    ({"api_quota_remaining": 100}, "low", "closed", True, "quota 100/500"),         # exactly 20%: ok
    ({}, "low", "open (3 failures in 30 s; retry in 12 s)", False, "breaker open (3 failures"),
    ({}, "low", "half_open", True, "breaker half_open"),
])
def test_remote_feasibility(kw, label, state, feasible, fragment):
    ok, why = remote_feasibility(snap(**kw), CFG, ctx(state), label)
    assert ok is feasible and fragment in why


@pytest.mark.parametrize("quota, expected", [(500, 1.0), (250, 2.0), (0, 3.0), (600, 1.0)])
def test_scarcity(quota, expected):
    assert scarcity(snap(api_quota_remaining=quota), CFG, 500) == pytest.approx(expected)


def test_low_and_medium_stay_local_high_goes_remote():
    for label, path in [("low", "local_model"), ("medium", "local_model"), ("high", "cloud_api")]:
        assert decide(comp(label), snap(), CFG, None, 256, remote=ctx()).path == path


def test_remote_candidate_cost_is_price_times_scarcity():
    d = decide(comp("high"), snap(api_quota_remaining=250), CFG, None, 256, remote=ctx(prompt_tokens=100))
    c = d.chosen
    assert c.path == "cloud_api" and c.price == pytest.approx(0.281)
    assert c.cost == pytest.approx(0.281 * 2.0, abs=1e-3)
    assert "cost 0.28 INR x scarcity 2.00 = 0.56" in d.reasoning


def test_local_down_sends_low_complexity_to_remote():
    d = decide(comp("low"), snap(ram_available_mb=900), CFG, None, 256, remote=ctx())
    assert d.path == "cloud_api" and "RAM 900 MB < 1500 MB floor" in d.reasoning


def test_without_remote_context_cloud_api_is_not_considered():
    d = decide(comp("high"), snap(), CFG, None, 256)
    assert d.infeasible["cloud_api"] == "remote tier not configured" and d.path == "local_model"


def test_remote_latency_includes_rtt_and_queue():
    d = decide(comp("high"), snap(bandwidth_kbps=64, remote_queue=1), CFG, None, 150, remote=ctx())
    assert d.chosen.latency_s == pytest.approx(0.62 + 2 * 150 / 15.0)


# --- executor -----------------------------------------------------------------------------------

def req(**kw) -> RouteRequest:
    return RouteRequest(**{"request_id": "r", "query": "Design a cache in detail", **kw})


def executor(gw, breaker=None, quota=None, cache=None):
    return Executor(gw, cache if cache is not None else ExactCache(), CFG, pricing=PRICING,
                    breaker=breaker or CircuitBreaker(BreakerConfig()), quota=quota)


async def run_high(ex, s=None, r=None):
    s = s or snap()
    r = r or req()
    remote = ex.remote_context(20)
    d = decide(comp("high"), s, CFG, None, r.max_tokens, remote=remote)
    return await ex.run(r, comp("high"), s, d, remote)


def test_remote_success_is_charged_metered_and_cached(isolated_settings):
    quota = QuotaLedger(500, "requests")
    cache = ExactCache()
    out = asyncio.run(run_high(executor(MockGateway(), quota=quota, cache=cache)))
    assert out.decision.path == "cloud_api" and out.response.startswith("[mock:remote:")
    assert out.cost == PRICING.price(out.tokens_in, out.tokens_out) and out.cost > 0
    assert quota.remaining() == 499
    assert cache.lookup("design a cache in detail", "global").entry.tier == "remote"


def test_remote_failure_counts_on_breaker_and_replans_to_local():
    breaker = CircuitBreaker(BreakerConfig())
    out = asyncio.run(run_high(executor(MockGateway(fail_tiers={"remote"}), breaker)))
    assert out.replanned and out.decision.path == "local_model" and out.cost == 0
    assert "cloud_api failed (unavailable" in out.reasoning
    assert "cloud_api: excluded after failure" not in out.reasoning  # infeasible dict, not a note
    assert out.decision.infeasible["cloud_api"] == "excluded after failure"


def test_three_remote_failures_open_the_breaker_and_remote_is_skipped():
    breaker = CircuitBreaker(BreakerConfig())
    ex = executor(MockGateway(fail_tiers={"remote"}), breaker)
    for _ in range(3):
        asyncio.run(run_high(ex))
    assert breaker.state == "open"
    remote = ex.remote_context(20)
    d = decide(comp("high"), snap(), CFG, None, 256, remote=remote)
    assert d.path == "local_model" and "breaker open (3 failures in 30 s" in d.reasoning


def test_remote_timeout_counts_on_breaker():
    cfg = RouterConfig(timeouts={"remote_s": 0.3})
    breaker = CircuitBreaker(BreakerConfig(failures=1))
    ex = Executor(MockGateway(latency_s=1.0), ExactCache(), cfg, pricing=PRICING, breaker=breaker)
    remote = ex.remote_context(20)
    d = decide(comp("high"), snap(), cfg, None, 256, remote=remote)
    out = asyncio.run(ex.run(req(), comp("high"), snap(), d, remote))
    assert breaker.state == "open"
    assert out.replanned and "cloud_api failed (timeout" in out.reasoning


def test_both_tiers_failing_ends_at_offline_fallback_after_one_replan():
    out = asyncio.run(run_high(executor(MockGateway(fail_tiers={"remote", "local"}))))
    assert out.decision.path == "offline_fallback" and out.response == OFFLINE_MESSAGE
    assert out.replanned and "local_model failed too (unavailable) -> offline_fallback" in out.reasoning


def test_breaker_opened_after_decision_is_honoured():
    clock = Clock()
    breaker = CircuitBreaker(BreakerConfig(), clock)
    ex = executor(MockGateway(), breaker)
    remote = ex.remote_context(20)
    d = decide(comp("high"), snap(), CFG, None, 256, remote=remote)  # decided while closed
    for _ in range(3):
        breaker.record_failure()
    out = asyncio.run(ex.run(req(), comp("high"), snap(), d, remote))
    assert out.decision.path == "local_model" and "breaker open" in out.reasoning
