"""Hysteresis: flags flip only after 3 consecutive samples past threshold +/- 10%."""
import asyncio
from itertools import pairwise

import pytest

from app.core.config import REPO_ROOT, RouterConfig, Thresholds
from app.core.config import Hysteresis as HysteresisConfig
from app.core.inference.mock import MockGateway
from app.core.inference.remote import RemotePricing
from app.core.monitor.hysteresis import Flag, Hysteresis
from app.core.monitor.sampler import ResourceSampler
from app.core.monitor.simulator import ScenarioTrace, Simulator
from app.core.monitor.snapshot import Snapshot
from app.router.complexity import ComplexityResult
from app.router.decision import RemoteContext, decide, local_feasibility, remote_feasibility

CFG = RouterConfig()


def run(flag: Flag, values) -> list[bool]:
    return [flag.update(v) for v in values]


def floor_flag() -> Flag:
    return Flag(64, "floor", 0.10, 3)  # band: bad below 57.6, good at/above 70.4


def test_first_sample_takes_the_raw_state():
    assert floor_flag().update(63) is False
    assert floor_flag().update(64) is True


@pytest.mark.parametrize("values, expected_last", [
    ([100, 60, 60, 60, 60], True),           # inside the band: never flips
    ([100, 57, 57], True),                   # only 2 samples past the margin
    ([100, 57, 57, 57], False),              # 3 in a row: flips
    ([100, 57, 57, 60, 57, 57], True),       # streak broken by an in-band sample
    ([100, 57.6, 57.6, 57.6], True),         # exactly at the margin is not past it
])
def test_floor_turns_bad_only_after_three_samples_past_margin(values, expected_last):
    assert run(floor_flag(), values)[-1] is expected_last


def test_floor_recovery_needs_three_samples_at_or_above_upper_margin():
    f = floor_flag()
    assert run(f, [10, 66, 66, 66, 66]) == [False] * 5        # above floor but inside the band
    assert run(f, [70.4, 70.4, 70.4]) == [False, False, True]


def test_ceiling_flag():
    f = Flag(90, "ceiling", 0.10, 3)  # bad at/above 99, good below 81
    assert run(f, [50, 95, 95, 95]) == [True] * 4
    assert run(f, [99, 99, 99]) == [True, True, False]
    assert run(f, [85, 85, 85, 80, 80, 80]) == [False] * 5 + [True]


def test_reset_returns_to_raw():
    f = floor_flag()
    run(f, [100, 57, 57])
    f.reset()
    assert f.update(57) is False


def flips(states: list[bool]) -> int:
    return sum(a != b for a, b in pairwise(states))


def test_flapping_trace_is_damped():
    """flapping.csv: bandwidth alternates 58 / 72 kbps every 10 s around the 64 kbps floor."""
    trace = ScenarioTrace.from_csv(REPO_ROOT / "data/synthetic/scenarios/flapping.csv")
    bw = [trace.at(t)["bandwidth_kbps"] for t in range(300)]  # sampled at 1 Hz
    raw = [b >= 64 for b in bw]
    smoothed = run(floor_flag(), bw)
    assert flips(raw) >= 20
    assert flips(smoothed) <= 1  # 58 is inside the band, so once up it stays up


def test_hysteresis_maps_watched_fields():
    h = Hysteresis(Thresholds(), HysteresisConfig())
    out = h.update({"ram_available_mb": 3000, "cpu_load_pct": 30, "bandwidth_kbps": 900,
                    "api_quota_remaining": 1})
    assert out == {"ram_available_mb": True, "cpu_load_pct": True, "bandwidth_kbps": True}


def test_sampler_publishes_flags_and_resets_on_simulator_change():
    sim = Simulator()
    sampler = ResourceSampler(sim, MockGateway(), 1000, 500,
                              hysteresis=Hysteresis(Thresholds(), HysteresisConfig()))

    async def go():
        sim.set_manual(bandwidth_kbps=900)
        assert (await sampler.sample()).feasible["bandwidth_kbps"] is True
        # The reading drops below the floor without a deliberate change: flag is held.
        sim._overrides["bandwidth_kbps"] = 40.0  # as a live/scenario reading would
        held = [(await sampler.sample()).feasible["bandwidth_kbps"] for _ in range(3)]
        assert held == [True, True, False]
        # A deliberate change (admin simulate) resets to the raw comparison immediately.
        sim.set_manual(bandwidth_kbps=900)
        assert (await sampler.sample()).feasible["bandwidth_kbps"] is True

    asyncio.run(go())


def test_no_hysteresis_means_no_flags():
    sampler = ResourceSampler(Simulator(), MockGateway(), 1000, 500)
    assert asyncio.run(sampler.sample()).feasible is None


# --- decision uses the flags and explains them --------------------------------------------------

def snap(feasible=None, **kw) -> Snapshot:
    base = {"ram_available_mb": 3000, "cpu_load_pct": 30, "bandwidth_kbps": 900,
            "api_quota_remaining": 480, "source": "scenario", "sampled_at": "t",
            "local_tps": 30.0, "remote_tps": 15.0}
    return Snapshot(**{**base, **kw}, feasible=feasible)


ALL_OK = {"ram_available_mb": True, "cpu_load_pct": True, "bandwidth_kbps": True}


def test_held_feasible_bandwidth_is_explained():
    s = snap({**ALL_OK}, bandwidth_kbps=58)
    ok, why = remote_feasibility(s, CFG, RemoteContext(RemotePricing(), "closed", 10), "high")
    assert ok
    assert "bandwidth 58 kbps < 64 kbps floor, held feasible by hysteresis " \
           "(flips after 3 samples below 57.6 kbps)" in why


def test_held_infeasible_ram_is_explained():
    s = snap({**ALL_OK, "ram_available_mb": False}, ram_available_mb=1600)
    ok, why = local_feasibility(s, CFG)
    assert not ok
    assert "RAM 1600 MB >= 1500 MB floor, held infeasible by hysteresis " \
           "(recovers after 3 samples at/above 1650 MB)" in why


def test_held_cpu_ceiling_is_explained():
    ok, why = local_feasibility(snap({**ALL_OK}, cpu_load_pct=95), CFG)
    assert ok and "CPU 95% >= 90% ceiling, held feasible by hysteresis " \
                  "(flips after 3 samples at/above 99%)" in why


def test_agreeing_flags_change_nothing():
    plain = decide(ComplexityResult("low", 0.8), snap(), CFG, None, 256)
    flagged = decide(ComplexityResult("low", 0.8), snap(ALL_OK), CFG, None, 256)
    assert plain.reasoning == flagged.reasoning and plain.path == flagged.path


def test_flapping_scenario_keeps_high_complexity_on_one_route():
    """Replay flapping.csv at 1 Hz through flags + decide(): one route change at most."""
    trace = ScenarioTrace.from_csv(REPO_ROOT / "data/synthetic/scenarios/flapping.csv")
    h = Hysteresis(Thresholds(), HysteresisConfig())
    remote = RemoteContext(RemotePricing(), "closed", 20)
    routes = []
    for t in range(300):
        values = trace.at(t)
        s = snap(h.update(values), **values)
        routes.append(decide(ComplexityResult("high", 0.9), s, CFG, None, 256, remote=remote).path)
    raw_routes = [decide(ComplexityResult("high", 0.9), snap(None, **trace.at(t)), CFG, None, 256,
                         remote=remote).path for t in range(300)]
    assert flips([r == "cloud_api" for r in raw_routes]) >= 20
    assert flips([r == "cloud_api" for r in routes]) <= 1
