"""Simulator layering + scenario replay, and the sampler that turns them into Snapshots."""
import asyncio
from pathlib import Path

import pytest

from app.core.inference.mock import MockGateway
from app.core.monitor.sampler import ResourceSampler
from app.core.monitor.simulator import ScenarioTrace, Simulator, resolve_scenario

SCENARIOS = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "scenarios"
LIVE = {"ram_available_mb": 6000.0, "cpu_load_pct": 10.0, "bandwidth_kbps": 1000.0, "api_quota_remaining": 500.0}


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _trace(tmp_path: Path, rows: list[tuple]) -> ScenarioTrace:
    lines = ["t_sec,bandwidth_kbps,ram_available_mb,cpu_load_pct,api_quota_remaining"]
    lines += [",".join(str(v) for v in r) for r in rows]
    path = tmp_path / "trace.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    return ScenarioTrace.from_csv(path)


@pytest.fixture()
def trace(tmp_path):
    return _trace(tmp_path, [(0, 900, 3000, 20, 480), (5, 48, 2000, 50, 479), (10, 900, 1000, 95, 0)])


# ------------------------------------------------------------------ trace

@pytest.mark.parametrize("t, bw", [(0, 900), (4.9, 900), (5, 48), (9.99, 48), (10, 900), (-1, 900)])
def test_trace_is_a_step_function(trace, t, bw):
    assert trace.at(t)["bandwidth_kbps"] == bw


def test_trace_period_holds_last_row_one_step(trace):
    assert trace.period == 15


def test_trace_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("t_sec,bandwidth_kbps\n0,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        ScenarioTrace.from_csv(path)


def test_real_ram_squeeze_trace_matches_eval_row():
    trace = ScenarioTrace.from_csv(SCENARIOS / "ram_squeeze.csv")
    assert trace.at(150)["ram_available_mb"] == 917


@pytest.mark.parametrize("name", ["ram_squeeze", "ram_squeeze.csv", "data/synthetic/scenarios/ram_squeeze.csv"])
def test_resolve_scenario_accepts_name_or_path(name):
    assert resolve_scenario(name, SCENARIOS) == (SCENARIOS / "ram_squeeze.csv").resolve()


@pytest.mark.parametrize("name", ["../pricing.yaml", "../../../config.yaml", "nope", "/etc/passwd"])
def test_resolve_scenario_rejects_unknown_or_outside(name):
    with pytest.raises(ValueError, match="unknown scenario"):
        resolve_scenario(name, SCENARIOS)


# ------------------------------------------------------------------ simulator layers

def test_live_mode_passes_live_values_through():
    values, source = Simulator().apply(LIVE)
    assert values == LIVE and source == "live"


def test_scenario_replays_on_clock_and_loops(trace):
    clock = FakeClock()
    sim = Simulator(clock=clock)
    sim.set_scenario(trace)
    assert sim.apply(LIVE)[0]["bandwidth_kbps"] == 900
    clock.now += 6
    values, source = sim.apply(LIVE)
    assert (values["bandwidth_kbps"], values["ram_available_mb"], source) == (48, 2000, "scenario")
    clock.now += 15  # one full period later: same point in the trace
    assert sim.t_sec() == pytest.approx(6)


def test_scenario_without_loop_holds_last_row(trace):
    clock = FakeClock()
    sim = Simulator(loop=False, clock=clock)
    sim.set_scenario(trace)
    clock.now += 1000
    assert sim.apply(LIVE)[0]["api_quota_remaining"] == 0


def test_pinned_t_sec_ignores_clock(trace):
    clock = FakeClock()
    sim = Simulator(clock=clock)
    sim.set_scenario(trace, t_sec=10)
    clock.now += 7
    assert sim.apply(LIVE)[0]["cpu_load_pct"] == 95


def test_manual_overrides_one_field_over_running_scenario(trace):
    sim = Simulator(clock=FakeClock())
    sim.set_scenario(trace, t_sec=5)
    sim.set_manual(bandwidth_kbps=32, ram_available_mb=None)
    values, source = sim.apply(LIVE)
    assert values["bandwidth_kbps"] == 32
    assert values["ram_available_mb"] == 2000  # still from the scenario
    assert source == "manual"


def test_switching_modes_clears_the_right_layers(trace):
    sim = Simulator(clock=FakeClock())
    sim.set_manual(cpu_load_pct=99)
    sim.set_scenario(trace)
    assert sim.mode == "scenario" and sim.apply(LIVE)[0]["cpu_load_pct"] == 20
    sim.set_manual(cpu_load_pct=99)
    sim.set_live()
    assert sim.mode == "live" and sim.apply(LIVE)[0] == LIVE and sim.t_sec() is None


def test_manual_rejects_unknown_field():
    with pytest.raises(ValueError):
        Simulator().set_manual(gpu_pct=1)


# ------------------------------------------------------------------ sampler

def test_sampler_combines_simulator_and_gateway(trace):
    sim = Simulator(clock=FakeClock())
    sim.set_scenario(trace, t_sec=5)
    gw = MockGateway(tokens_per_second={"local": 30.0, "remote": 15.0}, queue_depths={"local": 2})
    sampler = ResourceSampler(sim, gw, live_bandwidth_kbps=1000, live_quota_remaining=500)
    snap = asyncio.run(sampler.sample())
    assert (snap.bandwidth_kbps, snap.ram_available_mb, snap.api_quota_remaining) == (48, 2000, 479)
    assert (snap.local_queue, snap.remote_queue, snap.local_tps, snap.remote_tps) == (2, 0, 30.0, 15.0)
    assert (snap.source, snap.scenario, snap.t_sec) == ("scenario", "trace", 5)
    assert set(snap.contract_dict()) == {
        "ram_available_mb", "cpu_load_pct", "bandwidth_kbps", "api_quota_remaining", "source", "sampled_at"}


def test_sampler_live_uses_psutil_and_configured_defaults():
    sampler = ResourceSampler(Simulator(), MockGateway(), live_bandwidth_kbps=777, live_quota_remaining=500)
    snap = asyncio.run(sampler.sample())
    assert snap.source == "live" and snap.bandwidth_kbps == 777 and snap.api_quota_remaining == 500
    assert snap.ram_available_mb > 0 and 0 <= snap.cpu_load_pct <= 100


def test_sampler_background_loop_refreshes():
    async def run():
        sampler = ResourceSampler(Simulator(), MockGateway(), 1000, 500, interval_s=0.01)
        await sampler.start()
        first = sampler.latest.sampled_at
        await asyncio.sleep(0.05)
        second = sampler.latest.sampled_at
        await sampler.stop()
        return first, second

    first, second = asyncio.run(run())
    assert second > first


def test_latest_before_any_sample_raises():
    with pytest.raises(RuntimeError):
        _ = ResourceSampler(Simulator(), MockGateway(), 1000, 500).latest
