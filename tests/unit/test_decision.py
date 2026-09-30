"""Decision engine: feasibility rules, quality gate, cache use, and reasoning that quotes the numbers."""
import pytest

from app.core.cache.exact import CacheEntry, CacheHit
from app.core.config import RouterConfig
from app.core.monitor.snapshot import Snapshot
from app.router.complexity import ComplexityResult
from app.router.decision import decide, local_feasibility, local_latency_s

CFG = RouterConfig()  # thresholds: RAM >= 1500 MB, CPU < 90 %, queue < 4


def snap(**kw) -> Snapshot:
    base = {"ram_available_mb": 3000, "cpu_load_pct": 30, "bandwidth_kbps": 900, "api_quota_remaining": 480,
            "source": "manual", "sampled_at": "t", "local_queue": 0, "local_tps": 30.0}
    return Snapshot(**{**base, **kw})


def comp(label: str) -> ComplexityResult:
    return ComplexityResult(label=label, prob=0.8)


def hit(quality: int, tier: str = "local") -> CacheHit:
    return CacheHit(CacheEntry("cached", quality, tier, 0, 1e12), "exact", "k")


@pytest.mark.parametrize("kw, feasible, fragment", [
    ({}, True, "RAM 3000 MB >= 1500 MB floor"),
    ({"ram_available_mb": 1500}, True, "RAM 1500 MB >= 1500"),         # exactly at the floor
    ({"ram_available_mb": 1499}, False, "RAM 1499 MB < 1500 MB floor"),
    ({"cpu_load_pct": 89.9}, True, "CPU 90% < 90% ceiling"),
    ({"cpu_load_pct": 90}, False, "CPU 90% >= 90% ceiling"),
    ({"local_queue": 3}, True, "queue 3 < 4 max"),
    ({"local_queue": 4}, False, "queue 4 >= 4 max"),
])
def test_local_feasibility_rules(kw, feasible, fragment):
    ok, why = local_feasibility(snap(**kw), CFG)
    assert ok is feasible
    assert fragment in why


def test_infeasible_reason_lists_every_failed_rule():
    ok, why = local_feasibility(snap(ram_available_mb=900, cpu_load_pct=95), CFG)
    assert not ok and "RAM 900 MB < 1500" in why and "CPU 95% >= 90%" in why


def test_latency_includes_queue_wait():
    assert local_latency_s(snap(), CFG, 300) == pytest.approx(10.0)
    # 2 requests ahead, 2 slots: one extra round of 10 s
    assert local_latency_s(snap(local_queue=2), CFG, 300) == pytest.approx(20.0)


@pytest.mark.parametrize("label", ["low", "medium", "high"])
def test_local_chosen_when_feasible(label):
    d = decide(comp(label), snap(), CFG, None, 256)
    assert d.path == "local_model"
    assert "cache: miss" in d.reasoning and "-> local_model" in d.reasoning


def test_high_complexity_takes_best_available_when_none_meets_quality():
    d = decide(comp("high"), snap(), CFG, None, 256)  # local quality 1 < required 3
    assert d.path == "local_model"
    assert "no candidate reaches quality 3" in d.reasoning


def test_ram_squeeze_goes_offline_with_numbers():
    d = decide(comp("low"), snap(ram_available_mb=917), CFG, None, 256)
    assert d.path == "offline_fallback"
    assert "local_model: infeasible (RAM 917 MB < 1500 MB floor)" in d.reasoning
    assert d.infeasible["local_model"].startswith("RAM 917 MB")


def test_cache_hit_used_when_quality_sufficient():
    d = decide(comp("low"), snap(), CFG, hit(quality=3), 256)
    assert d.path == "cache" and d.cache_hit is not None
    assert "quality 3 >= 1" in d.reasoning


def test_cache_hit_ignored_when_quality_too_low():
    d = decide(comp("medium"), snap(), CFG, hit(quality=1), 256)
    assert d.path == "local_model" and d.cache_hit is None
    assert "hit has quality 1 < 2, not used" in d.reasoning


def test_cache_beats_infeasible_local():
    assert decide(comp("low"), snap(ram_available_mb=500), CFG, hit(3), 256).path == "cache"


def test_exclude_forces_replan_away_from_local():
    d = decide(comp("low"), snap(), CFG, None, 256, exclude=frozenset({"local_model"}))
    assert d.path == "offline_fallback"
    assert d.infeasible["local_model"] == "excluded after failure"


def test_scores_follow_the_formula():
    d = decide(comp("medium"), snap(), CFG, None, 300)  # local: q2 >= 2, 10 s
    scores = {c.path: c.score for c in d.candidates}
    assert scores["local_model"] == pytest.approx(0.15 * 10.0, abs=1e-3)
    assert scores["offline_fallback"] == pytest.approx(0.15 * 0.05 + 5.0 * 2, abs=1e-3)
