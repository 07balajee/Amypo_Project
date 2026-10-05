"""Snapshot: one immutable reading of everything the router decides on (CLAUDE.md §7).

The first six fields are the GET /api/v1/resource-status contract. The rest are what the decision
engine needs on top (queue depth and measured tokens/s per tier) plus where the numbers came from,
so a logged decision can be replayed. Built by app/core/monitor/sampler.py.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

CONTRACT_FIELDS = (
    "ram_available_mb", "cpu_load_pct", "bandwidth_kbps", "api_quota_remaining", "source", "sampled_at",
)


@dataclass(frozen=True)
class Snapshot:
    ram_available_mb: float
    cpu_load_pct: float
    bandwidth_kbps: float
    api_quota_remaining: float
    source: str  # "live" | "scenario" | "manual"
    sampled_at: str
    local_queue: int = 0
    remote_queue: int = 0
    local_tps: float = 0.0
    remote_tps: float = 0.0
    scenario: str | None = None
    t_sec: float | None = None
    # Hysteresis-smoothed ok flags for ram_available_mb / cpu_load_pct / bandwidth_kbps
    # (monitor/hysteresis.py). None = no smoothing: the decision compares raw readings.
    feasible: dict[str, bool] | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def contract_dict(self) -> dict:
        return {k: getattr(self, k) for k in CONTRACT_FIELDS}
