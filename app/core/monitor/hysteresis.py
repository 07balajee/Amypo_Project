"""Hysteresis on the resource thresholds (CLAUDE.md §7).

A feasibility flag flips only after the reading has crossed its threshold by `margin_pct` for
`samples` consecutive samples. With the 64 kbps bandwidth floor and a 10% margin, a feasible link
turns infeasible only after 3 samples below 57.6 kbps, and comes back only after 3 samples at or
above 70.4 kbps; readings in between keep the current state. That stops the router from
flip-flopping when a reading hovers around a threshold (the `flapping` scenario).

Applied to the noisy, continuous readings only: free RAM, CPU load and bandwidth. Quota, queue depth
and the breaker are exact counts/states and are used as-is.

The sampler updates the flags once per sample and publishes them in the Snapshot; decide() stays
pure. A deliberate step change (switching scenario, a manual override) resets the flags to the raw
comparison, since there's nothing to smooth across a discontinuity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.core.config import Hysteresis as HysteresisConfig
from app.core.config import Thresholds

Kind = Literal["floor", "ceiling"]  # floor: ok iff value >= threshold; ceiling: ok iff value < threshold


@dataclass
class Flag:
    threshold: float
    kind: Kind
    margin: float   # fraction, e.g. 0.10
    samples: int
    state: bool | None = None
    streak: int = 0

    def raw(self, value: float) -> bool:
        return value >= self.threshold if self.kind == "floor" else value < self.threshold

    def update(self, value: float) -> bool:
        if self.state is None:
            self.state, self.streak = self.raw(value), 0
            return self.state
        # Rounded so 90 * 1.1 is 99, not 99.00000000000001.
        lo, hi = round(self.threshold * (1 - self.margin), 6), round(self.threshold * (1 + self.margin), 6)
        if self.kind == "floor":
            crossing = value < lo if self.state else value >= hi
        else:
            crossing = value >= hi if self.state else value < lo
        self.streak = self.streak + 1 if crossing else 0
        if self.streak >= self.samples:
            self.state, self.streak = not self.state, 0
        return self.state

    def reset(self) -> None:
        self.state, self.streak = None, 0


# Snapshot field -> (threshold attribute, kind)
WATCHED: dict[str, tuple[str, Kind]] = {
    "ram_available_mb": ("local_min_ram_mb", "floor"),
    "cpu_load_pct": ("local_max_cpu_pct", "ceiling"),
    "bandwidth_kbps": ("remote_min_bw_kbps", "floor"),
}


class Hysteresis:
    def __init__(self, thresholds: Thresholds, cfg: HysteresisConfig) -> None:
        self.flags = {
            name: Flag(float(getattr(thresholds, attr)), kind, cfg.margin_pct / 100, cfg.samples)
            for name, (attr, kind) in WATCHED.items()
        }

    def update(self, values: dict[str, float]) -> dict[str, bool]:
        """Feed one sample; returns the effective ok/not-ok flag per watched field."""
        return {name: flag.update(values[name]) for name, flag in self.flags.items()}

    def reset(self) -> None:
        for flag in self.flags.values():
            flag.reset()
