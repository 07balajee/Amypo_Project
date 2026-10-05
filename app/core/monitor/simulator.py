"""Resource simulator: the layers that sit on top of live readings in a Snapshot (CLAUDE.md §7).

Three layers, applied field by field, lowest first:
1. live      psutil RAM/CPU; bandwidth and quota have no live source (offline box, quota ledger
             lands in M5), so they come from config / pricing.yaml
2. scenario  a CSV trace (`t_sec, bandwidth_kbps, ram_available_mb, cpu_load_pct,
             api_quota_remaining`) replayed on a clock, or pinned at one `t_sec` for evaluation
3. manual    per-field overrides from POST /admin/simulate

`source` in the snapshot is the highest layer in effect: manual > scenario > live. Manual overrides
sit on top of a running scenario, so a dashboard slider changes one field and the rest keep playing;
switching to scenario mode clears them, live mode clears everything.
"""
from __future__ import annotations

import bisect
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Mode = Literal["live", "scenario", "manual"]
FIELDS = ("ram_available_mb", "cpu_load_pct", "bandwidth_kbps", "api_quota_remaining")


@dataclass(frozen=True)
class ScenarioTrace:
    name: str
    times: tuple[float, ...]
    rows: tuple[dict[str, float], ...]

    @classmethod
    def from_csv(cls, path: Path) -> ScenarioTrace:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = {"t_sec", *FIELDS} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
            parsed = sorted(
                (float(r["t_sec"]), {k: float(r[k]) for k in FIELDS}) for r in reader
            )
        if not parsed:
            raise ValueError(f"{path.name}: no rows")
        return cls(path.stem, tuple(t for t, _ in parsed), tuple(v for _, v in parsed))

    @property
    def period(self) -> float:
        """Loop length: the last row is held for one sampling step before wrapping to t=0."""
        if len(self.times) < 2:
            return float("inf")
        return self.times[-1] + (self.times[-1] - self.times[-2])

    def at(self, t_sec: float) -> dict[str, float]:
        """Values of the latest row with t <= t_sec (step function; before the first row, row 0)."""
        i = bisect.bisect_right(self.times, t_sec) - 1
        return dict(self.rows[max(i, 0)])


def resolve_scenario(name_or_path: str, scenarios_dir: Path) -> Path:
    """Map `ram_squeeze`, `ram_squeeze.csv` or `data/synthetic/scenarios/ram_squeeze.csv` to a file
    inside `scenarios_dir`. Anything resolving outside it is rejected: the admin endpoint must not
    become a way to read arbitrary files."""
    name = Path(name_or_path).name
    if not name.endswith(".csv"):
        name += ".csv"
    path = (scenarios_dir / name).resolve()
    if path.parent != scenarios_dir.resolve() or not path.is_file():
        available = sorted(p.stem for p in scenarios_dir.glob("*.csv"))
        raise ValueError(f"unknown scenario {name_or_path!r}; available: {available}")
    return path


class Simulator:
    def __init__(self, loop: bool = True, clock=time.monotonic) -> None:
        self._loop = loop
        self._clock = clock
        self._trace: ScenarioTrace | None = None
        self._started = 0.0
        self._pinned_t: float | None = None
        self._overrides: dict[str, float] = {}
        self.revision = 0  # bumped on every deliberate change (the sampler resets hysteresis)

    @property
    def mode(self) -> Mode:
        if self._overrides:
            return "manual"
        return "scenario" if self._trace else "live"

    @property
    def scenario(self) -> str | None:
        return self._trace.name if self._trace else None

    def set_live(self) -> None:
        self.revision += 1
        self._trace = None
        self._pinned_t = None
        self._overrides.clear()

    def set_scenario(self, trace: ScenarioTrace, t_sec: float | None = None) -> None:
        """Replay `trace` from t=0 on the clock, or hold it at `t_sec` (used by the evaluation)."""
        self.revision += 1
        self._trace = trace
        self._started = self._clock()
        self._pinned_t = t_sec
        self._overrides.clear()

    def set_manual(self, **fields: float | None) -> None:
        for key, value in fields.items():
            if key not in FIELDS:
                raise ValueError(f"unknown resource field {key!r}")
        self.revision += 1
        for key, value in fields.items():
            if value is not None:
                self._overrides[key] = float(value)

    def t_sec(self) -> float | None:
        if self._trace is None:
            return None
        if self._pinned_t is not None:
            return self._pinned_t
        t = self._clock() - self._started
        return t % self._trace.period if self._loop else t

    def apply(self, live: dict[str, float]) -> tuple[dict[str, float], Mode]:
        """Layer scenario and manual values over `live`; returns (values, source)."""
        values = dict(live)
        t = self.t_sec()
        if self._trace is not None and t is not None:
            values.update(self._trace.at(t))
        values.update(self._overrides)
        return values, self.mode
