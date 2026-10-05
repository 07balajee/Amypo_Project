"""Daily quota ledger for the remote tier, persisted in `amypo_ops.quota_ledger` (CLAUDE.md §2, §10).

Every completed cloud_api call appends one row (units consumed, quota remaining after it). On start
the ledger sums today's (UTC) rows, so a restart doesn't refill the quota. `router.quota_unit`
picks what a unit is: one request, or tokens in + out.

Feeding the snapshot: the ledger is the *live* source of `api_quota_remaining`. A scenario trace
or a manual override sits on top of it like every other simulated field (see monitor/simulator.py),
so the eval stays reproducible; the ledger is written either way.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from app.core.db.conn import get_ops_conn

log = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(UTC)


class QuotaLedger:
    def __init__(self, daily_limit: float, unit: str = "requests",
                 clock: Callable[[], datetime] = _now) -> None:
        if unit not in ("requests", "tokens"):
            raise ValueError(f"router.quota_unit must be 'requests' or 'tokens', not {unit!r}")
        self.daily_limit = daily_limit
        self.unit = unit
        self._clock = clock
        self._lock = threading.Lock()
        self._day = self._clock().date().isoformat()
        self._used = self._load_used(self._day)

    def _load_used(self, day: str) -> float:
        try:
            with get_ops_conn() as conn:
                row = conn.execute(
                    "SELECT COALESCE(SUM(units_consumed), 0) AS used FROM quota_ledger "
                    "WHERE tier = ? AND ts >= ?", ("remote", day)).fetchone()
            return float(row["used"] or 0)
        except Exception:  # an unreachable ops DB must not stop the router
            log.exception("could not read quota_ledger; starting today's count at 0")
            return 0.0

    def _roll_day(self) -> None:
        day = self._clock().date().isoformat()
        if day != self._day:
            self._day, self._used = day, 0.0

    def remaining(self) -> float:
        with self._lock:
            self._roll_day()
            return max(0.0, self.daily_limit - self._used)

    def units(self, tokens_in: int, tokens_out: int) -> float:
        return 1.0 if self.unit == "requests" else float(tokens_in + tokens_out)

    def consume(self, request_id: str, tokens_in: int, tokens_out: int) -> float:
        """Record one completed remote call; returns quota remaining after it."""
        units = self.units(tokens_in, tokens_out)
        with self._lock:
            self._roll_day()
            self._used += units
            remaining = max(0.0, self.daily_limit - self._used)
        try:
            with get_ops_conn() as conn:
                conn.execute(
                    "INSERT INTO quota_ledger (ts, request_id, tier, units_consumed, quota_remaining) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (self._clock().isoformat(), request_id, "remote", units, remaining))
        except Exception:  # the in-memory count still holds; log and carry on
            log.exception("could not write quota_ledger row for %s", request_id)
        return remaining
