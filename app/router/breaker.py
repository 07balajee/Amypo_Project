"""Circuit breaker for the remote tier (CLAUDE.md §7).

closed     normal. `failures` failures within `window_s` -> open.
open       remote is infeasible. After `cooldown_s` -> half_open.
half_open  one trial request is let through: success -> closed, failure -> open again.

Only failures that say something about the remote endpoint count (timeout / unavailable);
a malformed response does not. The clock is injectable for tests.
"""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

from app.core.config import BreakerConfig


class CircuitBreaker:
    def __init__(self, cfg: BreakerConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self._cfg = cfg
        self._clock = clock
        self._failures: deque[float] = deque()
        self._opened_at: float | None = None
        self._trial_in_flight = False

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self._cfg.cooldown_s:
            return "half_open"
        return "open"

    def describe(self) -> str:
        """For the decision's reasoning, e.g. 'open (3 failures in 30 s; retry in 12 s)'."""
        state = self.state
        if state == "open":
            assert self._opened_at is not None
            wait = self._cfg.cooldown_s - (self._clock() - self._opened_at)
            return (f"open ({self._cfg.failures} failures in {self._cfg.window_s:.0f} s; "
                    f"retry in {wait:.0f} s)")
        return state

    def allow(self) -> bool:
        """May a request go to the remote tier now? In half_open, only one trial at a time."""
        state = self.state
        if state == "closed":
            return True
        if state == "half_open" and not self._trial_in_flight:
            self._trial_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._failures.clear()
        self._opened_at = None
        self._trial_in_flight = False

    def record_failure(self) -> None:
        now = self._clock()
        if self._opened_at is not None:  # the half-open trial failed: open for another cooldown
            self._opened_at = now
            self._trial_in_flight = False
            return
        self._failures.append(now)
        while self._failures and now - self._failures[0] > self._cfg.window_s:
            self._failures.popleft()
        if len(self._failures) >= self._cfg.failures:
            self._opened_at = now
            self._failures.clear()

    def release_trial(self) -> None:
        """A half-open trial ended without a verdict on the endpoint (e.g. a bad response)."""
        self._trial_in_flight = False
