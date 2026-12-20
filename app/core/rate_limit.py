"""In-memory per-scope sliding-window rate limiter to protect local CPU inference slots."""
from __future__ import annotations

import math
import time
from collections import OrderedDict, deque


class SlidingWindowLimiter:
    """Thread-safe/async-safe (single-event-loop) bounded sliding-window limiter."""

    def __init__(self, max_requests: int = 120, window_s: int = 60, max_keys: int = 2048,
                 clock=time.monotonic) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_s = max(1, int(window_s))
        self._max_keys = max(64, int(max_keys))
        self._clock = clock
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, key: str) -> tuple[bool, int]:
        now = self._clock()
        cutoff = now - self.window_s
        q = self._buckets.get(key)
        if q is None:
            q = deque()
            self._buckets[key] = q
            if len(self._buckets) > self._max_keys:
                self._buckets.popitem(last=False)
        else:
            self._buckets.move_to_end(key)

        while q and q[0] <= cutoff:
            q.popleft()

        if len(q) >= self.max_requests:
            retry_after = max(1, math.ceil(q[0] + self.window_s - now))
            return False, retry_after

        q.append(now)
        return True, 0
