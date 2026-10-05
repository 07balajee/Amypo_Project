"""ResourceSampler: builds a Snapshot every `interval_s` in the background (CLAUDE.md §7).

Sources: RAM/CPU from psutil, queue depth + tokens/s from the gateway, and the simulator's
scenario/manual layers on top. Readers take `latest` (never blocks, at most one interval old);
the admin endpoint calls `sample()` after changing the simulator so the change shows at once.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from datetime import UTC, datetime

import psutil

from app.core.inference.client import GatewayClient
from app.core.monitor.hysteresis import Hysteresis
from app.core.monitor.simulator import Simulator
from app.core.monitor.snapshot import Snapshot

log = logging.getLogger(__name__)


class ResourceSampler:
    def __init__(
        self,
        simulator: Simulator,
        gateway: GatewayClient,
        live_bandwidth_kbps: float,
        live_quota_remaining: float | Callable[[], float],
        interval_s: float = 1.0,
        hysteresis: Hysteresis | None = None,
    ) -> None:
        self.simulator = simulator
        self._gateway = gateway
        self._live_bandwidth = live_bandwidth_kbps
        self._live_quota = live_quota_remaining
        self._interval = interval_s
        self._hysteresis = hysteresis
        self._sim_revision = simulator.revision
        self._latest: Snapshot | None = None
        self._task: asyncio.Task | None = None
        psutil.cpu_percent(interval=None)  # first call primes the counter and returns 0

    @property
    def latest(self) -> Snapshot:
        if self._latest is None:
            raise RuntimeError("no snapshot yet: call sample() or start() first")
        return self._latest

    async def sample(self) -> Snapshot:
        live = {
            "ram_available_mb": psutil.virtual_memory().available / 2**20,
            "cpu_load_pct": psutil.cpu_percent(interval=None),
            "bandwidth_kbps": self._live_bandwidth,
            "api_quota_remaining": self._live_quota() if callable(self._live_quota) else self._live_quota,
        }
        values, source = self.simulator.apply(live)
        feasible = None
        if self._hysteresis is not None:
            if self.simulator.revision != self._sim_revision:  # step change: nothing to smooth
                self._sim_revision = self.simulator.revision
                self._hysteresis.reset()
            feasible = self._hysteresis.update(values)
        local_q, remote_q = await asyncio.gather(
            self._gateway.queue_depth("local"), self._gateway.queue_depth("remote"))
        t = self.simulator.t_sec()
        self._latest = Snapshot(
            ram_available_mb=round(values["ram_available_mb"], 1),
            cpu_load_pct=round(values["cpu_load_pct"], 1),
            bandwidth_kbps=round(values["bandwidth_kbps"], 1),
            api_quota_remaining=values["api_quota_remaining"],
            source=source,
            sampled_at=datetime.now(UTC).isoformat(timespec="milliseconds"),
            local_queue=local_q,
            remote_queue=remote_q,
            local_tps=round(self._gateway.tokens_per_second("local"), 2),
            remote_tps=round(self._gateway.tokens_per_second("remote"), 2),
            scenario=self.simulator.scenario,
            t_sec=None if t is None else round(t, 2),
            feasible=feasible,
        )
        return self._latest

    async def start(self) -> None:
        await self.sample()
        self._task = asyncio.create_task(self._run(), name="resource-sampler")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            try:
                await self.sample()
            except Exception:  # a bad sample must not kill the loop; keep serving the last one
                log.exception("resource sample failed")
