"""Executor (CLAUDE.md §7): carry out a Decision, re-plan once on failure, admit to cache.

| Path             | Timeout                                            | On failure              |
|------------------|----------------------------------------------------|-------------------------|
| cache            | lookup already done by the decision                | -                       |
| local_model      | clamp(2 x max_tokens / local_tps, min_s, max_s)    | re-plan without local   |
| offline_fallback | -                                                  | cannot fail             |

The local timeout covers the wait for a local slot (semaphore = router.concurrency.local) as well
as generation, so a request never hangs behind a stuck one. The floor (`local_min_s`, ours) leaves
room for prompt processing and a cold start, which the 2 x max_tokens / tps rule doesn't count: an
idle model's weights get paged out, and the first request after that measured > 2x its warm time.
cloud_api (breaker, quota ledger) lands in M5.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from app.core.cache.exact import ExactCache
from app.core.config import RouterConfig
from app.core.inference.client import GatewayClient, GatewayError
from app.core.monitor.snapshot import Snapshot
from app.router.complexity import ComplexityResult
from app.router.decision import Decision, decide
from app.router.schemas import RouteRequest

OFFLINE_MESSAGE = "This request needs a model and none is available right now; please try again shortly."


@dataclass(frozen=True)
class Outcome:
    decision: Decision          # the final one (after a re-plan, the re-plan's)
    response: str
    reasoning: str
    tokens_in: int = 0
    tokens_out: int = 0
    replanned: bool = False
    cached_key: str | None = None  # set when the output was admitted to the cache


def local_timeout_s(max_tokens: int, local_tps: float, cfg: RouterConfig) -> float:
    t = cfg.timeouts
    return min(t.local_max_s, max(t.local_min_s, 2 * max_tokens / max(local_tps, 0.1)))


class Executor:
    def __init__(self, gateway: GatewayClient, cache: ExactCache, cfg: RouterConfig) -> None:
        self._gateway = gateway
        self._cache = cache
        self._cfg = cfg
        self._local_slots = asyncio.Semaphore(cfg.concurrency.local)

    async def run(self, req: RouteRequest, comp: ComplexityResult, snap: Snapshot, d: Decision) -> Outcome:
        try:
            return await self._attempt(req, comp, snap, d)
        except GatewayError as exc:
            # One re-plan, without the failed path. What's left in M3 is offline_fallback, which
            # cannot fail, so there is no second failure to handle.
            failed = d.path
            d2 = decide(comp, snap, self._cfg, None, req.max_tokens, exclude=frozenset({failed}))
            out = await self._attempt(req, comp, snap, d2)
            reasoning = f"{d.reasoning} | {failed} failed ({exc.kind}: {exc}); re-plan: {d2.reasoning}"
            return Outcome(d2, out.response, reasoning, out.tokens_in, out.tokens_out, True, out.cached_key)

    async def _attempt(self, req: RouteRequest, comp: ComplexityResult, snap: Snapshot, d: Decision) -> Outcome:
        if d.path == "cache":
            assert d.cache_hit is not None
            return Outcome(d, d.cache_hit.entry.response, d.reasoning)
        if d.path == "local_model":
            return await self._local(req, snap, d)
        return Outcome(d, OFFLINE_MESSAGE, d.reasoning)

    async def _local(self, req: RouteRequest, snap: Snapshot, d: Decision) -> Outcome:
        messages = req.messages or [{"role": "user", "content": req.query}]
        timeout = local_timeout_s(req.max_tokens, snap.local_tps, self._cfg)
        try:
            async with asyncio.timeout(timeout):
                async with self._local_slots:
                    result = await self._gateway.generate("local", messages, req.max_tokens, timeout_s=timeout)
        except TimeoutError as exc:
            raise GatewayError("local", "timeout", f"no result within {timeout:.1f} s") from exc
        key = None
        if not result.truncated:  # admission: only complete outputs (CLAUDE.md §7)
            quality = d.chosen.quality if d.chosen else 0
            key = self._cache.store(req.query, req.user_scope, "local", result.text, quality, req.messages)
        return Outcome(d, result.text, d.reasoning, result.tokens_in, result.tokens_out, cached_key=key)
