"""Executor (CLAUDE.md §7): carry out a Decision, re-plan once on failure, admit to cache.

| Path             | Timeout                                            | On failure              |
|------------------|----------------------------------------------------|-------------------------|
| cache            | lookup already done by the decision                | -                       |
| local_model      | clamp(2 x max_tokens / local_tps, min_s, max_s)    | re-plan without local   |
| cloud_api        | remote_s (15 s), including the simulated RTT       | breaker failure++,      |
|                  |                                                    | re-plan without remote  |
| offline_fallback | -                                                  | cannot fail             |

At most one re-plan: if the re-planned tier fails as well, the request ends at offline_fallback.

The local timeout covers the wait for a local slot (semaphore = router.concurrency.local) as well
as generation, so a request never hangs behind a stuck one. The floor (`local_min_s`, ours) leaves
room for prompt processing and a cold start, which the 2 x max_tokens / tps rule doesn't count: an
idle model's weights get paged out, and the first request after that measured > 2x its warm time.

cloud_api sleeps rtt(bandwidth) before calling the remote llama.cpp server, to simulate the network
(ADR-1). A completed call is charged its metered price (`Outcome.cost`, no scarcity factor) and one
quota-ledger entry. Timeouts and unreachable-tier errors count against the circuit breaker.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, replace

from app.core.cache.exact import ExactCache
from app.core.cache.semantic import ResponseCache
from app.core.config import RouterConfig
from app.core.inference.client import GatewayClient, GatewayError, GenerateResult
from app.core.inference.remote import RemotePricing, estimate_tokens
from app.core.monitor.snapshot import Snapshot
from app.router.breaker import CircuitBreaker
from app.router.complexity import ComplexityResult
from app.router.decision import OFFLINE_QUALITY, Decision, RemoteContext, decide
from app.router.fallback import OfflineFallback
from app.router.quota import QuotaLedger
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
    cost: float = 0.0              # INR actually charged (cloud_api only)


def local_timeout_s(max_tokens: int, local_tps: float, cfg: RouterConfig, prompt_tokens: int = 0) -> float:
    t = cfg.timeouts
    prefill_s = prompt_tokens / 40.0 if prompt_tokens > 0 else 0.0
    return min(t.local_max_s, max(t.local_min_s, prefill_s + 2 * max_tokens / max(local_tps, 0.1)))


def remote_timeout_s(max_tokens: int, remote_tps: float, cfg: RouterConfig, rtt_s: float = 0.0,
                     prompt_tokens: int = 0) -> float:
    t = cfg.timeouts
    prefill_s = prompt_tokens / 30.0 if prompt_tokens > 0 else 0.0
    return min(t.remote_s, max(t.remote_min_s, rtt_s + prefill_s + 2 * max_tokens / max(remote_tps, 0.1)))


def fit_messages_to_context(messages: list[dict[str, str]], max_tokens: int,
                            context_limit: int = 4096) -> list[dict[str, str]]:
    """Trim oldest non-system history pairs so messages + generation stay safely within context."""
    budget = max(512, context_limit - max(1, max_tokens) - 256)
    msgs = list(messages)
    while len(msgs) > 2:
        total = estimate_tokens(" ".join(m.get("content", "") for m in msgs))
        if total <= budget:
            break
        drop_idx = 1 if msgs[0].get("role") == "system" else 0
        if len(msgs) - drop_idx <= 1:
            break
        msgs.pop(drop_idx)
        if len(msgs) - drop_idx > 1 and msgs[drop_idx].get("role") == "assistant":
            msgs.pop(drop_idx)
    return msgs


class Executor:
    def __init__(self, gateway: GatewayClient, cache: ExactCache | ResponseCache, cfg: RouterConfig,
                 pricing: RemotePricing | None = None, breaker: CircuitBreaker | None = None,
                 quota: QuotaLedger | None = None,
                 fallback: OfflineFallback | None = None) -> None:
        self._gateway = gateway
        self._cache = cache
        self._cfg = cfg
        self._pricing = pricing
        self._breaker = breaker
        self._quota = quota
        self._fallback = fallback
        self._local_slots = asyncio.Semaphore(cfg.concurrency.local)
        self._remote_slots = asyncio.Semaphore(cfg.concurrency.remote)
        self._inflight_local = 0
        self._inflight_remote = 0

    @property
    def inflight_local(self) -> int:
        return self._inflight_local

    @property
    def inflight_remote(self) -> int:
        return self._inflight_remote

    def overlay_snapshot(self, snap: Snapshot) -> Snapshot:
        """Overlay real-time in-process inflight counts onto the 1s-sampled Snapshot."""
        return replace(
            snap,
            local_queue=max(snap.local_queue, self._inflight_local),
            remote_queue=max(snap.remote_queue, self._inflight_remote),
        )

    def fallback_quality(self, req: RouteRequest) -> int:
        if self._fallback is not None and not req.messages and self._fallback.lookup(req.query) is not None:
            return 1
        return OFFLINE_QUALITY

    async def _cache_store(self, query: str, scope: str, tier: str, response: str, quality: int,
                           messages: list[dict[str, str]] | None) -> str | None:
        res = self._cache.store(query, scope, tier, response, quality, messages)
        if inspect.isawaitable(res):
            return await res
        return res

    def remote_context(self, prompt_tokens: int) -> RemoteContext | None:
        """Current view of the remote tier for decide(); None when it isn't configured or keyed."""
        if self._pricing is None or self._breaker is None:
            return None
        if not getattr(self._gateway, "remote_ready", True):
            return None
        return RemoteContext(self._pricing, self._breaker.describe(), prompt_tokens)

    async def run(self, req: RouteRequest, comp: ComplexityResult, snap: Snapshot, d: Decision,
                  remote: RemoteContext | None = None) -> Outcome:
        try:
            return await self._attempt(req, comp, snap, d)
        except GatewayError as exc:
            # One re-plan, without the failed path, against the breaker's state as of now.
            failed = {d.path}
            snap_now = self.overlay_snapshot(snap)
            remote2 = self.remote_context(remote.prompt_tokens) if remote else None
            fb_q = self.fallback_quality(req)
            d2 = decide(comp, snap_now, self._cfg, None, req.max_tokens, frozenset(failed), remote2,
                        fallback_quality=fb_q)
            reasoning = f"{d.reasoning} | {d.path} failed ({exc.kind}: {exc}); re-plan: {d2.reasoning}"
            try:
                out = await self._attempt(req, comp, snap_now, d2)
            except GatewayError as exc2:  # no second re-plan: end at the fallback, which can't fail
                failed.add(d2.path)
                d3 = decide(comp, snap_now, self._cfg, None, req.max_tokens, frozenset(failed), remote2,
                            fallback_quality=fb_q)
                reasoning += f" | {d2.path} failed too ({exc2.kind}) -> {d3.path}."
                out3 = await self._attempt(req, comp, snap_now, d3)
                return Outcome(d3, out3.response, reasoning, replanned=True)
            return Outcome(d2, out.response, reasoning, out.tokens_in, out.tokens_out, True,
                           out.cached_key, out.cost)

    async def _attempt(self, req: RouteRequest, comp: ComplexityResult, snap: Snapshot, d: Decision) -> Outcome:
        if d.path == "cache":
            assert d.cache_hit is not None
            return Outcome(d, d.cache_hit.entry.response, d.reasoning)
        if d.path == "local_model":
            return await self._local(req, snap, d)
        if d.path == "cloud_api":
            return await self._remote(req, snap, d)
        if self._fallback is not None and not req.messages:
            hit = self._fallback.lookup(req.query)
            if hit is not None:
                return Outcome(d, hit.formatted(), d.reasoning)
        return Outcome(d, OFFLINE_MESSAGE, d.reasoning)

    async def _local(self, req: RouteRequest, snap: Snapshot, d: Decision) -> Outcome:
        messages = fit_messages_to_context(
            req.messages or [{"role": "user", "content": req.query}], req.max_tokens
        )
        prompt_tokens = sum(len(m.get("content", "").split()) for m in messages)
        timeout = local_timeout_s(req.max_tokens, snap.local_tps, self._cfg, prompt_tokens=prompt_tokens)
        self._inflight_local += 1
        try:
            async with asyncio.timeout(timeout):
                async with self._local_slots:
                    result = await self._gateway.generate("local", messages, req.max_tokens, timeout_s=timeout)
        except TimeoutError as exc:
            raise GatewayError("local", "timeout", f"no result within {timeout:.1f} s") from exc
        finally:
            self._inflight_local -= 1
        key = None
        if not result.truncated:  # admission: only complete outputs (CLAUDE.md §7)
            quality = d.chosen.quality if d.chosen else 0
            key = await self._cache_store(req.query, req.user_scope, "local", result.text, quality, req.messages)
        return Outcome(d, result.text, d.reasoning, result.tokens_in, result.tokens_out, cached_key=key)

    async def _remote(self, req: RouteRequest, snap: Snapshot, d: Decision) -> Outcome:
        if self._pricing is None or self._breaker is None:
            raise GatewayError("remote", "unavailable", "remote tier not configured")
        if not self._breaker.allow():  # opened since the decision, or a half-open trial is running
            raise GatewayError("remote", "unavailable", f"breaker {self._breaker.describe()}")
        messages = fit_messages_to_context(
            req.messages or [{"role": "user", "content": req.query}], req.max_tokens
        )
        prompt_tokens = estimate_tokens(" ".join(m.get("content", "") for m in messages))
        rtt = 0.0 if getattr(self._gateway, "is_live_remote", False) else self._pricing.rtt_s(snap.bandwidth_kbps)
        timeout = remote_timeout_s(
            req.max_tokens, snap.remote_tps, self._cfg, rtt_s=rtt, prompt_tokens=prompt_tokens
        )
        self._inflight_remote += 1
        try:
            async with asyncio.timeout(timeout):
                async with self._remote_slots:
                    if rtt > 0:
                        await asyncio.sleep(rtt)  # simulated network round trip (ADR-1)
                    result = await self._gateway.generate(
                        "remote", messages, req.max_tokens, timeout_s=max(timeout - rtt, 0.1))
        except TimeoutError as exc:
            self._breaker.record_failure()
            raise GatewayError("remote", "timeout", f"no result within {timeout:.1f} s") from exc
        except GatewayError as exc:
            if exc.kind in ("timeout", "unavailable"):
                self._breaker.record_failure()
            else:
                self._breaker.release_trial()
            raise
        finally:
            self._inflight_remote -= 1
        self._breaker.record_success()
        cost = self._pricing.price(result.tokens_in, result.tokens_out)
        if self._quota is not None:
            self._quota.consume(req.request_id, result.tokens_in, result.tokens_out)
        key = None
        if not result.truncated:
            quality = d.chosen.quality if d.chosen else 0
            key = await self._cache_store(req.query, req.user_scope, "remote", result.text, quality,
                                          req.messages)
        return Outcome(d, result.text, d.reasoning, result.tokens_in, result.tokens_out,
                       cached_key=key, cost=cost)

    async def stream(self, req: RouteRequest, comp: ComplexityResult, snap: Snapshot, d: Decision,
                     remote: RemoteContext | None = None):
        """Async generator yielding {'delta': str} chunks and a final {'outcome': Outcome}."""
        if d.path in ("cache", "offline_fallback") or not hasattr(self._gateway, "generate_stream"):
            out = await self.run(req, comp, snap, d, remote)
            if out.response:
                yield {"delta": out.response}
            yield {"outcome": out}
            return

        async def _stream_once(dec: Decision):
            if dec.path == "local_model":
                messages = fit_messages_to_context(
                    req.messages or [{"role": "user", "content": req.query}], req.max_tokens
                )
                prompt_tokens = sum(len(m.get("content", "").split()) for m in messages)
                timeout = local_timeout_s(req.max_tokens, snap.local_tps, self._cfg, prompt_tokens=prompt_tokens)
                self._inflight_local += 1
                result: GenerateResult | None = None
                try:
                    async with asyncio.timeout(timeout):
                        async with self._local_slots:
                            async for ev in self._gateway.generate_stream("local", messages, req.max_tokens, timeout_s=timeout):
                                if "delta" in ev:
                                    yield ev
                                elif ev.get("done"):
                                    result = ev["result"]
                except TimeoutError as exc:
                    raise GatewayError("local", "timeout", f"no result within {timeout:.1f} s") from exc
                finally:
                    self._inflight_local -= 1
                assert result is not None
                key = None
                if not result.truncated:
                    quality = dec.chosen.quality if dec.chosen else 0
                    key = await self._cache_store(req.query, req.user_scope, "local", result.text, quality, req.messages)
                yield {"outcome": Outcome(dec, result.text, dec.reasoning, result.tokens_in, result.tokens_out, cached_key=key)}
                return

            if dec.path == "cloud_api":
                if self._pricing is None or self._breaker is None:
                    raise GatewayError("remote", "unavailable", "remote tier not configured")
                if not self._breaker.allow():
                    raise GatewayError("remote", "unavailable", f"breaker {self._breaker.describe()}")
                messages = fit_messages_to_context(
                    req.messages or [{"role": "user", "content": req.query}], req.max_tokens
                )
                prompt_tokens = estimate_tokens(" ".join(m.get("content", "") for m in messages))
                rtt = 0.0 if getattr(self._gateway, "is_live_remote", False) else self._pricing.rtt_s(snap.bandwidth_kbps)
                timeout = remote_timeout_s(
                    req.max_tokens, snap.remote_tps, self._cfg, rtt_s=rtt, prompt_tokens=prompt_tokens
                )
                self._inflight_remote += 1
                result = None
                try:
                    async with asyncio.timeout(timeout):
                        async with self._remote_slots:
                            if rtt > 0:
                                await asyncio.sleep(rtt)
                            async for ev in self._gateway.generate_stream(
                                "remote", messages, req.max_tokens, timeout_s=max(timeout - rtt, 0.1)
                            ):
                                if "delta" in ev:
                                    yield ev
                                elif ev.get("done"):
                                    result = ev["result"]
                except TimeoutError as exc:
                    self._breaker.record_failure()
                    raise GatewayError("remote", "timeout", f"no result within {timeout:.1f} s") from exc
                except GatewayError as exc:
                    if exc.kind in ("timeout", "unavailable"):
                        self._breaker.record_failure()
                    else:
                        self._breaker.release_trial()
                    raise
                finally:
                    self._inflight_remote -= 1
                assert result is not None
                self._breaker.record_success()
                cost = self._pricing.price(result.tokens_in, result.tokens_out)
                if self._quota is not None:
                    self._quota.consume(req.request_id, result.tokens_in, result.tokens_out)
                key = None
                if not result.truncated:
                    quality = dec.chosen.quality if dec.chosen else 0
                    key = await self._cache_store(req.query, req.user_scope, "remote", result.text, quality, req.messages)
                yield {"outcome": Outcome(dec, result.text, dec.reasoning, result.tokens_in, result.tokens_out, cached_key=key, cost=cost)}
                return

            out = await self.run(req, comp, snap, dec, remote)
            if out.response:
                yield {"delta": out.response}
            yield {"outcome": out}

        emitted = False
        try:
            async for ev in _stream_once(d):
                if "delta" in ev:
                    emitted = True
                yield ev
        except GatewayError as exc:
            if emitted:
                # Tokens already streamed before failure: re-plan cleanly without duplicating output.
                raise
            failed = {d.path}
            snap_now = self.overlay_snapshot(snap)
            remote2 = self.remote_context(remote.prompt_tokens) if remote else None
            fb_q = self.fallback_quality(req)
            d2 = decide(comp, snap_now, self._cfg, None, req.max_tokens, frozenset(failed), remote2, fallback_quality=fb_q)
            reasoning = f"{d.reasoning} | {d.path} failed ({exc.kind}: {exc}); re-plan: {d2.reasoning}"
            try:
                async for ev in _stream_once(d2):
                    if "outcome" in ev:
                        o = ev["outcome"]
                        yield {"outcome": Outcome(d2, o.response, reasoning, o.tokens_in, o.tokens_out, True, o.cached_key, o.cost)}
                    else:
                        if "delta" in ev:
                            emitted = True
                        yield ev
            except GatewayError as exc2:
                if emitted:
                    raise
                failed.add(d2.path)
                d3 = decide(comp, snap_now, self._cfg, None, req.max_tokens, frozenset(failed), remote2, fallback_quality=fb_q)
                reasoning += f" | {d2.path} failed too ({exc2.kind}) -> {d3.path}."
                out3 = await self._attempt(req, comp, snap_now, d3)
                if out3.response:
                    yield {"delta": out3.response}
                yield {"outcome": Outcome(d3, out3.response, reasoning, replanned=True)}
