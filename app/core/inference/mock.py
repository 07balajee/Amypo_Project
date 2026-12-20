"""MockGateway: deterministic, no-weights stand-in for GatewayClient used by all tests and by
services when gateway.use_mock=true (e.g. CI, offline dev without the llama.cpp containers running).
"""
from __future__ import annotations

import asyncio
import hashlib

from app.core.inference.client import GatewayError, GenerateResult, Tier

# Measured generation speeds (docs/footprint.md): the 3B remote tier is about half as fast as local.
_TOKENS_PER_SECOND = {"local": 30.0, "remote": 15.0}
_BASE_LATENCY_MS = {"local": 120, "remote": 60}


class MockGateway:
    def __init__(
        self,
        latency_s: float = 0.0,
        fail_tiers: set[Tier] | None = None,
        tokens_per_second: dict[str, float] | None = None,
        queue_depths: dict[str, int] | None = None,
    ) -> None:
        """
        latency_s: extra artificial sleep before returning (for timeout/breaker tests); a call whose
            timeout_s is below it raises GatewayError(kind="timeout") like a real slow tier.
        fail_tiers: tiers that raise GatewayError(kind="unavailable") (simulates an unreachable tier).
        tokens_per_second: throughput reported by tokens_per_second() and used to size latency_ms.
        queue_depths: value returned by queue_depth() per tier (default 0).
        """
        self._latency_s = latency_s
        self._fail_tiers = fail_tiers or set()
        self._tps = tokens_per_second or _TOKENS_PER_SECOND
        self._queue = queue_depths or {}

    async def generate(
        self, tier: Tier, messages: list[dict[str, str]], max_tokens: int,
        timeout_s: float | None = None,
    ) -> GenerateResult:
        if tier in self._fail_tiers:
            raise GatewayError(tier, "unavailable", "MockGateway: tier configured to fail")
        if self._latency_s:
            if timeout_s is not None and self._latency_s > timeout_s:
                await asyncio.sleep(timeout_s)
                raise GatewayError(tier, "timeout", f"MockGateway: {self._latency_s}s > {timeout_s}s")
            await asyncio.sleep(self._latency_s)

        prompt = " ".join(m.get("content", "") for m in messages)
        tokens_in = max(1, len(prompt.split()))
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        tokens_out = min(max_tokens, max(8, tokens_in // 2))
        text = f"[mock:{tier}:{digest}] deterministic response to: {prompt[:120]}"
        latency_ms = _BASE_LATENCY_MS[tier] + int(1000 * tokens_out / self._tps[tier])
        return GenerateResult(
            text=text, tokens_in=tokens_in, tokens_out=tokens_out, latency_ms=latency_ms,
            truncated=tokens_out >= max_tokens,
        )

    async def generate_stream(
        self, tier: Tier, messages: list[dict[str, str]], max_tokens: int,
        timeout_s: float | None = None,
    ):
        result = await self.generate(tier, messages, max_tokens, timeout_s=timeout_s)
        words = result.text.split(" ")
        for idx, w in enumerate(words):
            yield {"delta": w if idx == len(words) - 1 else w + " "}
        yield {"done": True, "result": result}

    def tokens_per_second(self, tier: Tier) -> float:
        return self._tps[tier]

    async def queue_depth(self, tier: Tier) -> int:
        return self._queue.get(tier, 0)

    async def health(self, tier: Tier) -> bool:
        return tier not in self._fail_tiers

    async def aclose(self) -> None:
        return None
