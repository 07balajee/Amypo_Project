"""GatewayClient: uniform interface to the local and remote (simulated cloud) llama.cpp tiers.

Both tiers speak the llama.cpp server's OpenAI-compatible /v1/chat/completions endpoint, so one
HTTP client handles both — the router only ever talks to this interface, never to a real cloud SDK,
so swapping in an actual provider later means adding a new implementation of GatewayClient, not
touching router code (see ADR-1 in CLAUDE.md).

Besides generating, the gateway is the router's source for two Snapshot fields (CLAUDE.md §7):
- tokens_per_second(tier): EWMA (alpha from config) of measured generation speed. It prefers the
  server's own `timings.predicted_per_second`, which excludes network and prompt processing, and
  falls back to tokens_out / wall-clock. Before the first request it returns the configured prior.
- queue_depth(tier): requests being processed + deferred, from llama.cpp's Prometheus /metrics.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx

Tier = Literal["local", "remote"]
ErrorKind = Literal["timeout", "unavailable", "bad_response"]


class GatewayError(Exception):
    """A tier failed. `kind` tells the executor whether to re-plan (all kinds) and whether the
    failure should count against the remote circuit breaker (timeout / unavailable)."""

    def __init__(self, tier: Tier, kind: ErrorKind, detail: str = "") -> None:
        super().__init__(f"{tier} tier {kind}" + (f": {detail}" if detail else ""))
        self.tier = tier
        self.kind = kind


@dataclass(frozen=True)
class GenerateResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    truncated: bool = False  # hit max_tokens (finish_reason == "length"); not cache-admissible


class GatewayClient(Protocol):
    async def generate(
        self, tier: Tier, messages: list[dict[str, str]], max_tokens: int,
        timeout_s: float | None = None,
    ) -> GenerateResult: ...

    def tokens_per_second(self, tier: Tier) -> float: ...

    async def queue_depth(self, tier: Tier) -> int: ...

    async def health(self, tier: Tier) -> bool: ...

    async def aclose(self) -> None: ...


class TpsTracker:
    """EWMA of tokens/s per tier, seeded with a prior until the first measurement."""

    def __init__(self, prior: dict[str, float], alpha: float) -> None:
        self._value = dict(prior)
        self._measured: set[str] = set()
        self._alpha = alpha

    def update(self, tier: Tier, tps: float) -> None:
        if tps <= 0:
            return
        if tier not in self._measured:
            self._value[tier] = tps  # first real sample replaces the prior outright
            self._measured.add(tier)
        else:
            self._value[tier] = self._alpha * tps + (1 - self._alpha) * self._value[tier]

    def get(self, tier: Tier) -> float:
        return self._value[tier]


def parse_queue_depth(metrics_text: str) -> int:
    """Sum llama.cpp's requests_processing + requests_deferred gauges from Prometheus text."""
    total = 0.0
    for line in metrics_text.splitlines():
        if line.startswith(("llamacpp:requests_processing", "llamacpp:requests_deferred")):
            total += float(line.split()[-1])
    return int(total)


class HttpGatewayClient:
    """Talks to real llama.cpp server containers over HTTP."""

    def __init__(
        self,
        local_url: str,
        remote_url: str,
        timeout_s: float = 25.0,
        tps_prior: dict[str, float] | None = None,
        tps_alpha: float = 0.2,
        temperature: float = 0.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._urls: dict[Tier, str] = {"local": local_url, "remote": remote_url}
        self._timeout_s = timeout_s
        self._temperature = temperature
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)
        self._tps = TpsTracker(tps_prior or {"local": 30.0, "remote": 15.0}, tps_alpha)

    async def generate(
        self, tier: Tier, messages: list[dict[str, str]], max_tokens: int,
        timeout_s: float | None = None,
    ) -> GenerateResult:
        start = time.perf_counter()
        try:
            resp = await self._client.post(
                f"{self._urls[tier]}/v1/chat/completions",
                json={"messages": messages, "max_tokens": max_tokens, "stream": False,
                      "temperature": self._temperature},
                timeout=timeout_s or self._timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
        except httpx.TimeoutException as exc:
            raise GatewayError(tier, "timeout", str(exc)) from exc
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            raise GatewayError(tier, "unavailable", str(exc)) from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise GatewayError(tier, "bad_response", repr(exc)) from exc

        latency_ms = int((time.perf_counter() - start) * 1000)
        usage = data.get("usage") or {}
        tokens_out = int(usage.get("completion_tokens", 0))
        server_tps = (data.get("timings") or {}).get("predicted_per_second")
        if server_tps:
            self._tps.update(tier, float(server_tps))
        elif tokens_out and latency_ms:
            self._tps.update(tier, tokens_out / (latency_ms / 1000))
        return GenerateResult(
            text=text,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            truncated=choice.get("finish_reason") == "length",
        )

    def tokens_per_second(self, tier: Tier) -> float:
        return self._tps.get(tier)

    async def queue_depth(self, tier: Tier) -> int:
        """0 if metrics are unreachable: an unreachable tier is caught by health(), not here."""
        try:
            resp = await self._client.get(f"{self._urls[tier]}/metrics", timeout=1.0)
            resp.raise_for_status()
        except httpx.HTTPError:
            return 0
        return parse_queue_depth(resp.text)

    async def health(self, tier: Tier) -> bool:
        try:
            resp = await self._client.get(f"{self._urls[tier]}/health", timeout=2.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


def build_gateway_client(
    use_mock: bool, local_url: str, remote_url: str, timeout_s: float = 25.0,
    tps_prior: dict[str, float] | None = None, tps_alpha: float = 0.2, temperature: float = 0.0,
) -> GatewayClient:
    if use_mock:
        from app.core.inference.mock import MockGateway

        return MockGateway()
    return HttpGatewayClient(
        local_url=local_url, remote_url=remote_url, timeout_s=timeout_s,
        tps_prior=tps_prior, tps_alpha=tps_alpha, temperature=temperature,
    )
