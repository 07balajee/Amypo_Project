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

import json
import time
from collections.abc import AsyncIterator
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

    async def generate_stream(
        self, tier: Tier, messages: list[dict[str, str]], max_tokens: int,
        timeout_s: float | None = None,
    ) -> AsyncIterator[dict]: ...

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


def _chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith(("/v1", "/openai")):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _models_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith(("/v1", "/openai")):
        return f"{base}/models"
    return f"{base}/v1/models"


class HttpGatewayClient:
    """Talks to local llama.cpp servers and OpenAI-compatible external cloud APIs."""

    def __init__(
        self,
        local_url: str,
        remote_url: str,
        timeout_s: float = 25.0,
        tps_prior: dict[str, float] | None = None,
        tps_alpha: float = 0.2,
        temperature: float = 0.0,
        transport: httpx.AsyncBaseTransport | None = None,
        local_model: str = "",
        remote_model: str = "",
        remote_api_key: str = "",
    ) -> None:
        self._urls: dict[Tier, str] = {"local": local_url.rstrip("/"), "remote": remote_url.rstrip("/")}
        self._models: dict[Tier, str] = {"local": local_model, "remote": remote_model}
        self._api_keys: dict[Tier, str] = {"local": "", "remote": remote_api_key.strip()}
        self._timeout_s = timeout_s
        self._temperature = temperature
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)
        self._tps = TpsTracker(tps_prior or {"local": 30.0, "remote": 15.0}, tps_alpha)

    @property
    def is_live_remote(self) -> bool:
        return bool(self._api_keys["remote"])

    @property
    def remote_ready(self) -> bool:
        """True when remote can serve traffic (mock/local sim, or HTTPS endpoint with an API key)."""
        return not self._remote_unconfigured("remote")

    def _remote_unconfigured(self, tier: Tier) -> bool:
        return tier == "remote" and self._urls["remote"].startswith("https://") and not self._api_keys["remote"]

    def _headers(self, tier: Tier) -> dict[str, str]:
        key = self._api_keys.get(tier)
        if not key:
            return {}
        return {
            "Authorization": f"Bearer {key}",
            "User-Agent": "amypo-router/1.0",
            "Accept": "application/json",
        }

    async def generate(
        self, tier: Tier, messages: list[dict[str, str]], max_tokens: int,
        timeout_s: float | None = None,
    ) -> GenerateResult:
        if self._remote_unconfigured(tier):
            raise GatewayError(tier, "unavailable", "remote API key not configured")
        start = time.perf_counter()
        payload: dict = {
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": False,
            "temperature": self._temperature,
        }
        if self._models.get(tier):
            payload["model"] = self._models[tier]
        if "groq.com" in self._urls[tier] and "gpt-oss" in self._models.get(tier, ""):
            payload["reasoning_effort"] = "low"
        try:
            resp = await self._client.post(
                _chat_completions_url(self._urls[tier]),
                json=payload,
                headers=self._headers(tier),
                timeout=timeout_s or self._timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except httpx.TimeoutException as exc:
            raise GatewayError(tier, "timeout", str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            raise GatewayError(tier, "unavailable", f"HTTP {exc.response.status_code}: {exc.response.text[:200]}") from exc
        except httpx.TransportError as exc:
            raise GatewayError(tier, "unavailable", str(exc)) from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise GatewayError(tier, "bad_response", repr(exc)) from exc

        latency_ms = int((time.perf_counter() - start) * 1000)
        usage = data.get("usage") or (data.get("x_groq") or {}).get("usage") or {}
        tokens_out = int(usage.get("completion_tokens", 0))
        server_tps = (data.get("timings") or {}).get("predicted_per_second")
        if not server_tps and usage.get("completion_time") and tokens_out:
            server_tps = tokens_out / float(usage["completion_time"])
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

    async def generate_stream(
        self, tier: Tier, messages: list[dict[str, str]], max_tokens: int,
        timeout_s: float | None = None,
    ) -> AsyncIterator[dict]:
        if self._remote_unconfigured(tier):
            raise GatewayError(tier, "unavailable", "remote API key not configured")
        start = time.perf_counter()
        chunks: list[str] = []
        finish_reason: str | None = None
        usage: dict = {}
        server_tps: float | None = None
        try:
            stream_payload: dict = {
                "messages": messages,
                "max_tokens": max_tokens,
                "stream": True,
                "temperature": self._temperature,
            }
            if self._models.get(tier):
                stream_payload["model"] = self._models[tier]
            if "groq.com" in self._urls[tier] and "gpt-oss" in self._models.get(tier, ""):
                stream_payload["reasoning_effort"] = "low"
            if not self._api_keys.get(tier) or "groq.com" in self._urls[tier]:
                stream_payload["stream_options"] = {"include_usage": True}
            async with self._client.stream(
                "POST",
                _chat_completions_url(self._urls[tier]),
                json=stream_payload,
                headers=self._headers(tier),
                timeout=timeout_s or self._timeout_s,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        evt = json.loads(raw)
                    except ValueError:
                        continue
                    chunk_usage = evt.get("usage") or (evt.get("x_groq") or {}).get("usage")
                    if chunk_usage:
                        usage = chunk_usage
                    if (evt.get("timings") or {}).get("predicted_per_second"):
                        server_tps = float(evt["timings"]["predicted_per_second"])
                    choices = evt.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = (c0.get("delta") or {}).get("content")
                    if delta:
                        chunks.append(delta)
                        yield {"delta": delta}
        except httpx.TimeoutException as exc:
            raise GatewayError(tier, "timeout", str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            raise GatewayError(tier, "unavailable", f"HTTP {exc.response.status_code}: {exc.response.text[:200]}") from exc
        except httpx.TransportError as exc:
            raise GatewayError(tier, "unavailable", str(exc)) from exc

        text = "".join(chunks)
        latency_ms = int((time.perf_counter() - start) * 1000)
        tokens_out = int(usage.get("completion_tokens") or max(1, len(text.split())))
        if not server_tps and usage.get("completion_time") and tokens_out:
            server_tps = tokens_out / float(usage["completion_time"])
        if server_tps:
            self._tps.update(tier, server_tps)
        elif tokens_out and latency_ms:
            self._tps.update(tier, tokens_out / (latency_ms / 1000))
        yield {
            "done": True,
            "result": GenerateResult(
                text=text,
                tokens_in=int(usage.get("prompt_tokens", 0)),
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                truncated=finish_reason == "length",
            ),
        }

    def tokens_per_second(self, tier: Tier) -> float:
        return self._tps.get(tier)

    async def queue_depth(self, tier: Tier) -> int:
        """0 for external APIs or unreachable metrics: an unreachable tier is caught by health()."""
        if self._api_keys.get(tier):
            return 0
        try:
            resp = await self._client.get(f"{self._urls[tier]}/metrics", timeout=1.0)
            resp.raise_for_status()
        except httpx.HTTPError:
            return 0
        return parse_queue_depth(resp.text)

    async def health(self, tier: Tier) -> bool:
        if self._remote_unconfigured(tier):
            return False
        try:
            if self._api_keys.get(tier):
                resp = await self._client.get(
                    _models_url(self._urls[tier]), headers=self._headers(tier), timeout=3.0
                )
                return resp.status_code == 200
            resp = await self._client.get(f"{self._urls[tier]}/health", timeout=2.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


def build_gateway_client(
    use_mock: bool, local_url: str, remote_url: str, timeout_s: float = 25.0,
    tps_prior: dict[str, float] | None = None, tps_alpha: float = 0.2, temperature: float = 0.0,
    local_model: str = "", remote_model: str = "", remote_api_key: str = "",
) -> GatewayClient:
    if use_mock:
        from app.core.inference.mock import MockGateway

        return MockGateway()
    return HttpGatewayClient(
        local_url=local_url, remote_url=remote_url, timeout_s=timeout_s,
        tps_prior=tps_prior, tps_alpha=tps_alpha, temperature=temperature,
        local_model=local_model, remote_model=remote_model, remote_api_key=remote_api_key,
    )
