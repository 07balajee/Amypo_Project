"""Client for the Router's POST /api/v1/route: every PS7 generation goes through PS1's router, so it
is cost-optimised and logged like any other request (CLAUDE.md intro)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass(frozen=True)
class RouteResult:
    request_id: str
    routed_to: str
    response: str
    reasoning: str


class RouterUnavailable(Exception):
    pass


class RouterClient(Protocol):
    async def route(self, request_id: str, query: str, messages: list[dict[str, str]],
                    max_tokens: int, user_scope: str, complexity_hint: str | None = None) -> RouteResult: ...

    async def health(self) -> bool: ...

    async def aclose(self) -> None: ...


class HttpRouterClient:
    def __init__(self, base_url: str, timeout_s: float = 40.0,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    async def route(self, request_id: str, query: str, messages: list[dict[str, str]],
                    max_tokens: int, user_scope: str, complexity_hint: str | None = None) -> RouteResult:
        body = {"request_id": request_id, "query": query, "messages": messages,
                "max_tokens": max_tokens, "user_scope": user_scope}
        if complexity_hint:
            body["complexity_hint"] = complexity_hint
        try:
            resp = await self._client.post(f"{self._url}/api/v1/route", json=body)
            resp.raise_for_status()
            data = resp.json()
            return RouteResult(data["request_id"], data["routed_to"], data.get("response") or "",
                               data["reasoning"])
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise RouterUnavailable(repr(exc)) from exc

    async def health(self) -> bool:
        try:
            return (await self._client.get(f"{self._url}/api/v1/health", timeout=2.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
