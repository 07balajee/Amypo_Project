"""Client for the Router's POST /api/v1/route: every PS7 generation goes through PS1's router, so it
is cost-optimised and logged like any other request (CLAUDE.md intro)."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass(frozen=True)
class RouteResult:
    request_id: str
    routed_to: str
    response: str
    reasoning: str
    estimated_cost: float = 0.0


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
            return RouteResult(
                data["request_id"],
                data["routed_to"],
                data.get("response") or "",
                data["reasoning"],
                float(data.get("estimated_cost", 0.0) or 0.0),
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise RouterUnavailable(repr(exc)) from exc

    async def route_chat(
        self,
        request_id: str,
        query: str,
        max_tokens: int,
        user_scope: str,
        complexity_hint: str | None = None,
        conversation_id: str | None = None,
        authorization: str | None = None,
    ) -> dict:
        body: dict = {
            "request_id": request_id,
            "query": query,
            "max_tokens": max_tokens,
            "user_scope": user_scope,
        }
        if complexity_hint:
            body["complexity_hint"] = complexity_hint
        if conversation_id:
            body["conversation_id"] = conversation_id
        headers = {"Authorization": authorization} if authorization else {}
        try:
            resp = await self._client.post(f"{self._url}/api/v1/route", json=body, headers=headers)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise RouterUnavailable(repr(exc)) from exc

    async def stream_chat(
        self,
        request_id: str,
        query: str,
        max_tokens: int,
        user_scope: str,
        complexity_hint: str | None = None,
        conversation_id: str | None = None,
        authorization: str | None = None,
    ) -> AsyncIterator[dict]:
        body: dict = {
            "request_id": request_id,
            "query": query,
            "max_tokens": max_tokens,
            "user_scope": user_scope,
        }
        if complexity_hint:
            body["complexity_hint"] = complexity_hint
        if conversation_id:
            body["conversation_id"] = conversation_id
        headers = {"Authorization": authorization} if authorization else {}
        try:
            async with self._client.stream(
                "POST", f"{self._url}/api/v1/route/stream", json=body, headers=headers
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    yield json.loads(raw)
        except (httpx.HTTPError, ValueError) as exc:
            raise RouterUnavailable(repr(exc)) from exc

    async def health(self) -> bool:
        try:
            return (await self._client.get(f"{self._url}/api/v1/health", timeout=2.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
