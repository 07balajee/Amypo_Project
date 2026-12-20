"""Pydantic models for the Q&A API. Field names/types here are the exact contract from
CLAUDE.md §6 — never rename a required field; new fields must be additive only."""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Path = Literal["sql", "rag", "abstain"]

ABSTAIN_MESSAGE = "I couldn't find this in AMYPO's records."
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class AskRequest(BaseModel):
    question: str
    user_id: str | None = None
    conversation_id: str | None = None

    @field_validator("question")
    @classmethod
    def _clean_question(cls, v: str) -> str:
        cleaned = _CTRL_RE.sub("", v).strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        if len(cleaned) > 4000:
            raise ValueError("question exceeds 4000 character limit")
        return cleaned

    @field_validator("user_id")
    @classmethod
    def _clean_user_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = _CTRL_RE.sub("", v).strip()
        return cleaned or None


class Source(BaseModel):
    record_id: str
    snippet: str


class AskMeta(BaseModel):
    path: Path
    intent: str
    routed_to: str | None = None
    abstained: bool
    route_request_id: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    confidence: float
    meta: AskMeta


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    components: dict[str, Any] = Field(default_factory=dict)
    version: str


class AddCompanyRequest(BaseModel):
    user_id: str
    jd_text: str = ""
    company_id: str | None = None
    name: str | None = None
    role: str | None = None
    confirm: bool = False
    draft: dict[str, Any] | None = None


def abstain_response(intent: str = "out_of_scope") -> AskResponse:
    return AskResponse(
        answer=ABSTAIN_MESSAGE,
        sources=[],
        confidence=0.0,
        meta=AskMeta(path="abstain", intent=intent, routed_to=None, abstained=True, route_request_id=None),
    )


class LoginRequest(BaseModel):
    user_id: str
    passcode: str

    @field_validator("user_id")
    @classmethod
    def _clean_uid(cls, v: str) -> str:
        cleaned = _CTRL_RE.sub("", v).strip()
        if not cleaned:
            raise ValueError("user_id must not be empty")
        return cleaned


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    role: Literal["student", "staff"]
    student_id: str | None = None
    expires_in: int


class ChatRequest(BaseModel):
    message: str
    mode: Literal["qa", "router"] = "qa"
    complexity_hint: Literal["low", "medium", "high"] | None = None
    conversation_id: str | None = None
    max_tokens: int = Field(default=256, ge=1, le=2048)

    @field_validator("message")
    @classmethod
    def _clean_msg(cls, v: str) -> str:
        cleaned = _CTRL_RE.sub("", v).strip()
        if not cleaned:
            raise ValueError("message must not be empty")
        if len(cleaned) > 12000:
            raise ValueError("message exceeds 12000 character limit")
        return cleaned


class ChatResponse(BaseModel):
    mode: Literal["qa", "router"]
    answer: str
    user_id: str
    role: Literal["student", "staff"]
    sources: list[Source] = Field(default_factory=list)
    confidence: float | None = None
    routed_to: str | None = None
    reasoning: str | None = None
    latency_ms: int = 0
    estimated_cost: float = 0.0
    meta: dict[str, Any] = Field(default_factory=dict)
