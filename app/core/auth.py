"""Offline RBAC authentication & signed session tokens for students and staff.

Tokens are HMAC-SHA256 signed JSON payloads shared between router, qa, and dashboard via
`AUTH__SECRET` (zero external auth dependencies; works 100% offline).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Literal

from fastapi import HTTPException

from app.core.config import AuthConfig
from app.core.db.conn import DBConn

Role = Literal["student", "staff"]


class AuthError(Exception):
    pass


@dataclass(frozen=True)
class AuthUser:
    user_id: str
    role: Role
    student_id: str | None = None


def _b64enc(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64dec(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def create_token(user: AuthUser, secret: str, ttl_s: int = 43200, now: float | None = None) -> str:
    ts = int(now if now is not None else time.time())
    payload = {
        "sub": user.user_id,
        "role": user.role,
        "sid": user.student_id,
        "exp": ts + max(60, int(ttl_s)),
    }
    body = _b64enc(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = _b64enc(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_token(token: str, secret: str, now: float | None = None) -> AuthUser:
    try:
        body, sig = token.split(".", 1)
    except ValueError as exc:
        raise AuthError("malformed token") from exc
    expected_sig = _b64enc(
        hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig, expected_sig):
        raise AuthError("invalid token signature")
    try:
        data = json.loads(_b64dec(body).decode("utf-8"))
    except Exception as exc:
        raise AuthError("invalid token payload") from exc

    ts = int(now if now is not None else time.time())
    if int(data.get("exp", 0)) < ts:
        raise AuthError("token expired")
    role = data.get("role")
    sub = data.get("sub")
    if role not in ("student", "staff") or not isinstance(sub, str) or not sub:
        raise AuthError("invalid token claims")
    sid = data.get("sid")
    return AuthUser(user_id=sub, role=role, student_id=sid if isinstance(sid, str) and sid else None)


def extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=401, detail="expected Bearer token")
    return parts[1].strip()


def require_user_from_header(authorization: str | None, auth_cfg: AuthConfig) -> AuthUser:
    token = extract_bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="authentication required")
    try:
        return verify_token(token, auth_cfg.secret)
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def optional_user_from_header(authorization: str | None, auth_cfg: AuthConfig) -> AuthUser | None:
    token = extract_bearer_token(authorization)
    if not token:
        return None
    try:
        return verify_token(token, auth_cfg.secret)
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def require_staff_from_header(authorization: str | None, auth_cfg: AuthConfig) -> AuthUser | None:
    """Enforce staff RBAC when a Bearer token is supplied or `auth.enforce_admin_rbac` is enabled."""
    user = optional_user_from_header(authorization, auth_cfg)
    if user is None:
        if auth_cfg.enforce_admin_rbac:
            raise HTTPException(status_code=401, detail="staff authentication required")
        return None
    if user.role != "staff":
        raise HTTPException(status_code=403, detail="staff role required")
    return user


def authenticate_user(conn: DBConn, user_id: str, passcode: str, auth_cfg: AuthConfig) -> AuthUser | None:
    uid = user_id.strip()
    if not uid or not passcode:
        return None
    row = conn.execute(
        "SELECT user_id, role, student_id FROM users WHERE LOWER(user_id) = LOWER(?)", (uid,)
    ).fetchone()
    if row is not None:
        role: Role = row["role"]
        canonical_id: str = row["user_id"]
        student_id: str | None = row["student_id"]
    else:
        stu = conn.execute("SELECT id FROM students WHERE LOWER(id) = LOWER(?)", (uid,)).fetchone()
        if stu is None:
            return None
        role = "student"
        canonical_id = stu["id"]
        student_id = stu["id"]

    expected = auth_cfg.staff_passcode if role == "staff" else auth_cfg.student_passcode
    if not hmac.compare_digest(passcode, expected):
        return None
    return AuthUser(user_id=canonical_id, role=role, student_id=student_id)
