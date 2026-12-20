"""Bounded multi-turn conversation memory persisted in `amypo_ops.conversation_state`.

Keeps the most recent turns verbatim up to `max_recent_turns` and `max_history_tokens` so
multi-turn chats stay inside the 4,096-token llama.cpp context window and CPU latency budget.
Older turns that roll out of the window are compressed into a deterministic rolling summary
(preserving the opening topic anchor + recent distilled points) with zero extra LLM calls.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.core.db.conn import get_ops_conn
from app.core.inference.remote import estimate_tokens

log = logging.getLogger(__name__)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class ConversationRecord:
    conversation_id: str
    summary: str = ""
    turns: list[dict[str, str]] = field(default_factory=list)  # alternating user/assistant messages
    entities: dict[str, Any] = field(default_factory=dict)


def _compact_pair(user_text: str, assistant_text: str) -> str:
    q = " ".join(user_text.split())[:120]
    first_sent = _SENT_SPLIT.split(" ".join(assistant_text.split()), maxsplit=1)[0][:160]
    return f"- Q: {q} -> A: {first_sent}"


def _trim_summary(summary: str, max_chars: int) -> str:
    if len(summary) <= max_chars:
        return summary
    lines = [ln for ln in summary.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return summary[-max_chars:]
    # Preserve the initial topic anchor (line 0) and the newest lines that fit.
    anchor = lines[0]
    kept: list[str] = []
    budget = max_chars - len(anchor) - 8
    for ln in reversed(lines[1:]):
        if len(ln) + 1 > budget:
            break
        kept.append(ln)
        budget -= len(ln) + 1
    kept.reverse()
    return "\n".join([anchor, "...", *kept]) if len(kept) < len(lines) - 1 else "\n".join([anchor, *kept])


class ConversationStore:
    """Read/write bounded conversation history & rolling summaries in `amypo_ops`."""

    def __init__(
        self,
        max_recent_turns: int = 6,
        max_history_tokens: int = 1200,
        max_summary_chars: int = 600,
    ) -> None:
        self.max_recent_turns = max_recent_turns
        self.max_history_tokens = max_history_tokens
        self.max_summary_chars = max_summary_chars
        self._locks: OrderedDict[str, asyncio.Lock] = OrderedDict()

    def lock_for(self, conversation_id: str) -> asyncio.Lock:
        """Return a per-conversation lock so concurrent requests on one thread never race."""
        lock = self._locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[conversation_id] = lock
            if len(self._locks) > 4096:
                for k in list(self._locks.keys()):
                    if k != conversation_id and not self._locks[k].locked():
                        self._locks.pop(k, None)
                        if len(self._locks) <= 4096:
                            break
        else:
            self._locks.move_to_end(conversation_id)
        return lock

    def load(self, conversation_id: str) -> ConversationRecord:
        try:
            with get_ops_conn() as conn:
                row = conn.execute(
                    "SELECT summary, turns_json, entities_json FROM conversation_state "
                    "WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
            if row is None:
                return ConversationRecord(conversation_id=conversation_id)
            return ConversationRecord(
                conversation_id=conversation_id,
                summary=row["summary"] or "",
                turns=json.loads(row["turns_json"] or "[]"),
                entities=json.loads(row["entities_json"] or "{}"),
            )
        except Exception:
            log.exception("failed loading conversation_state for %s", conversation_id)
            return ConversationRecord(conversation_id=conversation_id)

    def save(self, rec: ConversationRecord) -> None:
        try:
            with get_ops_conn() as conn:
                conn.execute(
                    """REPLACE INTO conversation_state
                       (conversation_id, summary, turns_json, entities_json, updated_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        rec.conversation_id,
                        rec.summary,
                        json.dumps(rec.turns, ensure_ascii=False),
                        json.dumps(rec.entities, ensure_ascii=False),
                        datetime.now(UTC).isoformat(),
                    ),
                )
        except Exception:
            log.exception("failed saving conversation_state for %s", rec.conversation_id)

    def build_router_messages(
        self, conversation_id: str | None, current_query: str,
    ) -> list[dict[str, str]] | None:
        """Return bounded `messages` if prior history exists, else `None` (turn 1 stays cacheable)."""
        if not conversation_id:
            return None
        rec = self.load(conversation_id)
        if not rec.summary and not rec.turns:
            return None
        msgs: list[dict[str, str]] = []
        if rec.summary:
            msgs.append({
                "role": "system",
                "content": f"Summary of earlier conversation:\n{rec.summary}",
            })
        msgs.extend(rec.turns)
        msgs.append({"role": "user", "content": current_query})
        return msgs

    def append_turn(
        self,
        conversation_id: str | None,
        user_text: str,
        assistant_text: str,
        entities: dict[str, Any] | None = None,
    ) -> ConversationRecord | None:
        if not conversation_id:
            return None
        rec = self.load(conversation_id)
        rec.turns.append({"role": "user", "content": user_text})
        rec.turns.append({"role": "assistant", "content": assistant_text})
        if entities is not None:
            rec.entities = entities

        max_msgs = max(2, self.max_recent_turns * 2)
        summary_lines = [ln for ln in rec.summary.splitlines() if ln.strip()]

        def _total_tokens() -> int:
            txt = " ".join(summary_lines) + " " + " ".join(m["content"] for m in rec.turns)
            return estimate_tokens(txt)

        while len(rec.turns) > max_msgs or (len(rec.turns) > 2 and _total_tokens() > self.max_history_tokens):
            u_msg = rec.turns.pop(0)
            a_msg = rec.turns.pop(0) if rec.turns else {"content": ""}
            summary_lines.append(_compact_pair(u_msg["content"], a_msg["content"]))

        rec.summary = _trim_summary("\n".join(summary_lines), self.max_summary_chars)
        self.save(rec)
        return rec
