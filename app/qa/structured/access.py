"""Access control for the Q&A service (CLAUDE.md §8).

Students see only their own rows; staff see everyone's. A student asking about another student,
an aggregate across students, or staff-only placement matching gets a polite refusal.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.core.db.conn import DBConn
from app.qa.classify import ExtractedEntities, Intent

REFUSAL_MESSAGE = "I can only share your own records."
LOGIN_REQUIRED_MESSAGE = "Please provide a valid user_id to access personal academic or placement records."


@dataclass(frozen=True)
class UserContext:
    user_id: str | None
    role: str              # "student" | "staff" | "anonymous" | "unknown"
    student_id: str | None


@dataclass(frozen=True)
class AccessCheck:
    allowed: bool
    target_student_id: str | None = None
    message: str = ""
    reason: str = ""


def resolve_user(conn: DBConn, user_id: str | None) -> UserContext:
    if not user_id:
        return UserContext(None, "anonymous", None)
    row = conn.execute(
        "SELECT user_id, role, student_id FROM users WHERE user_id = ?", (user_id,)
    ).fetchone()
    if row is not None:
        return UserContext(row["user_id"], row["role"], row["student_id"])
    # Fallback if `users` hasn't been populated but the ID matches a known student row.
    stu = conn.execute("SELECT id FROM students WHERE id = ?", (user_id,)).fetchone()
    if stu is not None:
        return UserContext(user_id, "student", stu["id"])
    return UserContext(user_id, "unknown", None)


def authorize(user: UserContext, intent: Intent, ent: ExtractedEntities) -> AccessCheck:
    if intent in ("knowledge", "out_of_scope"):
        return AccessCheck(True)

    if intent == "match_students":
        if user.role == "staff":
            return AccessCheck(True)
        return AccessCheck(False, message=REFUSAL_MESSAGE, reason="student/anon requested match_students")

    # Public course timetables, course catalogs, and company listings/criteria carry no student PII.
    if (
        intent == "record_lookup"
        and ent.record_kind in ("schedule", "courses", "companies", "company_criteria")
        and not ent.student_ids
        and not ent.all_students
    ):
        return AccessCheck(True, target_student_id=user.student_id)

    if ent.all_students:
        if user.role == "staff":
            return AccessCheck(True)
        return AccessCheck(False, message=REFUSAL_MESSAGE, reason="non-staff requested all-students data")

    if user.role in ("anonymous", "unknown"):
        return AccessCheck(False, message=LOGIN_REQUIRED_MESSAGE, reason=f"unauthenticated ({user.role})")

    if user.role == "student":
        if ent.student_ids:
            others = [s for s in ent.student_ids if s != user.student_id]
            if others:
                return AccessCheck(
                    False,
                    message=REFUSAL_MESSAGE,
                    reason=f"student {user.student_id} asked about {others}",
                )
            return AccessCheck(True, target_student_id=user.student_id)
        return AccessCheck(True, target_student_id=user.student_id)

    # Staff querying a single student (must identify which student).
    if ent.student_ids:
        return AccessCheck(True, target_student_id=ent.student_ids[0])
    return AccessCheck(
        False,
        message="Please specify a student ID (e.g. S2023CS041) — staff accounts do not have personal student records.",
        reason="staff query missing target student_id",
    )
