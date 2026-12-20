"""RBAC-scoped read-only DB context builder for questions lacking a hardcoded SQL template.

The LLM never writes SQL: pre-defined parameterized queries collect relevant public rows (and,
only when authorized, the caller's own records or staff aggregates) as `[S#]`-citable `Passage`
objects so the grounded generator + verifier can synthesize a cited answer.
"""
from __future__ import annotations

import json
import re

from app.core.db.conn import DBConn
from app.qa.classify import ExtractedEntities
from app.qa.retrieval.retriever import Passage
from app.qa.structured.access import UserContext

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


def _score_text(query_tokens: set[str], text: str) -> int:
    if not query_tokens:
        return 1
    doc_tokens = set(_TOKEN_RE.findall(text.lower()))
    return len(query_tokens & doc_tokens)


def _passage(record_id: str, doc_id: str, text: str) -> Passage:
    return Passage(
        chunk_id=record_id,
        doc_id=doc_id,
        title=doc_id,
        text=text,
        token_count=max(1, len(text.split())),
        rrf=1.0,
        bm25_rank=None,
        vec_rank=None,
        cosine=None,
    )


def gather_db_passages(
    conn: DBConn,
    question: str,
    user: UserContext,
    ent: ExtractedEntities,
    target_student_id: str | None = None,
    max_passages: int = 10,
) -> list[Passage]:
    """Collect safe, RBAC-scoped DB passages with real `record_id` keys for model synthesis."""
    q_low = question.lower()
    q_tokens = set(_TOKEN_RE.findall(q_low))
    passages: list[Passage] = []

    # 1. Public course catalog & matching schedules (resolve course names like "Java Programming").
    courses = conn.execute("SELECT code, title, dept, credits FROM courses ORDER BY code").fetchall()
    course_titles = {c["code"]: c["title"] for c in courses}
    matched_codes = set(ent.course_codes)
    for c in courses:
        passages.append(_passage(
            f"courses:{c['code']}",
            "courses",
            f"Course {c['code']}: {c['title']}, department {c['dept']}, {c['credits']} credits.",
        ))
        title_words = [w for w in _TOKEN_RE.findall(c["title"].lower()) if len(w) > 2]
        if any(w in q_low for w in title_words) or c["code"].lower() in q_low:
            matched_codes.add(c["code"])

    sched_codes = sorted(matched_codes) if matched_codes else [c["code"] for c in courses[:4]]
    if sched_codes:
        placeholders = ",".join("?" for _ in sched_codes)
        scheds = conn.execute(
            f"""SELECT course_code, session_type, day_or_date, start_time, end_time, room
                FROM schedules WHERE course_code IN ({placeholders})
                ORDER BY course_code, session_type, day_or_date""",
            tuple(sched_codes),
        ).fetchall()
        for s in scheds:
            ctitle = course_titles.get(s["course_code"], "")
            passages.append(_passage(
                f"schedules:{s['course_code']}:{s['session_type']}:{s['day_or_date']}",
                "schedules",
                f"Schedule for {s['course_code']} {ctitle} {s['session_type']}: {s['day_or_date']} "
                f"{s['start_time']} to {s['end_time']} in {s['room']}.",
            ))

    # 2. Public placement company criteria & skill->module map.
    skill_names = {
        r["id"]: r["name"]
        for r in conn.execute("SELECT id, name FROM skills").fetchall()
    }
    comp_rows = conn.execute(
        """SELECT c.id, c.name, c.role, c.ctc_lpa, cc.min_cgpa, cc.max_backlogs,
                  cc.min_attendance, cc.required_skills_json, cc.eligible_depts_json
           FROM companies c
           LEFT JOIN company_criteria cc ON cc.company_id = c.id
           ORDER BY c.ctc_lpa DESC, c.name"""
    ).fetchall()
    for r in comp_rows:
        if ent.company_id and r["id"] != ent.company_id:
            continue
        req_skills = json.loads(r["required_skills_json"] or "[]")
        skills_txt = ", ".join(
            f"{skill_names.get(s['skill_id'], s['skill_id'])} (level {s['min_proficiency']})"
            for s in req_skills
        ) or "none listed"
        depts = json.loads(r["eligible_depts_json"]) if r["eligible_depts_json"] else None
        depts_txt = ", ".join(depts) if depts else "all departments"
        passages.append(_passage(
            f"company_criteria:{r['id']}",
            "company_criteria",
            f"Company {r['name']} ({r['role']}, CTC {r['ctc_lpa']:g} LPA): "
            f"min CGPA {r['min_cgpa']}, max backlogs {r['max_backlogs']}, "
            f"min attendance {r['min_attendance']}%, eligible {depts_txt}, "
            f"required skills: {skills_txt}.",
        ))

    mods = conn.execute(
        """SELECT m.skill_id, s.name AS skill_name, m.module, m.weight
           FROM module_skill_map m JOIN skills s ON s.id = m.skill_id
           ORDER BY m.weight DESC"""
    ).fetchall()
    for m in mods:
        if m["skill_name"].lower() in q_low or "module" in q_low or "learn" in q_low or "bootcamp" in q_low:
            passages.append(_passage(
                f"module_skill_map:{m['skill_id']}:{m['module']}",
                "module_skill_map",
                f"Training module for {m['skill_name']}: {m['module']} (weight {m['weight']}).",
            ))

    # 3. Student's OWN academic records (never another student's PII).
    own_sid = target_student_id or (user.student_id if user.role == "student" else None)
    if own_sid and (user.role == "staff" or (user.role == "student" and own_sid == user.student_id)):
        stu = conn.execute(
            "SELECT id, name, dept, year, cgpa, backlogs, coding_score, projects_count FROM students WHERE id = ?",
            (own_sid,),
        ).fetchone()
        if stu is not None:
            passages.append(_passage(
                f"students:{stu['id']}",
                "students",
                f"Student {stu['id']} ({stu['name']}, {stu['dept']}, Year {stu['year']}): "
                f"CGPA {stu['cgpa']}, backlogs {stu['backlogs']}, "
                f"coding score {stu['coding_score']}, projects {stu['projects_count']}.",
            ))
        for g in conn.execute(
            """SELECT g.course_code, c.title, g.internal, g.external, g.total, g.grade
               FROM grades g JOIN courses c ON c.code = g.course_code
               WHERE g.student_id = ? ORDER BY g.course_code""",
            (own_sid,),
        ).fetchall():
            passages.append(_passage(
                f"grades:{own_sid}:{g['course_code']}",
                "grades",
                f"Grade for {own_sid} in {g['course_code']} {g['title']}: "
                f"internal {g['internal']:g}, external {g['external']:g}, total {g['total']:g}, grade {g['grade']}.",
            ))
        for a in conn.execute(
            """SELECT a.course_code, c.title, a.attendance_pct
               FROM attendance a JOIN courses c ON c.code = a.course_code
               WHERE a.student_id = ? ORDER BY a.course_code""",
            (own_sid,),
        ).fetchall():
            passages.append(_passage(
                f"attendance:{own_sid}:{a['course_code']}",
                "attendance",
                f"Attendance for {own_sid} in {a['course_code']} {a['title']}: {a['attendance_pct']}%.",
            ))
        for sk in conn.execute(
            """SELECT ss.skill_id, s.name, ss.proficiency
               FROM student_skills ss JOIN skills s ON s.id = ss.skill_id
               WHERE ss.student_id = ? ORDER BY ss.proficiency DESC""",
            (own_sid,),
        ).fetchall():
            passages.append(_passage(
                f"student_skills:{own_sid}:{sk['skill_id']}",
                "student_skills",
                f"Skill of {own_sid}: {sk['name']} at proficiency {sk['proficiency']}/5.",
            ))

    # 4. Staff-only cohort statistics & top/bottom student summaries (with real record_ids).
    if user.role == "staff":
        top_cgpa = conn.execute(
            "SELECT id, name, dept, cgpa, backlogs, coding_score, projects_count "
            "FROM students ORDER BY cgpa DESC LIMIT 5"
        ).fetchall()
        for s in top_cgpa:
            passages.append(_passage(
                f"students:{s['id']}",
                "students",
                f"Top student {s['id']} ({s['name']}, {s['dept']}): CGPA {s['cgpa']}, "
                f"backlogs {s['backlogs']}, coding score {s['coding_score']}, projects {s['projects_count']}.",
            ))

    # Deduplicate by chunk_id and rank by lexical overlap with question, preserving high-signal personal rows.
    seen: dict[str, Passage] = {}
    for p in passages:
        seen.setdefault(p.chunk_id, p)
    ranked = sorted(
        seen.values(),
        key=lambda p: (
            1 if ent.company_id and ent.company_id in p.chunk_id else 0,
            1 if (ent.record_kind == "schedule" and p.doc_id == "schedules") else 0,
            _score_text(q_tokens, p.text),
            1 if (ent.session_type and f":{ent.session_type}:" in p.chunk_id) else 0,
            1 if own_sid and own_sid in p.chunk_id else 0,
            1 if any(c in p.chunk_id for c in matched_codes) else 0,
        ),
        reverse=True,
    )
    return ranked[:max_passages]
