"""Parameterized SQL templates for academic record lookups (CLAUDE.md §1.7, §8).

The LLM never writes SQL. Every template returns exact `record_id` citations (`table:pk...`)
matching `app/ingest/loaders.py:RECORD_ID_KEYS`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from app.core.db.conn import DBConn
from app.qa.classify import ExtractedEntities
from app.qa.schemas import ABSTAIN_MESSAGE, AskMeta, AskResponse, Source, abstain_response

SQL_CONFIDENCE = 0.98


@dataclass(frozen=True)
class StructuredResult:
    response: AskResponse
    trace_note: str = ""


def sql_response(intent: str, answer: str, sources: list[Source], confidence: float = SQL_CONFIDENCE) -> AskResponse:
    return AskResponse(
        answer=answer,
        sources=sources,
        confidence=confidence,
        meta=AskMeta(path="sql", intent=intent, routed_to=None, abstained=False, route_request_id=None),
    )


def _abstain_sql(intent: str) -> AskResponse:
    r = abstain_response(intent=intent)
    r.meta.path = "sql"
    return r


def run_self_identity(
    conn: DBConn, user_id: str | None, role: str, student_id: str | None
) -> StructuredResult:
    """Answer self-identity queries ('what is my name?', 'who am I?') accurately per role."""
    if role == "staff" and user_id:
        ans = (
            f"You are signed in as staff account '{user_id}' (role: staff). "
            "Staff accounts do not have a personal student record—specify a student ID "
            "(e.g. S2023CS041) to look up a student."
        )
        src = Source(record_id=f"users:{user_id}", snippet=f"user_id={user_id}, role=staff")
        return StructuredResult(sql_response("record_lookup", ans, [src]))
    if role == "student" and student_id:
        row = conn.execute(
            "SELECT id, name, dept, year FROM students WHERE id = ?", (student_id,)
        ).fetchone()
        if row is not None:
            ans = (
                f"Your name is {row['name']} (student ID: {row['id']}, role: student, "
                f"{row['dept']}, Year {row['year']})."
            )
            src = Source(
                record_id=f"students:{row['id']}",
                snippet=f"{row['id']} {row['name']} ({row['dept']}, Year {row['year']})",
            )
            return StructuredResult(sql_response("record_lookup", ans, [src]))
    return StructuredResult(
        sql_response(
            "record_lookup",
            "Please provide a valid user_id to check your account identity.",
            [],
            confidence=1.0,
        ),
        "unauthenticated self-identity query",
    )


def run_record_lookup(conn: DBConn, ent: ExtractedEntities, target_student_id: str | None) -> StructuredResult:
    kind = ent.record_kind

    if kind == "schedule":
        return _schedule_lookup(conn, ent)
    if kind == "courses":
        return _courses_catalog(conn, target_student_id)
    if kind == "companies":
        return _companies_catalog(conn)
    if kind == "company_criteria":
        return _company_criteria_lookup(conn, ent.company_id)

    if ent.all_students:
        if kind == "attendance" and ent.course_codes:
            return _all_attendance_in_course(conn, ent.course_codes[0])
        if kind == "backlogs":
            return _all_students_with_backlogs(conn)
        return StructuredResult(_abstain_sql("record_lookup"), "unsupported all-students lookup")

    if not target_student_id:
        return StructuredResult(_abstain_sql("record_lookup"), "no target student_id")

    if kind == "attendance":
        return _student_attendance(conn, target_student_id, ent.course_codes[0] if ent.course_codes else None)
    if kind == "grade":
        return _student_grades(conn, target_student_id, ent.course_codes[0] if ent.course_codes else None)
    if kind == "skills":
        return _student_skills(conn, target_student_id)
    return _student_profile(conn, target_student_id, kind)


def _student_attendance(conn: DBConn, sid: str, course_code: str | None) -> StructuredResult:
    if course_code:
        row = conn.execute(
            """SELECT a.student_id, a.course_code, a.attendance_pct, c.title
               FROM attendance a JOIN courses c ON c.code = a.course_code
               WHERE a.student_id = ? AND a.course_code = ?""",
            (sid, course_code),
        ).fetchone()
        if row is None:
            return StructuredResult(_abstain_sql("record_lookup"), f"no attendance row for {sid} {course_code}")
        rid = f"attendance:{sid}:{course_code}"
        ans = f"{row['attendance_pct']}% in {course_code} {row['title']}."
        return StructuredResult(sql_response("record_lookup", ans, [Source(record_id=rid, snippet=ans)]))

    rows = conn.execute(
        """SELECT a.course_code, c.title, a.attendance_pct
           FROM attendance a JOIN courses c ON c.code = a.course_code
           WHERE a.student_id = ? ORDER BY a.course_code""",
        (sid,),
    ).fetchall()
    if not rows:
        return StructuredResult(_abstain_sql("record_lookup"), f"no attendance rows for {sid}")
    avg = round(sum(float(r["attendance_pct"]) for r in rows) / len(rows), 2)
    parts = [f"{r['course_code']}: {r['attendance_pct']}%" for r in rows]
    sources = [
        Source(record_id=f"attendance:{sid}:{r['course_code']}",
               snippet=f"{r['course_code']} {r['title']}: {r['attendance_pct']}%")
        for r in rows
    ]
    ans = f"Attendance for {sid} (average {avg}%): " + ", ".join(parts) + "."
    return StructuredResult(sql_response("record_lookup", ans, sources))


def _all_attendance_in_course(conn: DBConn, course_code: str) -> StructuredResult:
    rows = conn.execute(
        """SELECT a.student_id, s.name, a.attendance_pct
           FROM attendance a JOIN students s ON s.id = a.student_id
           WHERE a.course_code = ? ORDER BY a.attendance_pct ASC, a.student_id""",
        (course_code,),
    ).fetchall()
    if not rows:
        return StructuredResult(_abstain_sql("record_lookup"), f"no attendance rows for {course_code}")
    below = [r for r in rows if float(r["attendance_pct"]) < 75.0]
    sources = [
        Source(record_id=f"attendance:{r['student_id']}:{course_code}",
               snippet=f"{r['student_id']} ({r['name']}): {r['attendance_pct']}%")
        for r in rows[:20]
    ]
    preview = ", ".join(f"{r['student_id']} ({r['attendance_pct']}%)" for r in rows[:10])
    ans = (f"{len(rows)} students in {course_code} ({len(below)} below 75%). "
           f"Lowest attendance: {preview}.")
    return StructuredResult(sql_response("record_lookup", ans, sources))


def _student_grades(conn: DBConn, sid: str, course_code: str | None) -> StructuredResult:
    if course_code:
        row = conn.execute(
            """SELECT g.student_id, g.course_code, g.internal, g.external, g.total, g.grade, c.title
               FROM grades g JOIN courses c ON c.code = g.course_code
               WHERE g.student_id = ? AND g.course_code = ?""",
            (sid, course_code),
        ).fetchone()
        if row is None:
            return StructuredResult(_abstain_sql("record_lookup"), f"no grade row for {sid} {course_code}")
        rid = f"grades:{sid}:{course_code}"
        ans = f"Grade {row['grade']} ({row['total']:g}/100) in {course_code} {row['title']}."
        snip = f"{course_code} {row['title']}: internal {row['internal']:g}, external {row['external']:g}, total {row['total']:g}, grade {row['grade']}"
        return StructuredResult(sql_response("record_lookup", ans, [Source(record_id=rid, snippet=snip)]))

    rows = conn.execute(
        """SELECT g.course_code, c.title, g.total, g.grade
           FROM grades g JOIN courses c ON c.code = g.course_code
           WHERE g.student_id = ? ORDER BY g.course_code""",
        (sid,),
    ).fetchall()
    if not rows:
        return StructuredResult(_abstain_sql("record_lookup"), f"no grade rows for {sid}")
    parts = [f"{r['course_code']}: {r['grade']} ({r['total']:g}/100)" for r in rows]
    sources = [
        Source(record_id=f"grades:{sid}:{r['course_code']}",
               snippet=f"{r['course_code']} {r['title']}: Grade {r['grade']} ({r['total']:g}/100)")
        for r in rows
    ]
    ans = f"Grades for {sid}: " + ", ".join(parts) + "."
    return StructuredResult(sql_response("record_lookup", ans, sources))


def _student_profile(conn: DBConn, sid: str, kind: str | None) -> StructuredResult:
    row = conn.execute(
        "SELECT id, name, dept, year, cgpa, backlogs, coding_score, projects_count FROM students WHERE id = ?",
        (sid,),
    ).fetchone()
    if row is None:
        return StructuredResult(_abstain_sql("record_lookup"), f"student {sid} not found")
    rid = f"students:{sid}"
    snip = f"{row['id']} {row['name']} ({row['dept']}, Year {row['year']}): CGPA {row['cgpa']}, backlogs {row['backlogs']}"
    if kind == "cgpa":
        ans = f"CGPA for {sid} is {row['cgpa']}."
    elif kind == "backlogs":
        ans = f"{sid} has {row['backlogs']} backlog(s)."
    else:
        ans = (f"{row['name']} ({sid}, {row['dept']}, Year {row['year']}): "
               f"CGPA {row['cgpa']}, backlogs {row['backlogs']}, "
               f"coding score {row['coding_score']}, projects {row['projects_count']}.")
    return StructuredResult(sql_response("record_lookup", ans, [Source(record_id=rid, snippet=snip)]))


def _all_students_with_backlogs(conn: DBConn) -> StructuredResult:
    rows = conn.execute(
        "SELECT id, name, dept, backlogs FROM students WHERE backlogs > 0 ORDER BY backlogs DESC, id"
    ).fetchall()
    if not rows:
        return StructuredResult(sql_response("record_lookup", "No students currently have backlogs.", []))
    sources = [
        Source(record_id=f"students:{r['id']}", snippet=f"{r['id']} ({r['name']}): {r['backlogs']} backlog(s)")
        for r in rows
    ]
    listed = ", ".join(f"{r['id']} ({r['backlogs']})" for r in rows[:15])
    suffix = f" (showing 15 of {len(rows)})" if len(rows) > 15 else ""
    ans = f"{len(rows)} students have backlogs: {listed}{suffix}."
    return StructuredResult(sql_response("record_lookup", ans, sources))


def _student_skills(conn: DBConn, sid: str) -> StructuredResult:
    rows = conn.execute(
        """SELECT ss.skill_id, sk.name, ss.proficiency
           FROM student_skills ss JOIN skills sk ON sk.id = ss.skill_id
           WHERE ss.student_id = ? ORDER BY ss.proficiency DESC, sk.name""",
        (sid,),
    ).fetchall()
    if not rows:
        return StructuredResult(_abstain_sql("record_lookup"), f"no skills recorded for {sid}")
    sources = [
        Source(record_id=f"student_skills:{sid}:{r['skill_id']}",
               snippet=f"{r['name']}: proficiency {r['proficiency']}/5")
        for r in rows
    ]
    ans = f"Skills for {sid}: " + ", ".join(f"{r['name']} ({r['proficiency']}/5)" for r in rows) + "."
    return StructuredResult(sql_response("record_lookup", ans, sources))


def _schedule_lookup(conn: DBConn, ent: ExtractedEntities) -> StructuredResult:
    if not ent.course_codes:
        return StructuredResult(_abstain_sql("record_lookup"), "no course code in schedule query")
    code = ent.course_codes[0]
    if ent.session_type:
        rows = conn.execute(
            """SELECT course_code, session_type, day_or_date, start_time, end_time, room
               FROM schedules WHERE course_code = ? AND session_type = ? ORDER BY day_or_date""",
            (code, ent.session_type),
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT course_code, session_type, day_or_date, start_time, end_time, room
               FROM schedules WHERE course_code = ? ORDER BY session_type, day_or_date""",
            (code,),
        ).fetchall()
    if not rows:
        return StructuredResult(_abstain_sql("record_lookup"), f"no schedule for {code} ({ent.session_type})")
    sources = [
        Source(
            record_id=f"schedules:{r['course_code']}:{r['session_type']}:{r['day_or_date']}",
            snippet=f"{r['course_code']} {r['session_type']} on {r['day_or_date']} {r['start_time']}-{r['end_time']} ({r['room']})",
        )
        for r in rows
    ]
    if len(rows) == 1:
        r = rows[0]
        ans = f"{code} {r['session_type']} is on {r['day_or_date']}, {r['start_time']} to {r['end_time']} in {r['room']}."
    else:
        parts = [f"{r['session_type']} {r['day_or_date']} {r['start_time']}-{r['end_time']} ({r['room']})" for r in rows]
        ans = f"Schedule for {code}: " + "; ".join(parts) + "."
    return StructuredResult(sql_response("record_lookup", ans, sources))


def _courses_catalog(conn: DBConn, target_student_id: str | None) -> StructuredResult:
    rows = conn.execute(
        "SELECT code, title, dept, credits FROM courses ORDER BY code"
    ).fetchall()
    if not rows:
        return StructuredResult(_abstain_sql("record_lookup"), "no courses in database")
    sem_row = conn.execute(
        "SELECT semester FROM enrollments WHERE (? IS NULL OR student_id = ?) ORDER BY semester DESC LIMIT 1",
        (target_student_id, target_student_id),
    ).fetchone()
    sem_label = f" for semester {sem_row['semester']}" if sem_row else ""
    sources = [
        Source(
            record_id=f"courses:{r['code']}",
            snippet=f"{r['code']} {r['title']} ({r['dept']}, {r['credits']} credits)",
        )
        for r in rows
    ]
    listed = "; ".join(f"{r['code']} {r['title']} ({r['dept']}, {r['credits']} cr)" for r in rows)
    ans = f"Available courses{sem_label} ({len(rows)}): {listed}."
    return StructuredResult(sql_response("record_lookup", ans, sources))


def _companies_catalog(conn: DBConn) -> StructuredResult:
    rows = conn.execute(
        """SELECT c.id, c.name, c.role, c.ctc_lpa, cc.min_cgpa, cc.max_backlogs
           FROM companies c
           LEFT JOIN company_criteria cc ON cc.company_id = c.id
           ORDER BY c.ctc_lpa DESC, c.name"""
    ).fetchall()
    if not rows:
        return StructuredResult(_abstain_sql("record_lookup"), "no companies in database")
    sources = [
        Source(
            record_id=f"companies:{r['id']}",
            snippet=(
                f"{r['name']} {r['role']} (CTC {r['ctc_lpa']:g} LPA, "
                f"min CGPA {r['min_cgpa']}, max backlogs {r['max_backlogs']})"
                if r["min_cgpa"] is not None
                else f"{r['name']} {r['role']}"
            ),
        )
        for r in rows
    ]
    listed = "; ".join(
        f"{r['name']} {r['role']} ({r['ctc_lpa']:g} LPA, min CGPA {r['min_cgpa']})"
        if r["min_cgpa"] is not None
        else f"{r['name']} {r['role']}"
        for r in rows
    )
    ans = f"Placement companies in AMYPO's records ({len(rows)}): {listed}."
    return StructuredResult(sql_response("record_lookup", ans, sources))


def _company_criteria_lookup(conn: DBConn, company_id: str | None) -> StructuredResult:
    if not company_id:
        return StructuredResult(_abstain_sql("record_lookup"), "missing company_id for criteria lookup")
    row = conn.execute(
        """SELECT c.id, c.name, c.role, c.ctc_lpa, cc.min_cgpa, cc.max_backlogs,
                  cc.min_attendance, cc.required_skills_json, cc.eligible_depts_json
           FROM companies c
           LEFT JOIN company_criteria cc ON cc.company_id = c.id
           WHERE c.id = ?""",
        (company_id,),
    ).fetchone()
    if row is None:
        return StructuredResult(_abstain_sql("record_lookup"), f"company {company_id} not found")
    skill_names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM skills").fetchall()}
    req_skills = json.loads(row["required_skills_json"] or "[]")
    skills_txt = ", ".join(
        f"{skill_names.get(s['skill_id'], s['skill_id'])} (min level {s['min_proficiency']}/5)"
        for s in req_skills
    ) or "none specified"
    depts = json.loads(row["eligible_depts_json"]) if row["eligible_depts_json"] else None
    depts_txt = ", ".join(depts) if depts else "All branches"
    ans = (
        f"Criteria for {row['name']} {row['role']} (CTC {row['ctc_lpa']:g} LPA): "
        f"minimum CGPA {row['min_cgpa']}, max backlogs {row['max_backlogs']}, "
        f"minimum attendance {row['min_attendance']}%, eligible branches: {depts_txt}, "
        f"required skills: {skills_txt}."
    )
    sources = [
        Source(record_id=f"companies:{row['id']}", snippet=f"{row['name']} {row['role']} ({row['ctc_lpa']:g} LPA)"),
        Source(record_id=f"company_criteria:{row['id']}", snippet=ans),
    ]
    return StructuredResult(sql_response("record_lookup", ans, sources))


__all__ = ["ABSTAIN_MESSAGE", "SQL_CONFIDENCE", "StructuredResult", "run_record_lookup", "sql_response"]
