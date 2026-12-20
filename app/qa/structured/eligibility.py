"""Deterministic placement eligibility checks over SQL rows (CLAUDE.md §8)."""
from __future__ import annotations

import json
from dataclasses import dataclass

from app.core.db.conn import DBConn
from app.qa.schemas import Source
from app.qa.structured.sql_templates import StructuredResult, _abstain_sql, sql_response


@dataclass(frozen=True)
class EligibilityReport:
    student_id: str
    company_id: str
    company_label: str
    eligible: bool
    failures: list[str]
    criteria_checks: list[str]
    avg_attendance: float
    sources: list[Source]


def evaluate_eligibility(conn: DBConn, student_id: str, company_id: str) -> EligibilityReport | None:
    stu = conn.execute(
        "SELECT id, name, dept, cgpa, backlogs, coding_score, projects_count FROM students WHERE id = ?",
        (student_id,),
    ).fetchone()
    comp = conn.execute(
        """SELECT c.id, c.name, c.role, c.ctc_lpa, cc.min_cgpa, cc.max_backlogs, cc.min_attendance,
                  cc.required_skills_json, cc.eligible_depts_json
           FROM companies c JOIN company_criteria cc ON cc.company_id = c.id
           WHERE c.id = ?""",
        (company_id,),
    ).fetchone()
    if stu is None or comp is None:
        return None

    att_rows = conn.execute(
        "SELECT course_code, attendance_pct FROM attendance WHERE student_id = ? ORDER BY course_code",
        (student_id,),
    ).fetchall()
    avg_att = round(sum(float(r["attendance_pct"]) for r in att_rows) / len(att_rows), 2) if att_rows else 0.0

    skill_rows = conn.execute(
        """SELECT ss.skill_id, ss.proficiency, sk.name
           FROM student_skills ss JOIN skills sk ON sk.id = ss.skill_id
           WHERE ss.student_id = ?""",
        (student_id,),
    ).fetchall()
    owned = {r["skill_id"]: int(r["proficiency"]) for r in skill_rows}
    skill_names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM skills").fetchall()}

    req_skills = json.loads(comp["required_skills_json"])
    eligible_depts = json.loads(comp["eligible_depts_json"]) if comp["eligible_depts_json"] else None
    label = f"{comp['name']} {comp['role']}".strip()

    failures: list[str] = []
    checks: list[str] = []

    if eligible_depts is not None:
        ok_dept = stu["dept"] in eligible_depts
        checks.append(f"branch {stu['dept']} ({'pass' if ok_dept else 'fail'})")
        if not ok_dept:
            failures.append(f"branch {stu['dept']} not in eligible branches")
    else:
        checks.append("branch all eligible (pass)")

    ok_cgpa = float(stu["cgpa"]) >= float(comp["min_cgpa"])
    checks.append(f"CGPA {stu['cgpa']} >= {comp['min_cgpa']} ({'pass' if ok_cgpa else 'fail'})")
    if not ok_cgpa:
        failures.append(f"CGPA {stu['cgpa']} < {comp['min_cgpa']}")

    ok_bl = int(stu["backlogs"]) <= int(comp["max_backlogs"])
    checks.append(f"backlogs {stu['backlogs']} <= {comp['max_backlogs']} ({'pass' if ok_bl else 'fail'})")
    if not ok_bl:
        failures.append(f"backlogs {stu['backlogs']} > {comp['max_backlogs']}")

    ok_att = avg_att >= float(comp["min_attendance"])
    checks.append(f"attendance {avg_att}% >= {comp['min_attendance']}% ({'pass' if ok_att else 'fail'})")
    if not ok_att:
        failures.append(f"attendance {avg_att}% < {comp['min_attendance']}%")

    for req in req_skills:
        sid = req["skill_id"]
        need = int(req["min_proficiency"])
        have = owned.get(sid, 0)
        sname = skill_names.get(sid, sid)
        ok_sk = have >= need
        checks.append(f"{sname} {have} >= {need} ({'pass' if ok_sk else 'fail'})")
        if not ok_sk:
            failures.append(f"{sname} proficiency {have} < {need}")

    sources: list[Source] = [
        Source(record_id=f"students:{student_id}",
               snippet=f"{student_id} ({stu['dept']}): CGPA {stu['cgpa']}, backlogs {stu['backlogs']}"),
        Source(record_id=f"company_criteria:{company_id}",
               snippet=f"{label}: min CGPA {comp['min_cgpa']}, max backlogs {comp['max_backlogs']}, min attendance {comp['min_attendance']}%"),
        Source(record_id=f"companies:{company_id}",
               snippet=f"{comp['name']} - {comp['role']} (CTC {comp['ctc_lpa']} LPA)"),
    ]
    for r in att_rows:
        sources.append(Source(record_id=f"attendance:{student_id}:{r['course_code']}",
                              snippet=f"{r['course_code']}: {r['attendance_pct']}%"))
    for req in req_skills:
        sk_id = req["skill_id"]
        if sk_id in owned:
            sources.append(Source(record_id=f"student_skills:{student_id}:{sk_id}",
                                  snippet=f"{skill_names.get(sk_id, sk_id)}: proficiency {owned[sk_id]}/5"))

    return EligibilityReport(
        student_id=student_id,
        company_id=company_id,
        company_label=label,
        eligible=(not failures),
        failures=failures,
        criteria_checks=checks,
        avg_attendance=avg_att,
        sources=sources,
    )


def run_eligibility_check(
    conn: DBConn, company_id: str | None, target_student_id: str | None, all_students: bool,
    generic_companies: bool = False,
) -> StructuredResult:
    if not company_id:
        if target_student_id and not all_students and generic_companies:
            return _list_eligible_companies_for_student(conn, target_student_id)
        return StructuredResult(_abstain_sql("eligibility_check"), "no matching company found")

    if all_students:
        return _list_eligible_for_company(conn, company_id)

    if not target_student_id:
        return StructuredResult(_abstain_sql("eligibility_check"), "no target student_id")

    rep = evaluate_eligibility(conn, target_student_id, company_id)
    if rep is None:
        return StructuredResult(_abstain_sql("eligibility_check"), f"missing student {target_student_id} or company {company_id}")

    if rep.eligible:
        ans = (f"Eligible for {rep.company_label}: CGPA, backlogs, attendance ({rep.avg_attendance}%) "
               f"and skills all meet the criteria ({'; '.join(rep.criteria_checks)}).")
    else:
        ans = f"Not eligible for {rep.company_label}: " + "; ".join(rep.failures) + "."
    return StructuredResult(sql_response("eligibility_check", ans, rep.sources))


def _list_eligible_for_company(conn: DBConn, company_id: str) -> StructuredResult:
    comp = conn.execute("SELECT id, name, role FROM companies WHERE id = ?", (company_id,)).fetchone()
    if comp is None:
        return StructuredResult(_abstain_sql("eligibility_check"), f"unknown company {company_id}")
    student_ids = [r["id"] for r in conn.execute("SELECT id FROM students ORDER BY id").fetchall()]
    eligible_ids: list[str] = []
    for sid in student_ids:
        rep = evaluate_eligibility(conn, sid, company_id)
        if rep is not None and rep.eligible:
            eligible_ids.append(sid)

    label = f"{comp['name']} {comp['role']}".strip()
    sources = [Source(record_id=f"company_criteria:{company_id}", snippet=f"Eligibility criteria for {label}")]
    sources.extend(Source(record_id=f"students:{sid}", snippet=f"Eligible student {sid}") for sid in eligible_ids)
    if eligible_ids:
        ans = f"{len(eligible_ids)} students are eligible for {label}: {', '.join(eligible_ids)}."
    else:
        ans = f"No students currently meet the criteria for {label}."
    return StructuredResult(sql_response("eligibility_check", ans, sources))


def _list_eligible_companies_for_student(conn: DBConn, student_id: str) -> StructuredResult:
    """Evaluate a single student against all placement companies in AMYPO."""
    comps = conn.execute(
        "SELECT id, name, role, ctc_lpa FROM companies ORDER BY ctc_lpa DESC, name"
    ).fetchall()
    if not comps:
        return StructuredResult(_abstain_sql("eligibility_check"), "no companies configured")

    eligible_lines: list[str] = []
    near_miss_lines: list[str] = []
    sources: list[Source] = []
    seen_sids: set[str] = set()

    for c in comps:
        rep = evaluate_eligibility(conn, student_id, c["id"])
        if rep is None:
            continue
        for s in rep.sources:
            if s.record_id not in seen_sids:
                seen_sids.add(s.record_id)
                sources.append(s)
        tag = f"{rep.company_label} ({float(c['ctc_lpa']):g} LPA)"
        if rep.eligible:
            eligible_lines.append(tag)
        elif len(rep.failures) <= 2:
            near_miss_lines.append(f"{tag} [needs: {'; '.join(rep.failures)}]")

    if not seen_sids:
        return StructuredResult(_abstain_sql("eligibility_check"), f"missing student {student_id}")

    parts: list[str] = []
    if eligible_lines:
        parts.append(f"Eligible right now for {student_id} ({len(eligible_lines)}): {', '.join(eligible_lines)}.")
    else:
        parts.append(f"{student_id} does not currently meet all criteria for any of the {len(comps)} companies.")
    if near_miss_lines:
        parts.append(f"Close stretch targets: {', '.join(near_miss_lines[:4])}.")
    return StructuredResult(sql_response("eligibility_check", " ".join(parts), sources))
