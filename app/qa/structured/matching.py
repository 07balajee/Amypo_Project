"""Deterministic student-company matching & near-miss ranking (CLAUDE.md §8, staff only)."""
from __future__ import annotations

import json
from dataclasses import dataclass

from app.core.config import PlacementWeights
from app.core.db.conn import DBConn
from app.qa.schemas import Source
from app.qa.structured.eligibility import evaluate_eligibility
from app.qa.structured.sql_templates import StructuredResult, _abstain_sql, sql_response


@dataclass(frozen=True)
class RankedCandidate:
    student_id: str
    name: str
    score: float
    cgpa: float
    coding_score: float
    projects_count: int


def _match_score(
    stu: dict, owned_skills: dict[str, int], req_skills: list[dict], max_projects: int, w: PlacementWeights,
) -> float:
    if req_skills:
        skill_cov = sum(min(owned_skills.get(r["skill_id"], 0), 5) / 5.0 for r in req_skills) / len(req_skills)
    else:
        skill_cov = 1.0
    norm_cgpa = min(max(float(stu["cgpa"]) / 10.0, 0.0), 1.0)
    norm_coding = min(max(float(stu["coding_score"]) / 100.0, 0.0), 1.0)
    norm_projects = min(max(int(stu["projects_count"]) / max(max_projects, 1), 0.0), 1.0)
    total = w.skills + w.cgpa + w.coding + w.projects
    scale = 100.0 / total if total > 0 else 1.0
    return round(
        (w.skills * skill_cov + w.cgpa * norm_cgpa + w.coding * norm_coding + w.projects * norm_projects) * scale,
        2,
    )


def run_match_students(
    conn: DBConn, company_id: str | None, weights: PlacementWeights, top_n: int = 5,
) -> StructuredResult:
    if not company_id:
        return StructuredResult(_abstain_sql("match_students"), "no matching company found")

    comp = conn.execute(
        """SELECT c.id, c.name, c.role, cc.required_skills_json
           FROM companies c JOIN company_criteria cc ON cc.company_id = c.id
           WHERE c.id = ?""",
        (company_id,),
    ).fetchone()
    if comp is None:
        return StructuredResult(_abstain_sql("match_students"), f"unknown company {company_id}")

    req_skills = json.loads(comp["required_skills_json"])
    students = conn.execute(
        "SELECT id, name, dept, cgpa, backlogs, coding_score, projects_count FROM students ORDER BY id"
    ).fetchall()
    if not students:
        return StructuredResult(_abstain_sql("match_students"), "no students in database")

    skill_rows = conn.execute("SELECT student_id, skill_id, proficiency FROM student_skills").fetchall()
    skills_by_student: dict[str, dict[str, int]] = {}
    for r in skill_rows:
        skills_by_student.setdefault(r["student_id"], {})[r["skill_id"]] = int(r["proficiency"])

    max_projects = max(6, max(int(s["projects_count"]) for s in students))
    eligible: list[RankedCandidate] = []
    near_misses: list[tuple[str, str, str]] = []

    for stu in students:
        rep = evaluate_eligibility(conn, stu["id"], company_id)
        if rep is None:
            continue
        if rep.eligible:
            sc = _match_score(dict(stu), skills_by_student.get(stu["id"], {}), req_skills, max_projects, weights)
            eligible.append(RankedCandidate(
                stu["id"], stu["name"], sc, float(stu["cgpa"]),
                float(stu["coding_score"]), int(stu["projects_count"]),
            ))
        elif len(rep.failures) == 1:
            near_misses.append((stu["id"], stu["name"], rep.failures[0]))

    eligible.sort(key=lambda c: (-c.score, -c.cgpa, c.student_id))
    top = eligible[: max(1, top_n)]
    label = f"{comp['name']} {comp['role']}".strip()
    sources = [
        Source(record_id=f"companies:{company_id}", snippet=f"{comp['name']} - {comp['role']}"),
        Source(record_id=f"company_criteria:{company_id}", snippet=f"Criteria for {label}"),
    ]
    sources.extend(
        Source(record_id=f"students:{c.student_id}",
               snippet=f"{c.student_id} ({c.name}): score {c.score}, CGPA {c.cgpa}, coding {c.coding_score}")
        for c in top
    )
    sources.extend(
        Source(record_id=f"students:{sid}", snippet=f"Near miss {sid} ({name}): {gap}")
        for sid, name, gap in near_misses[:5]
    )

    weight_str = (f"weights: skills {weights.skills:g}%, CGPA {weights.cgpa:g}%, "
                  f"coding {weights.coding:g}%, projects {weights.projects:g}%")
    if top:
        ranked_str = "; ".join(f"#{i} {c.student_id} {c.name} (score {c.score})" for i, c in enumerate(top, 1))
        ans = f"Top {len(top)} of {len(eligible)} eligible students for {label} ({weight_str}): {ranked_str}."
    else:
        ans = f"No students currently meet all criteria for {label}."

    if near_misses:
        nm_str = "; ".join(f"{sid} {name} ({gap})" for sid, name, gap in near_misses[:5])
        ans += f" Near misses (1 criterion short): {nm_str}."

    return StructuredResult(sql_response("match_students", ans, sources))
