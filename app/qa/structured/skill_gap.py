"""Deterministic skill-gap analysis and learning module recommendations (CLAUDE.md §8)."""
from __future__ import annotations

import json

from app.core.db.conn import DBConn
from app.qa.schemas import Source
from app.qa.structured.sql_templates import StructuredResult, _abstain_sql, sql_response


def run_skill_gap(conn: DBConn, student_id: str | None, company_id: str | None) -> StructuredResult:
    if not student_id or not company_id:
        return StructuredResult(_abstain_sql("skill_gap"), "missing student_id or company_id")

    stu = conn.execute("SELECT id, name FROM students WHERE id = ?", (student_id,)).fetchone()
    comp = conn.execute(
        """SELECT c.id, c.name, c.role, cc.required_skills_json
           FROM companies c JOIN company_criteria cc ON cc.company_id = c.id
           WHERE c.id = ?""",
        (company_id,),
    ).fetchone()
    if stu is None or comp is None:
        return StructuredResult(_abstain_sql("skill_gap"), f"missing {student_id} or {company_id}")

    owned = {
        r["skill_id"]: int(r["proficiency"])
        for r in conn.execute("SELECT skill_id, proficiency FROM student_skills WHERE student_id = ?", (student_id,)).fetchall()
    }
    skill_names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM skills").fetchall()}
    mod_rows = conn.execute(
        "SELECT skill_id, module, weight FROM module_skill_map ORDER BY skill_id, weight DESC, module"
    ).fetchall()
    modules: dict[str, list[tuple[str, float]]] = {}
    for r in mod_rows:
        modules.setdefault(r["skill_id"], []).append((r["module"], float(r["weight"])))

    req_skills = json.loads(comp["required_skills_json"])
    label = f"{comp['name']} {comp['role']}".strip()
    sources: list[Source] = [
        Source(record_id=f"company_criteria:{company_id}", snippet=f"Required skills for {label}"),
    ]
    gap_parts: list[str] = []

    for req in req_skills:
        sk_id = req["skill_id"]
        need = int(req["min_proficiency"])
        have = owned.get(sk_id, 0)
        if have >= need:
            continue
        sk_name = skill_names.get(sk_id, sk_id)
        if have > 0:
            sources.append(Source(record_id=f"student_skills:{student_id}:{sk_id}",
                                  snippet=f"{sk_name}: proficiency {have}/5"))
        mods = modules.get(sk_id, [])
        if mods:
            top_mod, top_w = mods[0]
            sources.append(Source(record_id=f"module_skill_map:{sk_id}:{top_mod}",
                                  snippet=f"{sk_name} -> {top_mod} (weight {top_w})"))
            mod_text = top_mod
        else:
            mod_text = "No mapped module"
        gap_parts.append(f"{sk_name} (have {have}, need {need}) -> {mod_text}")

    if not gap_parts:
        for req in req_skills:
            sk_id = req["skill_id"]
            if sk_id in owned:
                sources.append(Source(record_id=f"student_skills:{student_id}:{sk_id}",
                                      snippet=f"{skill_names.get(sk_id, sk_id)}: {owned[sk_id]}/5"))
        ans = f"No skill gaps for {label}: all required skills meet or exceed the minimum proficiency."
        return StructuredResult(sql_response("skill_gap", ans, sources))

    return StructuredResult(sql_response("skill_gap", "; ".join(gap_parts), sources))
