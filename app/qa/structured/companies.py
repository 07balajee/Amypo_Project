"""Incremental company addition from a free-text job description (CLAUDE.md §2a, ADR-2).

1. Extract structured criteria via the local model (with strict JSON schema & policy defaults).
2. Normalise extracted skill names onto `skills` (rapidfuzz -> Embedder cosine); flag unmapped.
3. Return draft until staff confirms (`confirm=True`), then upsert in one transaction and add
   JD chunks incrementally without full reindexing.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
from rapidfuzz import fuzz

from app.core.db.conn import DBConn
from app.core.embed import Embedder, EmbedderError
from app.ingest.chunker import chunk_text
from app.qa.router_client import RouterClient, RouterUnavailable

DEFAULT_MIN_CGPA = 6.0
DEFAULT_MAX_BACKLOGS = 1
DEFAULT_MIN_ATTENDANCE = 75.0


@dataclass(frozen=True)
class SkillMatchResult:
    mapped: list[dict[str, Any]]
    unmapped: list[dict[str, Any]]


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or f"comp_{uuid.uuid4().hex[:6]}"


def _regex_extract_jd(jd_text: str, name_hint: str | None = None, role_hint: str | None = None) -> dict[str, Any]:
    """Deterministic fallback parser when LLM output isn't valid JSON or router is down."""
    cgpa_m = re.search(r"cgpa\s*(?:>=|at least|min(?:imum)?|:)?\s*(\d+(?:\.\d+)?)", jd_text, re.IGNORECASE)
    bl_m = re.search(r"(?:max(?:imum)?\s+)?backlogs?\s*(?:<=|:)?\s*(\d+)", jd_text, re.IGNORECASE)
    att_m = re.search(r"attendance\s*(?:>=|at least|min(?:imum)?|:)?\s*(\d+(?:\.\d+)?)\s*%?", jd_text, re.IGNORECASE)
    ctc_m = re.search(r"(?:ctc|package|salary)\s*(?::|of|is)?\s*(?:rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*lpa", jd_text, re.IGNORECASE)

    return {
        "name": name_hint or "New Company",
        "role": role_hint or "Engineer",
        "ctc_lpa": float(ctc_m.group(1)) if ctc_m else None,
        "min_cgpa": float(cgpa_m.group(1)) if cgpa_m else DEFAULT_MIN_CGPA,
        "max_backlogs": int(bl_m.group(1)) if bl_m else DEFAULT_MAX_BACKLOGS,
        "min_attendance": float(att_m.group(1)) if att_m else DEFAULT_MIN_ATTENDANCE,
        "eligible_depts": None,
        "required_skills": [],
    }


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


async def extract_jd_draft(
    jd_text: str,
    router: RouterClient | None,
    name_hint: str | None = None,
    role_hint: str | None = None,
) -> dict[str, Any]:
    """Use the local model (via Router) to extract JD criteria, falling back cleanly."""
    extracted: dict[str, Any] | None = None
    if router is not None:
        prompt = (
            "Extract placement criteria from the job description below as a single JSON object with keys: "
            "name (string), role (string), ctc_lpa (number or null), min_cgpa (number), "
            "max_backlogs (integer), min_attendance (number), eligible_depts (array of strings or null), "
            "required_skills (array of {\"name\": string, \"min_proficiency\": integer 1-5}). "
            "Return JSON only.\n\n"
            f"Job Description:\n{jd_text}"
        )
        try:
            res = await router.route(
                f"jd-{uuid.uuid4().hex[:10]}",
                f"Extract JD criteria for {name_hint or 'company'}",
                [{"role": "system", "content": "You output valid JSON only."}, {"role": "user", "content": prompt}],
                max_tokens=320,
                user_scope="staff_admin",
                complexity_hint="medium",
            )
            if res.routed_to != "offline_fallback":
                extracted = _parse_json_object(res.response)
        except RouterUnavailable:
            extracted = None

    fallback = _regex_extract_jd(jd_text, name_hint, role_hint)
    if extracted is None:
        return fallback

    # Apply policy defaults for missing fields.
    return {
        "name": str(extracted.get("name") or name_hint or fallback["name"]),
        "role": str(extracted.get("role") or role_hint or fallback["role"]),
        "ctc_lpa": extracted.get("ctc_lpa") if extracted.get("ctc_lpa") is not None else fallback["ctc_lpa"],
        "min_cgpa": float(extracted["min_cgpa"]) if extracted.get("min_cgpa") is not None else fallback["min_cgpa"],
        "max_backlogs": int(extracted["max_backlogs"]) if extracted.get("max_backlogs") is not None else fallback["max_backlogs"],
        "min_attendance": float(extracted["min_attendance"]) if extracted.get("min_attendance") is not None else fallback["min_attendance"],
        "eligible_depts": extracted.get("eligible_depts"),
        "required_skills": extracted.get("required_skills") or [],
    }


async def normalise_skills(
    conn: DBConn, raw_skills: list[dict[str, Any]], embedder: Embedder | None,
    jd_text: str = "",
) -> SkillMatchResult:
    """Map JD skill names onto `skills` via rapidfuzz, then Embedder cosine; flag unmapped."""
    rows = conn.execute("SELECT id, name FROM skills ORDER BY id").fetchall()
    canonical = [(r["id"], r["name"]) for r in rows]

    # If extraction yielded no skills, check if canonical skill names appear directly in the JD.
    candidates = list(raw_skills)
    if not candidates and jd_text:
        jd_low = jd_text.lower()
        for sid, sname in canonical:
            if re.search(rf"\b{re.escape(sname.lower())}\b", jd_low):
                candidates.append({"skill_id": sid, "name": sname, "min_proficiency": 2})

    mapped: list[dict[str, Any]] = []
    need_embed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for item in candidates:
        prof = int(item.get("min_proficiency", 2))
        prof = max(1, min(5, prof))
        if item.get("skill_id") and any(sid == item["skill_id"] for sid, _ in canonical):
            sid = item["skill_id"]
            if sid not in seen_ids:
                seen_ids.add(sid)
                mapped.append({"skill_id": sid, "min_proficiency": prof})
            continue
        raw_name = str(item.get("name") or "").strip()
        if not raw_name:
            continue
        best_sid, best_score = None, 0.0
        for sid, sname in canonical:
            score = max(fuzz.WRatio(raw_name.lower(), sname.lower()),
                        fuzz.token_set_ratio(raw_name.lower(), sname.lower()))
            if score > best_score:
                best_score, best_sid = score, sid
        if best_sid is not None and best_score >= 82:
            if best_sid not in seen_ids:
                seen_ids.add(best_sid)
                mapped.append({"skill_id": best_sid, "min_proficiency": prof})
        else:
            need_embed.append({"name": raw_name, "min_proficiency": prof})

    unmapped: list[dict[str, Any]] = []
    if need_embed and embedder is not None and canonical:
        try:
            q_vecs = await embedder.embed_documents([x["name"] for x in need_embed])
            s_vecs = await embedder.embed_documents([sname for _, sname in canonical])
            sims = q_vecs @ s_vecs.T
            for item, row_sims in zip(need_embed, sims, strict=True):
                idx = int(np.argmax(row_sims))
                if float(row_sims[idx]) >= 0.78:
                    sid = canonical[idx][0]
                    if sid not in seen_ids:
                        seen_ids.add(sid)
                        mapped.append({"skill_id": sid, "min_proficiency": item["min_proficiency"]})
                else:
                    unmapped.append(item)
        except EmbedderError:
            unmapped.extend(need_embed)
    else:
        unmapped.extend(need_embed)

    return SkillMatchResult(mapped=mapped, unmapped=unmapped)


def upsert_company(conn: DBConn, company_id: str, draft: dict[str, Any], jd_text: str) -> list[dict]:
    """Insert or replace one company, its criteria, and its JD document/chunks in one transaction."""
    name = str(draft["name"]).strip()
    role = str(draft["role"]).strip()
    ctc = float(draft["ctc_lpa"]) if draft.get("ctc_lpa") is not None else None
    min_cgpa = float(draft.get("min_cgpa", DEFAULT_MIN_CGPA))
    max_backlogs = int(draft.get("max_backlogs", DEFAULT_MAX_BACKLOGS))
    min_att = float(draft.get("min_attendance", DEFAULT_MIN_ATTENDANCE))
    req_skills = json.dumps(draft.get("required_skills", []), separators=(",", ":"))
    depts = json.dumps(draft["eligible_depts"]) if draft.get("eligible_depts") else None

    conn.execute(
        "REPLACE INTO companies (id, name, role, ctc_lpa) VALUES (?, ?, ?, ?)",
        (company_id, name, role, ctc),
    )
    conn.execute(
        """REPLACE INTO company_criteria
           (company_id, min_cgpa, max_backlogs, min_attendance, required_skills_json, eligible_depts_json)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (company_id, min_cgpa, max_backlogs, min_att, req_skills, depts),
    )

    doc_id = f"jd_{company_id}"
    version_row = conn.execute("SELECT index_version FROM documents LIMIT 1").fetchone()
    index_version = version_row["index_version"] if version_row else "v1"
    conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    conn.execute(
        "REPLACE INTO documents (doc_id, title, doc_type, source_path, index_version) VALUES (?, ?, ?, ?, ?)",
        (doc_id, f"{name} {role} Job Description", "other", f"admin/jd/{company_id}", index_version),
    )
    chunks = chunk_text(doc_id, jd_text) if jd_text.strip() else []
    for c in chunks:
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, ordinal, text, token_count, index_version) VALUES (?, ?, ?, ?, ?, ?)",
            (c.chunk_id, c.doc_id, c.ordinal, c.text, c.token_count, index_version),
        )
    return [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": f"{name} {role} Job Description",
             "text": c.text, "token_count": c.token_count} for c in chunks]
