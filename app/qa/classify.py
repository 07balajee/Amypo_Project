"""Intent classification, entity extraction, and follow-up rewriting (CLAUDE.md §8).

Intents:
  record_lookup      SQL (grades, attendance, CGPA, backlogs, schedules, student lists)
  eligibility_check  SQL (am I / is S... / which students are eligible for company X)
  match_students     SQL, staff only (top N / rank / match students for company X)
  skill_gap          SQL (what skills to improve / missing skills for company X)
  knowledge          RAG (syllabi, FAQs, policies, general college information)
  out_of_scope       abstain directly (e.g. "write my assignment")

Stage 1: deterministic regex/keyword rules + rapidfuzz entity matching against `companies`.
Stage 2: LogisticRegression on Embedder vectors for unresolved queries (degrades to `knowledge`
         if the embedding server is unavailable).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from rapidfuzz import fuzz

from app.core.db.conn import DBConn
from app.core.embed import Embedder, EmbedderError

log = logging.getLogger(__name__)

Intent = Literal[
    "record_lookup",
    "eligibility_check",
    "match_students",
    "skill_gap",
    "knowledge",
    "out_of_scope",
]

_STUDENT_ID = re.compile(r"\b(S\d{4}[A-Za-z]{2}\d{3})\b", re.IGNORECASE)
_COURSE_CODE = re.compile(r"\b([A-Za-z]{2,4}\d{3})\b")
_TOP_N = re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE)

_PERSONAL_REF = re.compile(r"\b(my|i|me|mine|do i|did i|am i|have i)\b", re.IGNORECASE)
_ALL_STUDENTS = re.compile(
    r"\b(which students|all students|list all students|students who|students with|everyone)\b",
    re.IGNORECASE,
)

# Policy / syllabus markers prevent policy questions (e.g. "minimum attendance required") from
# being misrouted to personal SQL templates.
_KNOWLEDGE_STRONG = re.compile(
    r"\b(prerequisite|prerequisites|syllabus|unit\s*\d|textbook|credits?|policy|rule|"
    r"condonation|scholarship|distinction|first class|converted|percentage|grade points?|"
    r"malpractice|similarity|one-offer|dream company|stages of|tuition|hostel|library|"
    r"hall ticket|re-?evaluation|portal|bus fee|refund|late fee|what happens if|below \d+%|"
    r"minimum attendance|attendance required)\b",
    re.IGNORECASE,
)

_OUT_OF_SCOPE = re.compile(
    r"\b(write my\b.*\b(assignment|homework|essay|code|report)|do my homework)\b",
    re.IGNORECASE,
)

_ELIGIBILITY_KW = re.compile(r"\b(eligible|eligibility|qualify|shortlist)\b", re.IGNORECASE)
_MATCH_KW = re.compile(
    r"\b(top\s+\d+|rank|match|best candidates|recommend students|shortlist top)\b",
    re.IGNORECASE,
)
_SKILL_GAP_KW = re.compile(
    r"\b(skill\s*gap|skills?\b.*\b(improve|need|missing|lack|learn|develop|for)|"
    r"what should i (learn|study|improve)|improve for)\b",
    re.IGNORECASE,
)

_ATTENDANCE_KW = re.compile(r"\battendance\b", re.IGNORECASE)
_GRADE_KW = re.compile(r"\b(grade|grades|marks|score)\b", re.IGNORECASE)
_CGPA_KW = re.compile(r"\bcgpa\b", re.IGNORECASE)
_BACKLOG_KW = re.compile(r"\bbacklogs?\b", re.IGNORECASE)
_SCHEDULE_KW = re.compile(
    r"\b(exam|end-semester exam|lab|lecture|timetable|schedule|when is|timing|room)\b",
    re.IGNORECASE,
)
_SKILLS_LIST_KW = re.compile(r"\b(my skills|what skills do i have)\b", re.IGNORECASE)

_FOLLOWUP_PRONOUN = re.compile(r"\b(it|that company|that course|the same|same company|same course)\b", re.IGNORECASE)
_FOLLOWUP_SHORT = re.compile(r"^\s*(what about|how about|and for|and in)\b", re.IGNORECASE)

# Stage-2 prototype phrases for unresolved queries (trained in-memory on Embedder vectors).
_STAGE2_PROTOTYPES: list[tuple[str, Intent]] = [
    ("What is my attendance percentage in a subject?", "record_lookup"),
    ("Show my CGPA, grades, and pending backlogs.", "record_lookup"),
    ("When is my next exam or lab session scheduled?", "record_lookup"),
    ("Am I eligible to sit for this company placement drive?", "eligibility_check"),
    ("Which students meet the cutoff criteria for this company?", "eligibility_check"),
    ("Rank the top 5 matching candidates for this placement role.", "match_students"),
    ("Which skills am I missing and what modules should I take?", "skill_gap"),
    ("What does the course syllabus cover and what are the college rules?", "knowledge"),
    ("Tell me about hostel fees, library fine, and academic policy.", "knowledge"),
]


@dataclass(frozen=True)
class CompanyRef:
    company_id: str
    name: str
    role: str

    @property
    def label(self) -> str:
        return f"{self.name} {self.role}".strip()


@dataclass
class ExtractedEntities:
    student_ids: list[str] = field(default_factory=list)
    course_codes: list[str] = field(default_factory=list)
    company_id: str | None = None
    company_name: str | None = None
    top_n: int | None = None
    record_kind: str | None = None
    session_type: str | None = None
    all_students: bool = False


@dataclass(frozen=True)
class Classification:
    intent: Intent
    entities: ExtractedEntities
    stage: str               # "rule" | "embedding" | "fallback"
    complexity_hint: str     # "low" | "medium"
    rewritten_question: str


def load_companies(conn: DBConn) -> list[CompanyRef]:
    rows = conn.execute("SELECT id, name, role FROM companies ORDER BY id").fetchall()
    return [CompanyRef(r["id"], r["name"], r["role"]) for r in rows]


def match_company(question: str, companies: list[CompanyRef]) -> CompanyRef | None:
    """Fuzzy-match a company name/role in `question` without false-matching unknown companies."""
    if not companies:
        return None
    q_low = question.lower()
    # Exact / substring match on `name role` or `name` first.
    exact_matches = [c for c in companies if c.label.lower() in q_low]
    if exact_matches:
        return max(exact_matches, key=lambda c: len(c.label))
    name_matches = [c for c in companies if re.search(rf"\b{re.escape(c.name.lower())}\b", q_low)]
    if len(name_matches) == 1:
        return name_matches[0]
    if len(name_matches) > 1:
        return max(name_matches, key=lambda c: fuzz.token_set_ratio(c.label.lower(), q_low))

    # Fuzzy match: require the company's own name (not just "SDE") to match strongly.
    best: CompanyRef | None = None
    best_score = 0.0
    for c in companies:
        name_score = fuzz.partial_ratio(c.name.lower(), q_low)
        if name_score < 82:
            continue
        full_score = fuzz.token_set_ratio(c.label.lower(), q_low)
        score = 0.6 * name_score + 0.4 * full_score
        if score > best_score:
            best_score = score
            best = c
    return best if best_score >= 82 else None


def extract_entities(question: str, companies: list[CompanyRef]) -> ExtractedEntities:
    sids = list(dict.fromkeys(m.upper() for m in _STUDENT_ID.findall(question)))
    codes = list(dict.fromkeys(m.upper() for m in _COURSE_CODE.findall(question)))
    comp = match_company(question, companies)
    top_m = _TOP_N.search(question)
    top_n = int(top_m.group(1)) if top_m else None

    record_kind: str | None = None
    session_type: str | None = None
    if _ATTENDANCE_KW.search(question):
        record_kind = "attendance"
    elif _GRADE_KW.search(question):
        record_kind = "grade"
    elif _CGPA_KW.search(question):
        record_kind = "cgpa"
    elif _BACKLOG_KW.search(question):
        record_kind = "backlogs"
    elif _SCHEDULE_KW.search(question):
        record_kind = "schedule"
        if re.search(r"\bexam\b", question, re.IGNORECASE):
            session_type = "exam"
        elif re.search(r"\blab\b", question, re.IGNORECASE):
            session_type = "lab"
        elif re.search(r"\blecture\b", question, re.IGNORECASE):
            session_type = "lecture"
    elif _SKILLS_LIST_KW.search(question):
        record_kind = "skills"

    return ExtractedEntities(
        student_ids=sids,
        course_codes=codes,
        company_id=comp.company_id if comp else None,
        company_name=comp.label if comp else None,
        top_n=top_n,
        record_kind=record_kind,
        session_type=session_type,
        all_students=bool(_ALL_STUDENTS.search(question)),
    )


def rewrite_followup(question: str, last: ExtractedEntities | None) -> str:
    """Rule-based follow-up rewrite using the previous turn's entities."""
    if last is None:
        return question
    q = question.strip()
    if _FOLLOWUP_PRONOUN.search(q):
        if last.company_name and re.search(r"\b(eligible|skill|match|it|that company|same company)\b", q, re.IGNORECASE):
            q = re.sub(r"\b(that company|same company|it)\b", last.company_name, q, count=1, flags=re.IGNORECASE)
        elif last.course_codes and re.search(r"\b(that course|same course|it)\b", q, re.IGNORECASE):
            q = re.sub(r"\b(that course|same course|it)\b", last.course_codes[0], q, count=1, flags=re.IGNORECASE)
        return q
    if _FOLLOWUP_SHORT.search(q):
        suffix = re.sub(r"^\s*(what about|how about|and for|and in)\s+", "", q, flags=re.IGNORECASE).rstrip("?. ")
        if last.record_kind == "attendance":
            return f"What is my attendance in {suffix}?"
        if last.record_kind == "grade":
            return f"What grade did I get in {suffix}?"
        if last.company_name is not None:
            return f"Am I eligible for {suffix}?"
    return question


class IntentClassifier:
    """Two-stage intent classifier: Stage-1 rules + Stage-2 LogisticRegression on embeddings."""

    def __init__(self, companies: list[CompanyRef], embedder: Embedder | None = None) -> None:
        self.companies = companies
        self._embedder = embedder
        self._clf = None
        self._clf_attempted = False

    def update_companies(self, companies: list[CompanyRef]) -> None:
        self.companies = companies

    def _rule_intent(self, question: str, ent: ExtractedEntities) -> Intent | None:
        if _OUT_OF_SCOPE.search(question):
            return "out_of_scope"

        # Match / rank students (staff placement matching)
        if _MATCH_KW.search(question) and (ent.company_id is not None or "student" in question.lower()
                                          or "candidate" in question.lower()):
            return "match_students"

        # Skill gap
        if _SKILL_GAP_KW.search(question) and (ent.company_id is not None or _PERSONAL_REF.search(question)
                                              or ent.student_ids):
            return "skill_gap"

        # Eligibility (company-related, or mentioning a student ID; scholarship eligibility stays knowledge)
        if _ELIGIBILITY_KW.search(question):
            if "scholarship" in question.lower():
                return "knowledge"
            if ent.company_id is not None or ent.student_ids or _ALL_STUDENTS.search(question) or _PERSONAL_REF.search(question):
                return "eligibility_check"

        # Knowledge strong signals (policies, syllabi, FAQs) win over generic record keywords
        if _KNOWLEDGE_STRONG.search(question):
            # Exception: "When is the CS302 end-semester exam?" is a schedule lookup, not policy
            if ent.record_kind == "schedule" and ent.course_codes and not re.search(
                r"\b(policy|rule|minimum|fee|re-?evaluation|hall ticket|syllabus)\b", question, re.IGNORECASE
            ):
                return "record_lookup"
            return "knowledge"

        # Record lookups (personal, specific student ID, course schedule, or all-students aggregate)
        if ent.record_kind == "schedule" and (ent.course_codes or _PERSONAL_REF.search(question) or ent.student_ids):
            return "record_lookup"
        if ent.record_kind in ("attendance", "grade", "cgpa", "backlogs", "skills") and (
            ent.student_ids or _PERSONAL_REF.search(question) or ent.all_students
        ):
            return "record_lookup"

        if ent.student_ids:
            return "record_lookup"

        return None

    async def _ensure_stage2(self) -> None:
        if self._clf is not None or self._clf_attempted or self._embedder is None:
            return
        self._clf_attempted = True
        try:
            from sklearn.linear_model import LogisticRegression

            texts = [t for t, _ in _STAGE2_PROTOTYPES]
            labels = [lbl for _, lbl in _STAGE2_PROTOTYPES]
            vecs = await self._embedder.embed_queries(texts)
            clf = LogisticRegression(C=2.0, max_iter=500)
            clf.fit(vecs, labels)
            self._clf = clf
        except (EmbedderError, Exception) as exc:  # noqa: BLE001 - Stage 2 degrades to knowledge
            log.warning("stage-2 intent classifier unavailable (%s); defaulting unresolved to knowledge", exc)

    async def classify(self, question: str, last_entities: ExtractedEntities | None = None) -> Classification:
        rewritten = rewrite_followup(question, last_entities)
        ent = extract_entities(rewritten, self.companies)
        hint = "medium" if len(rewritten.split()) > 16 or re.search(r"\b(and|compare|explain)\b", rewritten, re.IGNORECASE) else "low"

        rule = self._rule_intent(rewritten, ent)
        if rule is not None:
            return Classification(rule, ent, "rule", hint, rewritten)

        await self._ensure_stage2()
        if self._clf is not None and self._embedder is not None:
            try:
                vec = await self._embedder.embed_queries([rewritten])
                probs = self._clf.predict_proba(vec)[0]
                best_idx = int(np.argmax(probs))
                label: Intent = self._clf.classes_[best_idx]
                if float(probs[best_idx]) >= 0.45:
                    return Classification(label, ent, "embedding", hint, rewritten)
            except EmbedderError:
                pass

        return Classification("knowledge", ent, "fallback", hint, rewritten)
