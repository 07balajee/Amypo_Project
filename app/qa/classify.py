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

import json
import logging
import re
import uuid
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
    r"\b(which students|all students|list all students|students who|students with|everyone|"
    r"(count|list|details|number|how many)\s+(of\s+)?(the\s+)?(students?|candidates?|people|folks)|"
    r"placed\s+students?|who\s+(all|are|is)\s+(eligible|qualified|shortlisted|cleared|selected)|"
    r"who\s+(can|could|may|will)\s+(attend|apply|sit|qualify|join)|eligible\s+(students?|candidates?))\b",
    re.IGNORECASE,
)
_PLACEMENT_OUTCOME_KW = re.compile(
    r"\b((got|were)\s+placed|placed\s+students?|placement\s+(results?|records?|count|list|details|stats?)|"
    r"selected\s+students?|job\s+offers?)\b",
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

_ELIGIBILITY_KW = re.compile(
    r"\b(eligible|eligibility|qualif(y|ies|ied)|shortlist(ed)?|"
    r"can\s+(attend|apply|sit|join)|sit\s+for|apply\s+for|allowed\s+to\s+(attend|sit|apply)|"
    r"meet\s+(the\s+)?criteria)\b",
    re.IGNORECASE,
)
_MATCH_KW = re.compile(
    r"\b(top\s+(\d+|students?|candidates?)|rank(ed|ing)?|match(ed|es|ing)?|best\s+candidates?|"
    r"recommend\s+students?|shortlist\s+top)\b",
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
_COURSE_CATALOG_KW = re.compile(
    r"\b((list|show|what(\s+are)?|available|offered|all|my|enrolled)\b.*\b(courses?|subjects?)\b|"
    r"(courses?|subjects?)\b.*\b(available|offered|this semester|enrolled|listed)\b)",
    re.IGNORECASE,
)
_COMPANY_CATALOG_KW = re.compile(
    r"\b((list|show|what(\s+are)?|which|all|upcoming|visiting)\b.*\b(compan(y|ies)|recruiters?|drives?)\b|"
    r"(compan(y|ies)|recruiters?|drives?)\b.*\b(yet to come|coming|visiting|available|listed|hiring|open)\b)",
    re.IGNORECASE,
)
_OPEN_REASONING_CUE = re.compile(
    r"\b(aim|target|suit|fit|fits|recommend\w*|suggest\w*|compare|vs|versus|choose|"
    r"capabilit\w*|profile|strengths?|weakness\w*|ready|readiness|chances?|stand\s+a\s+chance|"
    r"prepare|preparation|road\s*map|study\s+plan|strategy|tips|rounds?|should\s+i|"
    r"if\s+i\s+(improve|learn|upskill|raise|get)|unlock|overall)\b",
    re.IGNORECASE,
)
_COMPANY_ADVISORY_RE = _OPEN_REASONING_CUE
_COMPANY_CRITERIA_KW = re.compile(
    r"\b(criteria|cut-?off|requirements?|required\s+skills?|minimum\s+cgpa|package|ctc|lpa|branches|depts?)\b",
    re.IGNORECASE,
)

_DB_PHRASE_CUE = re.compile(
    r"\b(student|students|folks|candidates|attend|apply|cleared|eligible|marks|grades?|"
    r"attendance|cgpa|backlogs?|criteria|shortlist|skills?|schedule|exam|lab|courses?|compan(y|ies))\b",
    re.IGNORECASE,
)
_FOLLOWUP_PRONOUN = re.compile(r"\b(it|that company|that course|the same|same company|same course)\b", re.IGNORECASE)
_FOLLOWUP_SHORT = re.compile(r"^\s*(what about|how about|and for|and in)\b", re.IGNORECASE)

# Stage-2 prototype phrases for unresolved queries (trained in-memory on Embedder vectors).
_STAGE2_PROTOTYPES: list[tuple[str, Intent]] = [
    ("What is my attendance percentage in a subject?", "record_lookup"),
    ("Show my CGPA, grades, and pending backlogs.", "record_lookup"),
    ("When is my next exam or lab session scheduled?", "record_lookup"),
    ("List all courses available this semester or visiting placement companies.", "record_lookup"),
    ("Am I eligible to sit for this company placement drive?", "eligibility_check"),
    ("Who can attend or apply for this company recruitment drive?", "eligibility_check"),
    ("Which students meet the cutoff criteria for this company?", "eligibility_check"),
    ("Rank the top 5 matching candidates for this placement role.", "match_students"),
    ("Which skills am I missing and what modules should I take?", "skill_gap"),
    ("What skills do I lack to qualify for a software engineer job?", "skill_gap"),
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
    company_ids: list[str] = field(default_factory=list)
    top_n: int | None = None
    record_kind: str | None = None
    session_type: str | None = None
    all_students: bool = False

    def to_dict(self) -> dict:
        return {
            "student_ids": self.student_ids,
            "course_codes": self.course_codes,
            "company_id": self.company_id,
            "company_name": self.company_name,
            "company_ids": self.company_ids,
            "top_n": self.top_n,
            "record_kind": self.record_kind,
            "session_type": self.session_type,
            "all_students": self.all_students,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> ExtractedEntities | None:
        if not data:
            return None
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass(frozen=True)
class Classification:
    intent: Intent
    entities: ExtractedEntities
    stage: str               # "rule" | "embedding" | "fallback"
    complexity_hint: str     # "low" | "medium"
    rewritten_question: str


@dataclass(frozen=True)
class CourseRef:
    code: str
    title: str


_COURSE_ALIASES: dict[str, tuple[str, ...]] = {
    "CS301": ("dbms", "database management", "databases"),
    "CS302": ("operating system", "operating systems"),
    "CS303": ("computer network", "computer networks"),
    "CS304": ("design and analysis of algorithms", "algorithms", "daa"),
    "CS305": ("machine learning",),
    "CS306": ("web technology", "web technologies", "web tech"),
    "CS307": ("python programming", "python"),
    "CS308": ("java programming", "java"),
}


def load_courses(conn: DBConn) -> list[CourseRef]:
    rows = conn.execute("SELECT code, title FROM courses ORDER BY code").fetchall()
    return [CourseRef(r["code"], r["title"]) for r in rows]


def match_course_codes(question: str, courses: list[CourseRef]) -> list[str]:
    q_low = question.lower()
    found: list[str] = []
    for c in courses:
        if c.code.lower() in q_low or c.title.lower() in q_low:
            found.append(c.code)
            continue
        aliases = _COURSE_ALIASES.get(c.code.upper(), ())
        if any(re.search(rf"\b{re.escape(a)}\b", q_low) for a in aliases):
            found.append(c.code)
    return found


def load_companies(conn: DBConn) -> list[CompanyRef]:
    rows = conn.execute("SELECT id, name, role FROM companies ORDER BY id").fetchall()
    return [CompanyRef(r["id"], r["name"], r["role"]) for r in rows]


def match_companies(question: str, companies: list[CompanyRef]) -> list[CompanyRef]:
    """Return all distinct companies matched in `question`, ordered best-first."""
    if not companies:
        return []
    q_low = question.lower()
    matched: list[CompanyRef] = []
    for c in companies:
        if (c.label.lower() in q_low or re.search(rf"\b{re.escape(c.name.lower())}\b", q_low)) and all(
            m.name != c.name or c.label.lower() in q_low for m in matched
        ):
            matched.append(c)
    if matched:
        # If both a brand name and exact role matched for the same company, keep the longest label per company name.
        by_name: dict[str, CompanyRef] = {}
        for c in matched:
            prev = by_name.get(c.name)
            if prev is None or len(c.label) > len(prev.label):
                by_name[c.name] = c
        return sorted(by_name.values(), key=lambda c: len(c.label), reverse=True)

    single = match_company(question, companies)
    return [single] if single is not None else []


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


def extract_entities(
    question: str, companies: list[CompanyRef], courses: list[CourseRef] | None = None,
) -> ExtractedEntities:
    sids = list(dict.fromkeys(m.upper() for m in _STUDENT_ID.findall(question)))
    codes = list(dict.fromkeys(m.upper() for m in _COURSE_CODE.findall(question)))
    if courses:
        for c in match_course_codes(question, courses):
            if c not in codes:
                codes.append(c)
    comp = match_company(question, companies)
    all_comps = match_companies(question, companies)
    top_m = _TOP_N.search(question)
    top_n = int(top_m.group(1)) if top_m else None

    record_kind: str | None = None
    session_type: str | None = None
    is_open = bool(_OPEN_REASONING_CUE.search(question)) or len(all_comps) >= 2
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
    elif _COURSE_CATALOG_KW.search(question) and not is_open and not _KNOWLEDGE_STRONG.search(question):
        record_kind = "courses"
    elif comp is not None and _COMPANY_CRITERIA_KW.search(question) and not is_open and not _KNOWLEDGE_STRONG.search(question):
        record_kind = "company_criteria"
    elif (
        comp is None
        and _COMPANY_CATALOG_KW.search(question)
        and not is_open
        and not _KNOWLEDGE_STRONG.search(question)
    ):
        record_kind = "companies"

    all_stu = bool(_ALL_STUDENTS.search(question))
    if (
        not all_stu
        and not sids
        and comp is not None
        and not _PERSONAL_REF.search(question)
        and _ELIGIBILITY_KW.search(question)
    ):
        all_stu = True

    return ExtractedEntities(
        student_ids=sids,
        course_codes=codes,
        company_id=comp.company_id if comp else None,
        company_name=comp.label if comp else None,
        company_ids=[c.company_id for c in all_comps],
        top_n=top_n,
        record_kind=record_kind,
        session_type=session_type,
        all_students=all_stu,
    )


_FOLLOWUP_CONCEPT = re.compile(
    r"^\s*(why|how|explain more|tell me more|give( me)? an example|what else|elaborate|and\??)\b",
    re.IGNORECASE,
)


def rewrite_followup(question: str, last: ExtractedEntities | None,
                     last_question: str | None = None) -> str:
    """Rule-based follow-up rewrite using the previous turn's entities or topic."""
    q = question.strip()
    if last is not None:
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
    if last_question and len(q.split()) <= 8 and _FOLLOWUP_CONCEPT.search(q):
        return f"{last_question.rstrip('?. ')}: {q}"
    return question


class IntentClassifier:
    """Two-stage intent classifier + optional LLM JSON disambiguation fallback."""

    def __init__(
        self,
        companies: list[CompanyRef],
        embedder: Embedder | None = None,
        courses: list[CourseRef] | None = None,
        router_client=None,
    ) -> None:
        self.companies = companies
        self.courses = courses or []
        self._embedder = embedder
        self._router = router_client
        self._clf = None
        self._clf_attempted = False

    def update_companies(self, companies: list[CompanyRef], courses: list[CourseRef] | None = None) -> None:
        self.companies = companies
        if courses is not None:
            self.courses = courses

    def _rule_intent(self, question: str, ent: ExtractedEntities) -> Intent | None:
        if _OUT_OF_SCOPE.search(question):
            return "out_of_scope"

        # Match / rank students (staff placement matching)
        if _MATCH_KW.search(question) and (ent.company_id is not None or "student" in question.lower()
                                          or "candidate" in question.lower()):
            return "match_students"

        # Multi-company comparisons or open strategic/advisory prompts should not be locked into
        # single-company rigid SQL dumps when no strong academic-policy rule applies.
        if (
            (len(ent.company_ids) >= 2 or _OPEN_REASONING_CUE.search(question))
            and not _KNOWLEDGE_STRONG.search(question)
            and ent.record_kind not in ("attendance", "grade", "cgpa", "backlogs", "skills", "schedule")
        ):
            return None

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

        if ent.record_kind in ("courses", "companies", "company_criteria"):
            return "record_lookup"

        # Record lookups (personal, specific student ID, course schedule, or all-students aggregate)
        if ent.record_kind == "schedule" and (ent.course_codes or _PERSONAL_REF.search(question) or ent.student_ids):
            return "record_lookup"
        if ent.record_kind in ("attendance", "grade", "cgpa", "backlogs", "skills") and (
            ent.student_ids or _PERSONAL_REF.search(question) or ent.all_students
        ):
            return "record_lookup"

        if ent.student_ids or ent.all_students or _PLACEMENT_OUTCOME_KW.search(question):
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

    async def _llm_interpret(self, question: str, ent: ExtractedEntities) -> tuple[Intent, ExtractedEntities] | None:
        """Ask the router LLM to disambiguate tricky phrasings into strict JSON (never writes SQL)."""
        router = self._router() if callable(self._router) else self._router
        if router is None:
            return None
        comp_names = ", ".join(c.label for c in self.companies[:15])
        course_list = ", ".join(f"{c.code} ({c.title})" for c in self.courses[:12])
        prompt = (
            "Classify the college query into JSON ONLY with keys: "
            "intent (one of: record_lookup, eligibility_check, match_students, skill_gap, knowledge, out_of_scope), "
            "record_kind (null or one of: attendance, grade, cgpa, backlogs, schedule, skills, courses, companies, company_criteria), "
            "company_name (exact from list or null), course_code (exact code or null), all_students (boolean).\n"
            f"Companies: {comp_names or 'none'}\nCourses: {course_list or 'none'}\nQuestion: {question}"
        )
        try:
            rr = await router.route(
                f"cls-{uuid.uuid4().hex[:8]}",
                question,
                [{"role": "system", "content": "Output valid compact JSON only."}, {"role": "user", "content": prompt}],
                256,
                user_scope="global",
                complexity_hint="low",
            )
            raw = (rr.response or "").strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                return None
            parsed = json.loads(m.group(0))
            intent = parsed.get("intent")
            if intent not in ("record_lookup", "eligibility_check", "match_students", "skill_gap", "knowledge", "out_of_scope"):
                return None
            new_ent = ExtractedEntities(**ent.to_dict())
            rk = parsed.get("record_kind")
            if rk in ("attendance", "grade", "cgpa", "backlogs", "schedule", "skills", "courses", "companies", "company_criteria"):
                new_ent.record_kind = new_ent.record_kind or rk
            if isinstance(parsed.get("all_students"), bool) and parsed["all_students"]:
                new_ent.all_students = True
            cname = parsed.get("company_name")
            if isinstance(cname, str) and cname and not new_ent.company_id:
                comp = match_company(cname, self.companies)
                if comp is not None and fuzz.partial_ratio(comp.name.lower(), question.lower()) >= 75:
                    new_ent.company_id = comp.company_id
                    new_ent.company_name = comp.label
            ccode = parsed.get("course_code")
            if isinstance(ccode, str) and re.fullmatch(r"[A-Za-z]{2,4}\d{3}", ccode.strip()):
                up = ccode.strip().upper()
                if up not in new_ent.course_codes:
                    new_ent.course_codes.append(up)
            return intent, new_ent
        except Exception:  # noqa: BLE001 - optional disambiguator must never break routing
            return None

    async def classify(self, question: str, last_entities: ExtractedEntities | None = None,
                       last_question: str | None = None) -> Classification:
        rewritten = rewrite_followup(question, last_entities, last_question=last_question)
        ent = extract_entities(rewritten, self.companies, self.courses)
        hint = "medium" if len(rewritten.split()) > 16 or re.search(r"\b(and|compare|explain)\b", rewritten, re.IGNORECASE) else "low"

        rule = self._rule_intent(rewritten, ent)
        if rule is not None:
            return Classification(rule, ent, "rule", hint, rewritten)

        await self._ensure_stage2()
        best_label: Intent | None = None
        best_prob = 0.0
        if self._clf is not None and self._embedder is not None:
            try:
                vec = await self._embedder.embed_queries([rewritten])
                probs = self._clf.predict_proba(vec)[0]
                best_idx = int(np.argmax(probs))
                best_label = self._clf.classes_[best_idx]
                best_prob = float(probs[best_idx])
            except EmbedderError:
                best_label = None

        if best_label is not None and best_prob >= 0.72:
            return Classification(best_label, ent, "embedding", hint, rewritten)

        has_db_cue = bool(
            ent.company_id or ent.course_codes or ent.all_students or ent.student_ids
            or _DB_PHRASE_CUE.search(rewritten)
        )
        if has_db_cue:
            llm_res = await self._llm_interpret(rewritten, ent)
            if llm_res is not None:
                llm_intent, llm_ent = llm_res
                return Classification(llm_intent, llm_ent, "llm", hint, rewritten)

        if best_label is not None and best_prob >= 0.45:
            return Classification(best_label, ent, "embedding", hint, rewritten)

        return Classification("knowledge", ent, "fallback", hint, rewritten)
