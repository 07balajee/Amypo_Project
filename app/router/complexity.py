"""Complexity scoring for incoming queries (CLAUDE.md §7).

Hand-built features (no model calls, < 5 ms) -> StandardScaler + LogisticRegression trained on the
adapter's `router_prompts` benchmark, persisted with joblib. The complexity hint, when present, is
blended in as p_final = w * onehot(hint) + (1 - w) * p_model, w = router.complexity.hint_weight.

Features: token count, sentence count, question type (define/what vs explain/how vs
why/compare/design/prove/derive), code presence, math/number density, multi-part markers, requested
length ("in detail", "N words"), and max TF-IDF similarity to known-easy questions (FAQ questions +
past answered queries).

Train / inspect:  python -m app.router.complexity  (writes router.complexity.model_path, prints CV)
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

LABELS = ("low", "medium", "high")

_LOW_TYPE = re.compile(
    r"^\s*(what (is|are|does)|define|definition|who (is|was)|when (is|was)|full form|"
    r"expand|name)\b|\bstand for\b|\bone-line\b|\bfull form\b",
    re.IGNORECASE,
)
_MID_TYPE = re.compile(r"\b(explain|how (does|do|is|can)|describe|list|difference|summari[sz]e)\b",
                       re.IGNORECASE)
_HIGH_TYPE = re.compile(
    r"\b(why|compare|contrast|design|prove|proof|derive|derivation|analy[sz]e|evaluate|"
    r"architecture|trade-?offs?|critically|justify)\b",
    re.IGNORECASE,
)
_CODE = re.compile(
    r"```|\bdef |\bclass \w|[{};]\s*$|\b(write|implement|code)\b.{0,40}\b(program|function|class|"
    r"script|code|queue|api)\b|\b(python|java|c\+\+|javascript|sql query)\b",
    re.IGNORECASE,
)
_MATH = re.compile(r"\b(prove|derive|complexity|recurrence|probability|equation|theorem|integral|"
                   r"matrix|o\([^)]*\))", re.IGNORECASE)
_MULTI = re.compile(r"\band\b|;|\b(also|then|additionally|as well as|cover)\b|(^|\s)\(?[1-9][.)]\s",
                    re.IGNORECASE)
_LONG = re.compile(r"\b(in detail|detailed|elaborate|essay|comprehensive|thorough|step by step|"
                   r"with examples|\d{2,}\s*-?\s*words?)\b", re.IGNORECASE)
_SHORT = re.compile(r"\b(short|brief|briefly|one-line|one line|in one sentence|simple)\b",
                    re.IGNORECASE)
_SENT_END = re.compile(r"[.!?]+(\s|$)")


@dataclass(frozen=True)
class ComplexityResult:
    label: str  # "low" | "medium" | "high"
    prob: float  # confidence in `label`, in [0, 1]
    probs: dict[str, float] = field(default_factory=dict)  # final blended distribution


def easy_reference_questions(adapter: Any) -> list[str]:
    """Known-easy questions: FAQ question lines + previously answered queries."""
    refs: list[str] = []
    try:
        docs = adapter.load_documents()
    except ImportError as exc:  # router image has no PDF/DOCX parsers (they're in the qa extra)
        log.info("FAQ docs unavailable to the complexity model (%s); using past queries", exc)
        docs = []
    for doc in docs:
        if doc.doc_type == "faq":
            for line in doc.text.splitlines():
                line = line.strip().lstrip("#*-0123456789. ").strip()
                if line.endswith("?"):
                    refs.append(line)
    refs.extend(r["query"] for r in adapter.load_past_queries())
    return list(dict.fromkeys(refs))


class ComplexityModel:
    """Feature extractor + fitted classifier. Pickled whole with joblib."""

    feature_names = (
        "log_tokens", "sentences", "type_low", "type_mid", "type_high", "code", "math_words",
        "num_density", "multi_part", "long_req", "short_req", "faq_sim",
    )

    def __init__(self, easy_refs: list[str]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.ref_matrix = self.vectorizer.fit_transform(easy_refs or ["what is"])
        self.clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        )
        self.trained_on = 0

    def features(self, queries: list[str]) -> np.ndarray:
        sims = (self.vectorizer.transform(queries) @ self.ref_matrix.T).max(axis=1).toarray().ravel()
        rows = []
        for q, sim in zip(queries, sims, strict=True):
            tokens = q.split()
            n = max(len(tokens), 1)
            digits_ops = sum(ch.isdigit() or ch in "+-*/^=<>%" for ch in q)
            rows.append([
                math.log1p(len(tokens)),
                max(len(_SENT_END.findall(q)), 1),
                float(bool(_LOW_TYPE.search(q))),
                float(bool(_MID_TYPE.search(q))),
                float(len(_HIGH_TYPE.findall(q))),
                float(bool(_CODE.search(q))),
                float(len(_MATH.findall(q))),
                digits_ops / max(len(q), 1),
                float(len(_MULTI.findall(q))) / math.sqrt(n),
                float(bool(_LONG.search(q))),
                float(bool(_SHORT.search(q))),
                float(sim),
            ])
        return np.asarray(rows, dtype=float)

    def fit(self, queries: list[str], labels: list[str]) -> ComplexityModel:
        self.clf.fit(self.features(queries), labels)
        self.trained_on = len(queries)
        return self

    def predict_proba(self, query: str) -> dict[str, float]:
        p = self.clf.predict_proba(self.features([query]))[0]
        return {str(c): float(v) for c, v in zip(self.clf.classes_, p, strict=True)}


class ComplexityScorer:
    """Runtime wrapper: model (or heuristic fallback) + hint blending."""

    def __init__(self, model: ComplexityModel | None, hint_weight: float) -> None:
        self.model = model
        self.hint_weight = hint_weight

    @property
    def source(self) -> str:
        return "model" if self.model is not None else "heuristic"

    def score(self, query: str, hint: str | None = None) -> ComplexityResult:
        p = self.model.predict_proba(query) if self.model else _heuristic_proba(query)
        if hint in LABELS:
            w = self.hint_weight
            p = {c: w * (1.0 if c == hint else 0.0) + (1 - w) * p.get(c, 0.0) for c in LABELS}
        label = max(LABELS, key=lambda c: p.get(c, 0.0))
        return ComplexityResult(label=label, prob=round(p[label], 4),
                                probs={c: round(p.get(c, 0.0), 4) for c in LABELS})


def _heuristic_proba(query: str) -> dict[str, float]:
    """Used only when no benchmark exists to train on (e.g. a fresh real-data adapter)."""
    n = len(query.split())
    if _HIGH_TYPE.search(query) or _LONG.search(query) or n > 60:
        return {"low": 0.1, "medium": 0.2, "high": 0.7}
    if _LOW_TYPE.search(query) or n <= 12:
        return {"low": 0.7, "medium": 0.2, "high": 0.1}
    return {"low": 0.2, "medium": 0.6, "high": 0.2}


def _training_set(adapter: Any) -> tuple[list[str], list[str], list[str]]:
    rows = adapter.load_benchmarks().get("router_prompts", [])
    queries = [r["query"] for r in rows]
    labels = [r["complexity_label"] for r in rows]
    groups = [r.get("repeat_of") or r["id"] for r in rows]  # keep paraphrases in one CV fold
    return queries, labels, groups


def train(adapter: Any) -> ComplexityModel | None:
    queries, labels, _ = _training_set(adapter)
    if len(set(labels)) < 2:
        return None
    return ComplexityModel(easy_reference_questions(adapter)).fit(queries, labels)


def cross_validate(adapter: Any, folds: int = 5) -> float:
    """Grouped k-fold accuracy (no hint), so repeats/paraphrases never straddle train and test."""
    from sklearn.model_selection import GroupKFold

    queries, labels, groups = _training_set(adapter)
    refs = easy_reference_questions(adapter)
    q, y = np.asarray(queries, dtype=object), np.asarray(labels)
    correct = 0
    for tr, te in GroupKFold(n_splits=folds).split(q, y, groups):
        m = ComplexityModel(refs).fit(list(q[tr]), list(y[tr]))
        correct += sum(max(m.predict_proba(x), key=m.predict_proba(x).get) == t
                       for x, t in zip(q[te], y[te], strict=True))
    return correct / len(queries)


def load_or_train(model_path: str | Path, hint_weight: float, adapter: Any | None = None,
                  save: bool = True) -> ComplexityScorer:
    """Load the persisted model; train (and persist) from the adapter if it's missing or stale."""
    import joblib

    path = Path(model_path)
    if path.exists():
        try:
            return ComplexityScorer(joblib.load(path), hint_weight)
        except Exception as exc:  # noqa: BLE001 - e.g. pickled by another sklearn version
            log.warning("complexity model at %s unusable (%s); retraining", path, exc)
    try:
        if adapter is None:
            from app.ingest.adapters import get_adapter

            adapter = get_adapter()
        model = train(adapter)
    except Exception as exc:  # noqa: BLE001 - a scorer must exist for the router to start
        log.warning("complexity model training failed (%s); using heuristic", exc)
        model = None
    if model is None:
        log.warning("no router_prompts benchmark to train on; complexity uses the heuristic")
    elif save:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, path)
        except OSError as exc:
            log.warning("could not persist complexity model to %s: %s", path, exc)
    return ComplexityScorer(model, hint_weight)


def main() -> None:
    import joblib

    from app.core.config import REPO_ROOT, get_settings
    from app.ingest.adapters import get_adapter

    cfg = get_settings().router.complexity
    adapter = get_adapter()
    print(f"grouped 5-fold accuracy (no hint): {cross_validate(adapter):.3f}")
    model = train(adapter)
    if model is None:
        raise SystemExit("no router_prompts benchmark to train on")
    path = REPO_ROOT / cfg.model_path
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"trained on {model.trained_on} prompts -> {path}")


if __name__ == "__main__":
    main()
