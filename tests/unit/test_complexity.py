"""Complexity scorer: features, hint blending, persistence, fallback, latency and benchmark accuracy."""
import time

import pytest

from app.ingest.adapters.base import SourceDocument
from app.router import complexity as cx

PROMPTS = [
    ("Define a router.", "low"), ("What is a primary key?", "low"), ("What does SQL stand for?", "low"),
    ("Define a compiler.", "low"), ("What is RAM?", "low"), ("Who invented Linux?", "low"),
    ("Explain how round robin scheduling works.", "medium"),
    ("Explain how TCP handshakes work with an example.", "medium"),
    ("Compare Java and Python.", "medium"), ("Describe how indexing speeds up queries.", "medium"),
    ("List the advantages and disadvantages of cloud hosting.", "medium"),
    ("How does a hash map handle collisions?", "medium"),
    (("Design a placement portal. Cover the data model, API endpoints, scaling and failure handling "
      "in detail."), "high"),
    ("Prove that Dijkstra's algorithm is correct for graphs with non-negative edge weights.", "high"),
    ("Write a detailed 1000-word essay on privacy risks of student data, with examples.", "high"),
    (("Write a multithreaded Java program that implements a bounded queue, and explain how it avoids "
      "deadlocks."), "high"),
    ("Derive the time complexity of merge sort from its recurrence and compare it with quicksort.", "high"),
]


class FakeAdapter:
    def __init__(self, prompts=PROMPTS):
        self.prompts = prompts

    def load_documents(self):
        return [SourceDocument("faq", "FAQ", "faq", "faq.md",
                               "# FAQ\n### How much is the tuition fee?\nRs. 65,000.\n### When is the fee due?\nJuly.")]

    def load_past_queries(self):
        return [{"query": "how much is the tuition fee per semester"}]

    def load_benchmarks(self):
        return {"router_prompts": [{"id": f"p{i}", "query": q, "complexity_label": y, "repeat_of": None}
                                   for i, (q, y) in enumerate(self.prompts)]}


@pytest.fixture(scope="module")
def scorer():
    return cx.ComplexityScorer(cx.train(FakeAdapter()), hint_weight=0.6)


def test_easy_refs_come_from_faq_questions_and_past_queries():
    refs = cx.easy_reference_questions(FakeAdapter())
    assert refs == ["How much is the tuition fee?", "When is the fee due?",
                    "how much is the tuition fee per semester"]


def test_easy_refs_survive_missing_document_parsers():
    class NoParsers(FakeAdapter):
        def load_documents(self):
            raise ImportError("pdfplumber")

    assert cx.easy_reference_questions(NoParsers()) == ["how much is the tuition fee per semester"]


def test_features_capture_the_signals(scorer):
    names = cx.ComplexityModel.feature_names
    f = dict(zip(names, scorer.model.features(["Write a Python function, in detail, and also test it."])[0],
                 strict=True))
    assert f["code"] == 1 and f["long_req"] == 1 and f["multi_part"] > 0 and f["type_low"] == 0
    f = dict(zip(names, scorer.model.features(["How much is the tuition fee?"])[0], strict=True))
    assert f["faq_sim"] > 0.99
    f = dict(zip(names, scorer.model.features(["Solve 3x + 4 = 19 and derive x."])[0], strict=True))
    assert f["num_density"] > 0.1 and f["math_words"] >= 1


@pytest.mark.parametrize("query, label", [
    ("Define a tuple.", "low"),
    ("Explain how virtual memory works.", "medium"),
    ("Design a distributed cache. Cover consistency, eviction, scaling and failure handling in detail.",
     "high"),
])
def test_model_labels_unseen_queries(scorer, query, label):
    assert scorer.score(query).label == label


def test_probabilities_are_a_distribution(scorer):
    r = scorer.score("Explain how virtual memory works.")
    assert set(r.probs) == {"low", "medium", "high"}
    assert sum(r.probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert r.prob == r.probs[r.label]


def test_hint_blend_follows_the_formula(scorer):
    q = "Define a tuple."
    p = scorer.score(q).probs
    r = scorer.score(q, hint="high")
    assert r.probs["high"] == pytest.approx(0.6 + 0.4 * p["high"], abs=1e-3)
    assert r.probs["low"] == pytest.approx(0.4 * p["low"], abs=1e-3)
    assert r.label == "high"  # at w = 0.6 the hint always wins


def test_low_hint_weight_lets_the_model_overrule_a_wrong_hint(scorer):
    weak = cx.ComplexityScorer(scorer.model, hint_weight=0.3)
    assert weak.score("Define a tuple.", hint="high").label == "low"


def test_unknown_hint_is_ignored(scorer):
    assert scorer.score("Define a tuple.", hint="extreme") == scorer.score("Define a tuple.")


def test_scoring_is_fast(scorer):
    scorer.score("warm up")
    start = time.perf_counter()
    for q, _ in PROMPTS:
        scorer.score(q)
    assert (time.perf_counter() - start) / len(PROMPTS) < 0.005  # < 5 ms per query (§7)


def test_load_or_train_persists_then_reloads(tmp_path):
    path = tmp_path / "m" / "complexity.joblib"
    first = cx.load_or_train(path, 0.6, FakeAdapter())
    assert first.source == "model" and path.exists()
    second = cx.load_or_train(path, 0.6, adapter=None)  # loads; never touches an adapter
    assert second.score("Define a tuple.") == first.score("Define a tuple.")


def test_corrupt_artifact_is_retrained(tmp_path):
    path = tmp_path / "complexity.joblib"
    path.write_bytes(b"not a pickle")
    assert cx.load_or_train(path, 0.6, FakeAdapter()).source == "model"


def test_no_benchmark_falls_back_to_heuristic(tmp_path):
    s = cx.load_or_train(tmp_path / "x.joblib", 0.6, FakeAdapter(prompts=[]))
    assert s.source == "heuristic" and not (tmp_path / "x.joblib").exists()
    assert s.score("Define a tuple.").label == "low"
    assert s.score("Prove the halting problem is undecidable.").label == "high"


def test_benchmark_grouped_cv_accuracy():
    from app.ingest.adapters import get_adapter

    # Synthetic prompts are templated, so this mostly guards against regressions; real accuracy is
    # measured by the router eval (M8). The old keyword heuristic scored 0.635 here.
    assert cx.cross_validate(get_adapter()) >= 0.85
