"""Verifier: sentence/citation parsing, the three checks, renumbering; RRF; BM25; confidence."""
import asyncio

import pytest

from app.core.embed import HashEmbedder
from app.qa.grounding.confidence import grounded_confidence, retrieval_strength
from app.qa.grounding.verify import best_snippet, split_sentences, verify
from app.qa.retrieval.bm25 import BM25Index
from app.qa.retrieval.fuse import rrf
from app.qa.retrieval.retriever import Passage

FEE = ("Frequently Asked Questions > Fees > How much is the tuition fee per semester?\n"
       "The tuition fee for B.E./B.Tech programmes is Rs. 65,000 per semester.")
ATT = ("Attendance Policy > Minimum attendance\nStudents need 75% attendance in each course to write "
       "the end-semester exam. Condonation is possible between 65% and 75% with a fee of Rs. 500.")


def passage(cid: str, text: str, cosine: float | None = None) -> Passage:
    return Passage(cid, cid.split("#")[0], cid, text, len(text.split()), 0.03, 1, 1, cosine)


P = [passage("faq#c1", FEE), passage("policy_attendance#c1", ATT)]


def run(answer, passages=P, embedder=None):
    return asyncio.run(verify(answer, passages, embedder, support_cosine=0.55, overlap_min=0.6))


# ------------------------------------------------------------------ parsing

@pytest.mark.parametrize("answer, expected", [
    ("Fee is Rs. 65,000 [S1].", [("Fee is Rs. 65,000.", [1])]),
    ("Fee is Rs. 65,000. [S1]", [("Fee is Rs. 65,000.", [1])]),
    ("A holds [S1]. B holds [S2].", [("A holds.", [1]), ("B holds.", [2])]),
    ("Both apply [S1][S2].", [("Both apply.", [1, 2])]),
    ("Both apply [S1, S2].", [("Both apply.", [1, 2])]),
    ("Uncited first. Cited second [S1].", [("Uncited first.", []), ("Cited second.", [1])]),
    ("Cited [S1]. Trailing uncited.", [("Cited.", [1]), ("Trailing uncited.", [])]),
])
def test_split_sentences(answer, expected):
    got = [(s.replace("  ", " "), c) for s, c in split_sentences(answer)]
    assert [(s.replace(" .", "."), c) for s, c in got] == expected


# ------------------------------------------------------------------ checks

def test_supported_sentence_is_kept():
    v = run("The tuition fee is Rs. 65,000 per semester [S1].")
    assert [s.kept for s in v.sentences] == [True]
    assert v.answer == "The tuition fee is Rs. 65,000 per semester. [S1]"
    assert [p.chunk_id for p in v.cited] == ["faq#c1"]


def test_wrong_number_is_dropped():
    v = run("The tuition fee is Rs. 75,000 per semester [S1].")
    assert not v.kept and "75000" in v.sentences[0].reason


def test_uncited_and_missing_source_are_dropped():
    v = run("The tuition fee is Rs. 65,000 per semester. Attendance needs 75% [S9].")
    assert [s.reason for s in v.sentences] == ["no citation", "cites missing source [9]"]


def test_unsupported_claim_is_dropped():
    v = run("The chief minister of Tamil Nadu leads the state government [S1].")
    assert not v.kept and v.sentences[0].reason.startswith("unsupported")


def test_not_found_variants():
    for answer in ("NOT_FOUND", "not found", "NOT_FOUND."):
        assert run(answer).not_found


def test_citations_renumbered_in_answer_order():
    v = run("Condonation costs Rs. 500 [S2]. The tuition fee is Rs. 65,000 per semester [S1].")
    assert v.answer == ("Condonation costs Rs. 500. [S1] The tuition fee is Rs. 65,000 per semester. [S2]")
    assert [p.chunk_id for p in v.cited] == ["policy_attendance#c1", "faq#c1"]
    assert [s.final_cites for s in v.kept] == [[1], [2]]


def test_partial_answer_keeps_only_supported_sentences():
    v = run("Students need 75% attendance in each course [S2]. Hostel residents are exempt [S2].")
    assert [s.kept for s in v.sentences] == [True, False]
    assert v.kept_fraction == 0.5


def test_cosine_path_runs_with_an_embedder():
    v = run("The tuition fee is Rs. 65,000 per semester [S1].", embedder=HashEmbedder())
    assert v.kept and v.kept[0].support > 0.6


def test_best_snippet_picks_matching_part_within_200_chars():
    long = "Intro line. " * 30 + "The condonation fee is Rs. 500 per course. " + "Filler text here. " * 30
    snip = best_snippet(long, ["condonation fee Rs. 500"])
    assert "condonation fee is Rs. 500" in snip and len(snip) <= 200


# ------------------------------------------------------------------ retrieval pieces

def test_rrf_combines_rankings():
    fused = rrf([["a", "b", "c"], ["b", "d"]], k=60)
    assert fused[0][0] == "b"                       # in both lists
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert {d for d, _ in fused} == {"a", "b", "c", "d"}


def test_bm25_ranks_matching_chunk_first_and_skips_non_matches():
    idx = BM25Index(["faq#c1", "policy_attendance#c1", "other"], [FEE, ATT, "Library opens at 8 AM."])
    hits = idx.search("How much is the tuition fee?", 5)
    assert hits[0][0] == "faq#c1"
    assert "other" not in {h for h, _ in hits}
    assert idx.search("the what is", 5) == []       # stopwords only


def test_confidence_formula_and_retrieval_strength():
    v = run("The tuition fee is Rs. 65,000 per semester [S1].")
    q = "What is the tuition fee per semester?"
    assert retrieval_strength(q, [passage("faq#c1", FEE, cosine=0.8)]) == 0.8
    assert retrieval_strength(q, v.cited) == 1.0     # BM25-only: all question words present
    conf = grounded_confidence(q, v)
    assert conf == pytest.approx(0.4 * 1.0 + 0.4 * v.mean_support + 0.2 * 1.0, abs=1e-4)
