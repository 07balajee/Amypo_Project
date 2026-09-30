"""Answer confidence (CLAUDE.md §8). Until a, b, c, d are fitted on the benchmark (M8):

    conf = 0.4 * s_ret + 0.4 * s_sup + 0.2 * s_kept

s_ret  how well retrieval matched: best question<->chunk cosine among the cited chunks; with no
       vector side (BM25-only), the share of question content words found in them
s_sup  mean support of the kept sentences (max of word overlap and cosine vs. what they cite)
s_kept share of the model's sentences that survived verification
"""
from __future__ import annotations

from app.qa.grounding.verify import Verification
from app.qa.retrieval.retriever import Passage
from app.qa.retrieval.text import content_words

W_RET, W_SUP, W_KEPT = 0.4, 0.4, 0.2


def retrieval_strength(question: str, passages: list[Passage]) -> float:
    cosines = [p.cosine for p in passages if p.cosine is not None]
    if cosines:
        return max(0.0, min(1.0, max(cosines)))
    q = set(content_words(question))
    if not q or not passages:
        return 0.0
    return max(len(q & set(content_words(p.text))) / len(q) for p in passages)


def grounded_confidence(question: str, v: Verification) -> float:
    s_ret = retrieval_strength(question, v.cited)
    return round(W_RET * s_ret + W_SUP * v.mean_support + W_KEPT * v.kept_fraction, 4)


def extractive_confidence(question: str, passage: Passage, snippet: str) -> float:
    """Offline extractive answer: no model sentences to verify, so it rests on retrieval strength
    and on how much of the question the extracted text itself covers."""
    q = set(content_words(question))
    coverage = len(q & set(content_words(snippet))) / len(q) if q else 0.0
    return round(0.5 * retrieval_strength(question, [passage]) + 0.5 * coverage, 4)
