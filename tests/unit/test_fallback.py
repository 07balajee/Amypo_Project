"""Retrieval-backed offline fallback: FAQ / past_queries hit with citation vs. safe miss."""
from app.ingest.adapters.synthetic import SyntheticAdapter
from app.router.fallback import OfflineFallback


def test_fallback_answers_faq_and_paraphrase_with_citation():
    fb = OfflineFallback.from_adapter(SyntheticAdapter())
    assert len(fb) > 0
    hit = fb.lookup("How much is the tuition fee per semester?")
    assert hit is not None
    assert "65,000" in hit.answer
    assert hit.record_id.startswith("faq#")
    assert f"[{hit.record_id}]" in hit.formatted()


def test_fallback_rejects_unrelated_cs_prompts():
    fb = OfflineFallback.from_adapter(SyntheticAdapter())
    for q in (
        "What is a primary key?",
        "Define a process.",
        "What is a process?",
        "Define a tuple.",
        "Design a distributed cache.",
    ):
        assert fb.lookup(q) is None, f"unexpected false hit for {q!r}"
