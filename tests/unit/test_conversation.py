"""Tests for bounded multi-turn conversation memory, rolling summaries, and PDF section chunking."""
from __future__ import annotations

from pathlib import Path

from app.core.conversation import ConversationStore
from app.ingest.chunker import chunk_text
from app.ingest.parsers.pdf import parse as parse_pdf


def test_conversation_store_sliding_window_and_rolling_summary(isolated_settings):
    store = ConversationStore(max_recent_turns=2, max_history_tokens=80, max_summary_chars=400)
    cid = "thread-1"

    # Turn 1: initial small concept
    assert store.build_router_messages(cid, "What is a Thread in Java?") is None
    store.append_turn(cid, "What is a Thread in Java?", "A Thread is an independent path of execution.")

    # Add 5 deeper follow-ups so older turns roll into the compressed summary
    for i in range(2, 7):
        store.append_turn(
            cid,
            f"Follow-up {i}: explain synchronization detail {i} with extra context words here.",
            f"Answer {i}: synchronization uses monitor locks to coordinate shared state safely.",
        )

    # New ConversationStore instance reads persisted state from DB
    reloaded = ConversationStore(max_recent_turns=2, max_history_tokens=80, max_summary_chars=400)
    msgs = reloaded.build_router_messages(cid, "How do I avoid deadlock?")
    assert msgs is not None
    assert msgs[0]["role"] == "system" and "What is a Thread in Java?" in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": "How do I avoid deadlock?"}
    assert len(msgs) <= 6  # bounded summary + up to 2 recent pairs + current prompt
    assert len(reloaded.load(cid).summary) <= 400


def test_router_conversation_id_injects_history_and_skips_dry_run(router_client):
    cid = "conv-router-1"
    r1 = router_client.post("/api/v1/route", json={
        "request_id": "c-1",
        "query": "What is a primary key?",
        "conversation_id": cid,
    })
    assert r1.status_code == 200

    # dry_run should not record a turn
    r_dry = router_client.post("/api/v1/route", json={
        "request_id": "c-dry",
        "query": "Explain why",
        "conversation_id": cid,
        "dry_run": True,
    })
    assert r_dry.status_code == 200

    r2 = router_client.post("/api/v1/route", json={
        "request_id": "c-2",
        "query": "Give a short example.",
        "conversation_id": cid,
    })
    assert r2.status_code == 200
    rec = router_client.app.state.conversations.load(cid)
    assert len(rec.turns) == 4  # only c-1 and c-2 recorded, not c-dry


def test_qa_conceptual_followup_and_persistence(qa_full_client, fake_router):
    cid = "conv-qa-1"
    fake_router.reply = lambda m: (
        "The tuition fee is Rs. 65,000 per semester [S1]."
        if "tuition" in m[-1]["content"].lower()
        else "NOT_FOUND"
    )
    r1 = qa_full_client.post("/api/v1/ask", json={
        "question": "What is the tuition fee per semester?",
        "user_id": "S2023CS041",
        "conversation_id": cid,
    })
    assert r1.status_code == 200

    # Short conceptual follow-up gets rewritten with previous question context
    r2 = qa_full_client.post("/api/v1/ask", json={
        "question": "Tell me more",
        "user_id": "S2023CS041",
        "conversation_id": cid,
    })
    assert r2.status_code == 200
    assert "What is the tuition fee per semester" in fake_router.calls[-1]["query"]


def test_pdf_parser_preserves_unit_headings_for_chunking():
    text = parse_pdf(Path("data/synthetic/docs/syllabus_cs308.pdf"))
    assert "# CS308 Java Programming - Syllabus" in text
    assert "## Unit 4: Concurrency" in text
    chunks = chunk_text("syllabus_cs308", text)
    assert len(chunks) >= 5
    assert any("Unit 4: Concurrency" in c.text and "CompletableFuture" in c.text for c in chunks)


def test_request_validation_and_control_char_sanitization(router_client, qa_full_client):
    assert router_client.post("/api/v1/route", json={"request_id": "e1", "query": "   "}).status_code == 422
    assert router_client.post("/api/v1/route", json={"request_id": "e2", "query": "hi", "max_tokens": 0}).status_code == 422
    assert router_client.post("/api/v1/route", json={"request_id": "e3", "query": "a" * 12001}).status_code == 422
    r_ctrl = router_client.post("/api/v1/route", json={"request_id": "e4", "query": "What is Java?\x00"})
    assert r_ctrl.status_code == 200

    assert qa_full_client.post("/api/v1/ask", json={"question": "   ", "user_id": "S2023CS041"}).status_code == 422
    r_q = qa_full_client.post("/api/v1/ask", json={"question": "List the top students matched for TCS\x00", "user_id": "S2023CS041"})
    assert r_q.status_code == 200
    assert r_q.json()["meta"]["intent"] == "match_students"


def test_concurrent_same_conversation_id_preserves_all_turns(router_client):
    import asyncio

    async def fire():
        cid = "race-check-1"
        async def call_one(i: int):
            return router_client.post("/api/v1/route", json={
                "request_id": f"race-{i}",
                "query": f"Concept question {i}",
                "conversation_id": cid,
            })

        return await asyncio.gather(*(call_one(i) for i in range(4)))

    resps = asyncio.run(fire())
    assert all(r.status_code == 200 for r in resps)
    rec = router_client.app.state.conversations.load("race-check-1")
    assert len(rec.turns) == 8
