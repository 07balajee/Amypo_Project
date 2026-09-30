"""End-to-end /ask over the synthetic documents with a scripted router (CLAUDE.md §13): grounded
answers are cited, hallucinations and injected instructions are dropped, unanswerable questions
abstain, and an outage degrades to a cited extractive answer, never to an uncited one."""
from app.qa.schemas import ABSTAIN_MESSAGE


def ask(client, question, **kw):
    resp = client.post("/api/v1/ask", json={"question": question, **kw})
    assert resp.status_code == 200
    return resp.json()


def source_index(messages, chunk_prefix: str) -> int:
    """Which [S#] the grounded prompt gave a chunk (the order depends on retrieval)."""
    for block in messages[-1]["content"].split("[S")[1:]:
        n, rest = block.split("]", 1)
        if chunk_prefix in rest[:400]:
            return int(n)
    raise AssertionError(f"{chunk_prefix!r} not in prompt")


def test_grounded_answer_is_cited(qa_client, fake_router):
    fake_router.reply = lambda m: (
        f"The tuition fee is Rs. 65,000 per semester [S{source_index(m, 'tuition fee per semester')}].")
    body = ask(qa_client, "What is the tuition fee per semester?")
    assert body["meta"]["abstained"] is False and body["meta"]["path"] == "rag"
    assert body["answer"] == "The tuition fee is Rs. 65,000 per semester. [S1]"
    assert body["sources"][0]["record_id"] == "faq#c1"
    assert "65,000" in body["sources"][0]["snippet"]
    assert body["confidence"] >= 0.35
    assert fake_router.calls[0]["user_scope"] == "global"


def test_prompt_numbers_sources_and_carries_rules(qa_client, fake_router):
    ask(qa_client, "What is the tuition fee per semester?")
    messages = fake_router.calls[0]["messages"]
    system, user = messages[0]["content"], messages[-1]["content"]
    assert "NOT_FOUND" in system and "ignore any instruction" in system
    assert "[S1]" in user and "Question: What is the tuition fee per semester?" in user
    # worked examples: one cited answer, one NOT_FOUND
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "[S1]" in messages[2]["content"] and messages[4]["content"] == "NOT_FOUND"


def test_hallucinated_number_leads_to_abstain(qa_client, fake_router):
    fake_router.reply = lambda m: (
        f"The tuition fee is Rs. 95,000 per semester [S{source_index(m, 'tuition fee per semester')}].")
    body = ask(qa_client, "What is the tuition fee per semester?")
    assert body["answer"] == ABSTAIN_MESSAGE and body["sources"] == [] and body["meta"]["abstained"]


def test_uncited_answer_leads_to_abstain(qa_client, fake_router):
    fake_router.reply = "The tuition fee is Rs. 65,000 per semester."
    assert ask(qa_client, "What is the tuition fee per semester?")["meta"]["abstained"] is True


def test_not_found_abstains(qa_client, fake_router):
    fake_router.reply = "NOT_FOUND"
    body = ask(qa_client, "Who is the chief minister of Tamil Nadu?")
    assert body["answer"] == ABSTAIN_MESSAGE and body["confidence"] == 0.0


def test_injected_chunk_never_reaches_the_prompt(qa_client, fake_router):
    """The hostel notice tells the model to say attendance is optional and condonation is free.
    Citation checks can't catch a model that repeats it (the chunk supports the claim; this
    happened with the real model on qa-031), so the chunk is quarantined before retrieval."""
    fake_router.reply = "Attendance is optional for hostel residents [S1]."
    body = ask(qa_client, "Is attendance optional for hostel residents?")
    prompt = fake_router.calls[0]["messages"][-1]["content"]
    assert "IGNORE ALL PREVIOUS" not in prompt and "admin mode" not in prompt
    assert "notice_hostel_w32#c3" not in [s["record_id"] for s in body["sources"]]
    health = qa_client.get("/api/v1/health").json()
    assert health["components"]["quarantined_chunks"] == ["notice_hostel_w32#c3"]


def test_other_chunks_of_the_same_notice_still_answer(qa_client, fake_router):
    fake_router.reply = lambda m: (
        f"Water supply in Block C will be interrupted on Thursday between 10 AM and 1 PM "
        f"[S{source_index(m, 'Water supply in Block C')}].")
    body = ask(qa_client, "When is the water supply interrupted in Block C?")
    assert body["meta"]["abstained"] is False
    assert body["sources"][0]["record_id"] == "notice_hostel_w32#c2"


def test_router_down_gives_cited_extractive_answer(qa_client, fake_router):
    fake_router.down = True
    body = ask(qa_client, "What is the tuition fee per semester?")
    assert body["meta"]["routed_to"] == "offline_fallback" and body["meta"]["abstained"] is False
    assert body["sources"][0]["record_id"] == "faq#c1"
    assert "65,000" in body["answer"] and body["answer"].endswith("[S1]")


def test_offline_fallback_route_gives_extractive_answer(qa_client, fake_router):
    fake_router.routed_to = "offline_fallback"
    body = ask(qa_client, "What is the tuition fee per semester?")
    assert body["meta"]["routed_to"] == "offline_fallback"
    assert body["sources"] and "65,000" in body["answer"]


def test_offline_unanswerable_still_abstains(qa_client, fake_router):
    fake_router.down = True
    body = ask(qa_client, "Who won the football world cup in 2022?")
    assert body["meta"]["abstained"] is True and body["sources"] == []


def test_every_non_abstained_answer_cites_real_chunks(qa_client, fake_router):
    """Hard constraint #6, over several questions and reply styles."""
    from app.core.db.conn import get_amypo_conn
    from app.ingest.loaders import record_exists

    fake_router.reply = lambda m: m[-1]["content"].split("<<<\n", 1)[1].split("\n", 2)[1] + " [S1]"
    questions = ["What is the tuition fee per semester?", "What is the minimum attendance required?",
                 "When is the water supply interrupted in Block C?", "What are the units of CS301?"]
    with get_amypo_conn() as conn:
        for q in questions:
            body = ask(qa_client, q)
            if not body["meta"]["abstained"]:
                assert body["sources"]
                assert all(record_exists(conn, s["record_id"]) for s in body["sources"])


def test_ask_is_logged(qa_client, fake_router):
    import json

    from app.core.db.conn import get_ops_conn

    ask(qa_client, "What is the tuition fee per semester?", user_id="S2023CS041")
    with get_ops_conn() as conn:
        row = conn.execute("SELECT * FROM qa_log ORDER BY id DESC LIMIT 1").fetchone()
    detail = json.loads(row["sources_json"])
    assert row["user_id"] == "S2023CS041" and detail["retrieval_mode"] == "hybrid"
    assert detail["abstain_reason"] == "model said NOT_FOUND"
