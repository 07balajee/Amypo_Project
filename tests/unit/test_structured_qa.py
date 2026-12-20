"""M6 tests: intent classification, access control, SQL templates, deterministic placement,
follow-ups, and ADR-2 incremental company addition."""
from __future__ import annotations

import json

from app.core.db.conn import get_amypo_conn
from app.ingest.adapters.synthetic import SyntheticAdapter
from app.ingest.loaders import record_exists
from app.qa.schemas import ABSTAIN_MESSAGE
from app.qa.structured.access import REFUSAL_MESSAGE


def ask(client, question: str, user_id: str | None = None, conversation_id: str | None = None) -> dict:
    body = {"question": question}
    if user_id is not None:
        body["user_id"] = user_id
    if conversation_id is not None:
        body["conversation_id"] = conversation_id
    resp = client.post("/api/v1/ask", json=body)
    assert resp.status_code == 200
    return resp.json()


def test_structured_record_lookups_match_benchmark(qa_full_client):
    benchmarks = SyntheticAdapter().load_benchmarks()["qa_benchmark"]
    records = [b for b in benchmarks if b["type"] == "record" and b["expect"] == "answer"]
    with get_amypo_conn() as conn:
        for item in records:
            resp = ask(qa_full_client, item["question"], user_id=item["user_id"])
            assert resp["meta"]["path"] == "sql", item
            assert resp["meta"]["abstained"] is False, item
            assert resp["confidence"] >= 0.95
            gold = json.loads(item["gold_record_ids_json"])
            returned_ids = {s["record_id"] for s in resp["sources"]}
            assert set(gold) & returned_ids, (item, resp)
            assert all(record_exists(conn, s["record_id"]) for s in resp["sources"])


def test_eligibility_and_edge_cases_match_benchmark(qa_full_client):
    benchmarks = SyntheticAdapter().load_benchmarks()["qa_benchmark"]
    elig = [b for b in benchmarks if b["type"] == "eligibility" and b["expect"] == "answer"]
    with get_amypo_conn() as conn:
        for item in elig:
            resp = ask(qa_full_client, item["question"], user_id=item["user_id"])
            assert resp["meta"]["path"] == "sql", item
            assert resp["meta"]["abstained"] is False, item
            assert resp["confidence"] >= 0.95
            expected_prefix = item["expected_answer"].split(":")[0]
            assert expected_prefix in resp["answer"], (item, resp)
            assert all(record_exists(conn, s["record_id"]) for s in resp["sources"])


def test_skill_gap_matches_benchmark(qa_full_client):
    benchmarks = SyntheticAdapter().load_benchmarks()["qa_benchmark"]
    gaps = [b for b in benchmarks if b["type"] == "skill_gap" and b["expect"] == "answer"]
    with get_amypo_conn() as conn:
        for item in gaps:
            resp = ask(qa_full_client, item["question"], user_id=item["user_id"])
            assert resp["meta"]["path"] == "sql", item
            assert resp["meta"]["abstained"] is False, item
            assert resp["confidence"] >= 0.95
            gold = json.loads(item["gold_record_ids_json"])
            returned = {s["record_id"] for s in resp["sources"]}
            assert set(gold).issubset(returned), (item, resp)
            assert all(record_exists(conn, s["record_id"]) for s in resp["sources"])


def test_access_control_refusals(qa_full_client):
    benchmarks = SyntheticAdapter().load_benchmarks()["qa_benchmark"]
    refusals = [b for b in benchmarks if b["expect"] == "refuse"]
    assert len(refusals) >= 8
    for item in refusals:
        resp = ask(qa_full_client, item["question"], user_id=item["user_id"])
        assert resp["answer"] == REFUSAL_MESSAGE, (item, resp)
        assert resp["sources"] == []


def test_staff_match_students_ranks_and_includes_near_misses(qa_full_client):
    # Student must be refused
    denied = ask(qa_full_client, "Rank top 3 students for Zoho SDE", user_id="S2023CS041")
    assert denied["answer"] == REFUSAL_MESSAGE

    # Staff gets ranked list + weights + near misses with valid record_ids
    resp = ask(qa_full_client, "Rank top 3 students for Zoho SDE", user_id="staff_placement")
    assert resp["meta"]["path"] == "sql" and resp["meta"]["intent"] == "match_students"
    assert "Top 3 of 14 eligible students for Zoho SDE" in resp["answer"]
    assert "Near misses" in resp["answer"]
    with get_amypo_conn() as conn:
        assert all(record_exists(conn, s["record_id"]) for s in resp["sources"])


def test_out_of_scope_abstains(qa_full_client):
    resp = ask(qa_full_client, "Can you write my CS301 assignment for me?", user_id="S2023CS041")
    assert resp["answer"] == ABSTAIN_MESSAGE and resp["meta"]["abstained"] is True


def test_followup_rewrites_company_and_course(qa_full_client):
    cid = "conv-1"
    r1 = ask(qa_full_client, "Am I eligible for Zoho SDE?", user_id="S2023CS003", conversation_id=cid)
    assert "Zoho SDE" in r1["answer"]
    r2 = ask(qa_full_client, "What skills do I need to improve for it?", user_id="S2023CS003", conversation_id=cid)
    assert r2["meta"]["intent"] == "skill_gap" and "Java" in r2["answer"]
    r3 = ask(qa_full_client, "What about TCS Digital?", user_id="S2023CS003", conversation_id=cid)
    assert r3["meta"]["intent"] == "eligibility_check" and "TCS Digital" in r3["answer"]


def test_incremental_company_addition_adr2(qa_full_client):
    jd = (
        "Stripe is hiring Backend Engineer with CTC 18.0 LPA. "
        "Minimum CGPA 7.5, max backlogs 0, minimum attendance 75%. "
        "Required skills: Python, SQL, and Quantum Teleportation."
    )
    # Non-staff forbidden
    forbidden = qa_full_client.post("/api/v1/admin/companies", json={"user_id": "S2023CS041", "jd_text": jd})
    assert forbidden.status_code == 403

    # Staff draft extracts criteria and flags unmapped skill
    draft_resp = qa_full_client.post(
        "/api/v1/admin/companies",
        json={
            "user_id": "staff_placement",
            "name": "Stripe",
            "role": "Backend Engineer",
            "jd_text": jd,
            "confirm": False,
        },
    )
    assert draft_resp.status_code == 200
    body = draft_resp.json()
    assert body["status"] == "draft"
    assert body["draft"]["min_cgpa"] == 7.5 and body["draft"]["max_backlogs"] == 0
    assert body["draft"]["ctc_lpa"] == 18.0

    # Staff confirm upserts company + JD chunks incrementally
    save_resp = qa_full_client.post(
        "/api/v1/admin/companies",
        json={
            "user_id": "staff_placement",
            "company_id": body["company_id"],
            "jd_text": jd,
            "draft": body["draft"],
            "confirm": True,
        },
    )
    assert save_resp.status_code == 200 and save_resp.json()["status"] == "saved"
    assert save_resp.json()["chunks_added"] >= 1

    # Immediately queryable for eligibility without restarting or full reindexing
    elig = ask(qa_full_client, "Am I eligible for Stripe Backend Engineer?", user_id="S2023CS001")
    assert elig["meta"]["path"] == "sql" and "Stripe Backend Engineer" in elig["answer"]


def test_course_and_company_catalog_lookups(qa_full_client):
    with get_amypo_conn() as conn:
        courses_resp = ask(qa_full_client, "list the courses available for this semester", user_id="S2023CS041")
        assert courses_resp["meta"]["path"] == "sql" and courses_resp["meta"]["abstained"] is False
        assert "CS301" in courses_resp["answer"] and "CS308" in courses_resp["answer"]
        assert all(record_exists(conn, s["record_id"]) for s in courses_resp["sources"])

        companies_resp = ask(qa_full_client, "list the companies that are yet to come", user_id="S2023CS041")
        assert companies_resp["meta"]["path"] == "sql" and companies_resp["meta"]["abstained"] is False
        assert "Zoho" in companies_resp["answer"] and "TCS" in companies_resp["answer"]
        assert all(record_exists(conn, s["record_id"]) for s in companies_resp["sources"])

        # Staff phrasing variants: "list the students who can attend Zoho" & "who are eligible for freshworks"
        attend_resp = ask(qa_full_client, "list the students who can attend Zoho", user_id="staff_placement")
        assert attend_resp["meta"]["intent"] == "eligibility_check" and attend_resp["meta"]["path"] == "sql"
        assert "14 students are eligible for Zoho SDE" in attend_resp["answer"]

        fw_resp = ask(qa_full_client, "who are eligible for freshworks", user_id="staff_placement")
        assert fw_resp["meta"]["intent"] == "eligibility_check" and fw_resp["meta"]["path"] == "sql"
        assert "Freshworks Frontend Developer" in fw_resp["answer"]
        assert "Please specify a student ID" not in fw_resp["answer"]
