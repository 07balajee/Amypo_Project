"""Edge-case tests for self-identity, RBAC streaming preflight, and RAM<1500 reasoning propagation."""
from __future__ import annotations

import json


def test_self_identity_queries_for_staff_student_and_anon(qa_full_client):
    st_login = qa_full_client.post(
        "/api/v1/auth/login", json={"user_id": "staff_placement", "passcode": "staff123"}
    )
    st_hdr = {"Authorization": f"Bearer {st_login.json()['access_token']}"}

    for q in ("what is my name ?", "i am a staff what is my name ?", "who am i?"):
        res = qa_full_client.post("/api/v1/chat", json={"message": q, "mode": "qa"}, headers=st_hdr)
        assert res.status_code == 200
        body = res.json()
        assert "staff_placement" in body["answer"]
        assert "staff" in body["answer"].lower()
        assert "Please specify a student ID (" not in body["answer"]
        assert body["sources"][0]["record_id"] == "users:staff_placement"

    s_login = qa_full_client.post(
        "/api/v1/auth/login", json={"user_id": "S2023CS041", "passcode": "student123"}
    )
    s_hdr = {"Authorization": f"Bearer {s_login.json()['access_token']}"}
    s_res = qa_full_client.post(
        "/api/v1/chat", json={"message": "what is my name?", "mode": "qa"}, headers=s_hdr
    )
    assert s_res.status_code == 200
    assert "Karthik Khan" in s_res.json()["answer"]
    assert "S2023CS041" in s_res.json()["answer"]
    assert s_res.json()["sources"][0]["record_id"] == "students:S2023CS041"

    # Unauthenticated /ask self-identity asks for login instead of crashing or leaking
    anon = qa_full_client.post("/api/v1/ask", json={"question": "who am i?"})
    assert anon.status_code == 200
    assert "user_id" in anon.json()["answer"]


def test_chat_stream_enforces_rbac_and_ram_squeeze_reasoning(
    qa_full_client, router_client, fake_router
):
    s_login = qa_full_client.post(
        "/api/v1/auth/login", json={"user_id": "S2023CS041", "passcode": "student123"}
    )
    s_hdr = {"Authorization": f"Bearer {s_login.json()['access_token']}"}

    # Student blocked from another student via /chat/stream too
    with qa_full_client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"message": "What is S2023CS042 CGPA?", "mode": "qa"},
        headers=s_hdr,
    ) as resp:
        assert resp.status_code == 200
        evts = [json.loads(ln[5:].strip()) for ln in resp.iter_lines() if ln.startswith("data:")]
    assert evts[-1]["answer"] == "I can only share your own records."

    # Router RAM < 1500 MB triggers visible infeasible reasoning in /route and /chat
    sim = router_client.post(
        "/api/v1/admin/simulate",
        json={"mode": "manual", "ram_available_mb": 896, "bandwidth_kbps": 900, "api_quota_remaining": 100},
    )
    assert sim.status_code == 200

    rr = router_client.post(
        "/api/v1/route",
        json={"request_id": "ram-check-1", "query": "Define operating system."},
    )
    assert rr.status_code == 200
    assert rr.json()["routed_to"] == "cloud_api"
    assert "RAM 896 MB < 1500 MB floor" in rr.json()["reasoning"]

    # Propagates reasoning on QA RAG path too
    def rag_reply(messages):
        return "Attendance below 75% requires condonation [S1]."

    fake_router.reply = rag_reply
    qa_res = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "What happens if my attendance is 70%?", "mode": "qa"},
        headers=s_hdr,
    )
    assert qa_res.status_code == 200
    assert qa_res.json()["reasoning"]
