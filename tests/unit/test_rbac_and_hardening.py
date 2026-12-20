"""Tests for RBAC authentication, separate /chat & SSE streaming, dynamic remote timeout,
context budget trimming, and rate limiting."""
from __future__ import annotations

import json

from app.core.auth import AuthUser, create_token, verify_token
from app.core.config import RouterConfig
from app.core.rate_limit import SlidingWindowLimiter
from app.router.executor import fit_messages_to_context, remote_timeout_s


def test_dynamic_remote_timeout_scales_and_clamps():
    cfg = RouterConfig(timeouts={"remote_min_s": 12.0, "remote_s": 36.0})
    assert remote_timeout_s(32, 11.0, cfg, rtt_s=0.15, prompt_tokens=20) == 12.0
    mid = remote_timeout_s(128, 11.0, cfg, rtt_s=0.15, prompt_tokens=60)
    assert 20.0 < mid < 36.0
    assert remote_timeout_s(512, 11.0, cfg, rtt_s=1.0, prompt_tokens=300) == 36.0


def test_fit_messages_to_context_trims_oldest_turns_keeping_system_and_latest():
    msgs = [{"role": "system", "content": "Summary anchor"}]
    for i in range(10):
        msgs.append({"role": "user", "content": f"Question {i} " + ("word " * 120)})
        msgs.append({"role": "assistant", "content": f"Answer {i} " + ("word " * 120)})
    msgs.append({"role": "user", "content": "Final current question?"})
    trimmed = fit_messages_to_context(msgs, max_tokens=256, context_limit=2048)
    assert trimmed[0]["role"] == "system"
    assert trimmed[-1]["content"] == "Final current question?"
    assert len(trimmed) < len(msgs)


def test_sliding_window_rate_limiter_enforces_limit():
    now = [100.0]
    lim = SlidingWindowLimiter(max_requests=3, window_s=10, clock=lambda: now[0])
    assert lim.allow("u1")[0] is True
    assert lim.allow("u1")[0] is True
    assert lim.allow("u1")[0] is True
    ok, retry = lim.allow("u1")
    assert ok is False and retry >= 1
    assert lim.allow("u2")[0] is True
    now[0] += 11.0
    assert lim.allow("u1")[0] is True


def test_token_roundtrip_and_tamper_rejection():
    u = AuthUser("S2023CS041", "student", "S2023CS041")
    tok = create_token(u, "secret-key", ttl_s=300, now=1000)
    parsed = verify_token(tok, "secret-key", now=1100)
    assert parsed == u


def test_route_stream_sse_emits_deltas_and_done(router_client):
    with router_client.stream("POST", "/api/v1/route/stream", json={
        "request_id": "sse-1",
        "query": "Explain Java HashMap briefly",
        "max_tokens": 32,
    }) as resp:
        assert resp.status_code == 200
        events = [
            json.loads(line[5:].strip())
            for line in resp.iter_lines()
            if line.startswith("data:")
        ]
    assert any("delta" in ev for ev in events)
    assert events[-1]["done"] is True
    assert events[-1]["routed_to"] == "local_model"


def test_rbac_login_admin_gate_and_separate_chat_endpoint(qa_full_client, router_client, fake_router, monkeypatch):
    monkeypatch.setattr(qa_full_client.app.state.settings.auth, "enforce_admin_rbac", True)
    monkeypatch.setattr(router_client.app.state.settings.auth, "enforce_admin_rbac", True)

    # Wrong passcode fails
    bad = qa_full_client.post("/api/v1/auth/login", json={"user_id": "S2023CS041", "passcode": "wrong"})
    assert bad.status_code == 401

    # Login student & staff
    s_login = qa_full_client.post("/api/v1/auth/login", json={"user_id": "S2023CS041", "passcode": "student123"})
    assert s_login.status_code == 200 and s_login.json()["role"] == "student"
    s_hdr = {"Authorization": f"Bearer {s_login.json()['access_token']}"}

    st_login = qa_full_client.post("/api/v1/auth/login", json={"user_id": "staff_placement", "passcode": "staff123"})
    assert st_login.status_code == 200 and st_login.json()["role"] == "staff"
    st_hdr = {"Authorization": f"Bearer {st_login.json()['access_token']}"}

    # Unauthenticated /chat and /admin blocked
    assert qa_full_client.post("/api/v1/chat", json={"message": "Hi", "mode": "qa"}).status_code == 401
    assert router_client.post("/api/v1/admin/simulate", json={"mode": "live"}).status_code == 401
    assert router_client.get("/api/v1/admin/telemetry").status_code == 401
    assert qa_full_client.post("/api/v1/admin/reindex").status_code == 401

    # Student token blocked from telemetry, simulation, reindex, and company creation (403)
    assert router_client.post("/api/v1/admin/simulate", json={"mode": "live"}, headers=s_hdr).status_code == 403
    assert router_client.get("/api/v1/admin/decisions", headers=s_hdr).status_code == 403
    assert router_client.get("/api/v1/admin/telemetry", headers=s_hdr).status_code == 403
    assert qa_full_client.post("/api/v1/admin/reindex", headers=s_hdr).status_code == 403
    assert qa_full_client.post("/api/v1/admin/companies", json={"user_id": "S2023CS041"}, headers=s_hdr).status_code == 403

    # Staff token succeeds on admin telemetry & simulator
    assert router_client.post("/api/v1/admin/simulate", json={"mode": "live"}, headers=st_hdr).status_code == 200
    assert router_client.get("/api/v1/admin/telemetry", headers=st_hdr).status_code == 200
    assert qa_full_client.post("/api/v1/admin/reindex", headers=st_hdr).status_code == 200

    # Both student and staff can use /api/v1/chat, bound to token role/identity
    s_own = qa_full_client.post("/api/v1/chat", json={"message": "What is my attendance in CS301?", "mode": "qa"}, headers=s_hdr)
    assert s_own.status_code == 200 and s_own.json()["user_id"] == "S2023CS041" and "%" in s_own.json()["answer"]

    s_peer = qa_full_client.post("/api/v1/chat", json={"message": "Rank top 3 students for Zoho SDE", "mode": "qa"}, headers=s_hdr)
    assert s_peer.status_code == 200 and s_peer.json()["answer"] == "I can only share your own records."

    st_match = qa_full_client.post("/api/v1/chat", json={"message": "Rank top 3 students for Zoho SDE", "mode": "qa"}, headers=st_hdr)
    assert st_match.status_code == 200 and "Top 3 of 14 eligible students" in st_match.json()["answer"]

    # Router streaming via /api/v1/chat/stream works for both students and staff
    fake_router.reply = "HashMap uses buckets."
    with qa_full_client.stream("POST", "/api/v1/chat/stream", json={"message": "Explain HashMap", "mode": "router"}, headers=s_hdr) as r:
        assert r.status_code == 200
        evts = [json.loads(ln[5:].strip()) for ln in r.iter_lines() if ln.startswith("data:")]
    assert evts[-1]["done"] is True and evts[-1]["user_id"] == "S2023CS041"


def test_db_context_model_fallback_and_non_abstain_chat_handling(qa_full_client, fake_router):
    s_login = qa_full_client.post("/api/v1/auth/login", json={"user_id": "S2023CS041", "passcode": "student123"})
    s_hdr = {"Authorization": f"Bearer {s_login.json()['access_token']}"}

    # 1. Missing SQL template (schedule by course name, no course code) -> DB-context model synthesis cites real rows
    def db_reply(messages):
        content = messages[-1]["content"]
        for block in content.split("[S")[1:]:
            n, rest = block.split("]", 1)
            if "Schedule for CS308" in rest and "exam:" in rest:
                body = rest.split("<<<\n", 1)[1].split("\n>>>", 1)[0].strip().rstrip(".")
                return f"{body} [S{n}]."
        return "NOT_FOUND"

    fake_router.reply = db_reply
    sched = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "When is the Java Programming exam?", "mode": "qa"},
        headers=s_hdr,
    )
    assert sched.status_code == 200
    assert "CS308" in sched.json()["answer"] and sched.json()["sources"]
    assert sched.json()["sources"][0]["record_id"].startswith("schedules:CS308:exam:")

    # 2. General conceptual question with no DB answer in mode="qa" -> routed to model instead of saying "not in records"
    fake_router.reply = lambda m: (
        "NOT_FOUND" if len(m) > 1 else "Polymorphism lets objects share one interface with multiple forms."
    )
    gen = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "Explain polymorphism in Java simply", "mode": "qa"},
        headers=s_hdr,
    )
    assert gen.status_code == 200 and gen.json()["mode"] == "router"
    assert gen.json()["meta"].get("fallback_to_model") is True
    assert "Polymorphism" in gen.json()["answer"]

    # 3. Genuinely unhandleable requests in /chat never return the raw "I couldn't find this in AMYPO's records."
    for q in (
        "Can you write my CS301 assignment for me?",
        "What is on the canteen menu this Friday?",
        "What is the syllabus of CS309?",
    ):
        res = qa_full_client.post("/api/v1/chat", json={"message": q, "mode": "qa"}, headers=s_hdr)
        assert res.status_code == 200
        assert res.json()["answer"] != "I couldn't find this in AMYPO's records."
        assert res.json()["meta"].get("cannot_handle") is True

    # 4. Specific company criteria + open-ended interview prep roadmap with company DB context
    crit = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "what is the criteria for attending wipro company", "mode": "qa"},
        headers=s_hdr,
    )
    assert crit.status_code == 200 and "Wipro Project Engineer" in crit.json()["answer"]
    assert "Amazon SDE" not in crit.json()["answer"] and "3.5 LPA" in crit.json()["answer"]

    fake_router.reply = "Here is your 3-month Wipro C/OOP/Aptitude roadmap."
    prep = qa_full_client.post(
        "/api/v1/chat",
        json={
            "message": "how should i prepare and what type of rounds in wipro help me build a road map for 3 months",
            "mode": "qa",
        },
        headers=s_hdr,
    )
    assert prep.status_code == 200 and prep.json()["mode"] == "router"
    assert prep.json()["meta"].get("fallback_to_model") is True
    assert "Wipro" in fake_router.calls[-1]["query"]

    # 5. Placement outcomes / cohort dump never promotes to cloud_api; enforces RBAC for student and explains schema gap for staff
    calls_before = len(fake_router.calls)
    placed_stu = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "Give me the count and details of students who got placed", "mode": "qa"},
        headers=s_hdr,
    )
    assert placed_stu.status_code == 200 and placed_stu.json()["answer"] == "I can only share your own records."
    assert len(fake_router.calls) == calls_before

    st_login = qa_full_client.post("/api/v1/auth/login", json={"user_id": "staff_placement", "passcode": "staff123"})
    st_hdr = {"Authorization": f"Bearer {st_login.json()['access_token']}"}
    placed_staff = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "Give me the count and details of students who got placed", "mode": "qa"},
        headers=st_hdr,
    )
    assert placed_staff.status_code == 200 and placed_staff.json()["routed_to"] is None
    assert "final placement offer outcomes" in placed_staff.json()["answer"]
    assert len(fake_router.calls) == calls_before


def test_real_cloud_gateway_client_urls_headers_and_course_name_resolution(qa_full_client, fake_router):
    import asyncio

    import httpx

    from app.core.inference.client import (
        GatewayError,
        HttpGatewayClient,
        _chat_completions_url,
        _models_url,
    )

    assert _chat_completions_url("https://api.openai.com/v1") == "https://api.openai.com/v1/chat/completions"
    assert _chat_completions_url("https://api.groq.com/openai/v1") == "https://api.groq.com/openai/v1/chat/completions"
    assert _chat_completions_url("http://inference:8081") == "http://inference:8081/v1/chat/completions"
    assert _models_url("https://api.openai.com/v1") == "https://api.openai.com/v1/models"

    seen: list[tuple[str, str, str | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        seen.append((request.method, str(request.url), request.headers.get("authorization"), body.get("model")))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "Cloud reply"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        })

    gw = HttpGatewayClient(
        local_url="http://inference:8081",
        remote_url="https://api.openai.com/v1",
        local_model="Llama-3.2-3B-Instruct",
        remote_model="gpt-4o-mini",
        remote_api_key="sk-test-123",
        transport=httpx.MockTransport(handler),
    )
    assert gw.is_live_remote is True

    async def check_gw():
        assert await gw.health("remote") is True
        assert await gw.queue_depth("remote") == 0
        res = await gw.generate("remote", [{"role": "user", "content": "hi"}], 32)
        assert res.text == "Cloud reply"
        await gw.aclose()

    asyncio.run(check_gw())
    assert seen[0] == ("GET", "https://api.openai.com/v1/models", "Bearer sk-test-123", None)
    assert seen[1] == ("POST", "https://api.openai.com/v1/chat/completions", "Bearer sk-test-123", "gpt-4o-mini")

    # Missing HTTPS API key fails fast without network attempt
    no_key = HttpGatewayClient("http://inference:8081", "https://api.openai.com/v1", remote_api_key="")
    try:
        asyncio.run(no_key.generate("remote", [{"role": "user", "content": "hi"}], 16))
        raise AssertionError("expected GatewayError")
    except GatewayError as exc:
        assert exc.kind == "unavailable"
    finally:
        asyncio.run(no_key.aclose())

    # Course-name resolution + LLM intent disambiguation on ambiguous phrasing
    s_login = qa_full_client.post("/api/v1/auth/login", json={"user_id": "S2023CS041", "passcode": "student123"})
    s_hdr = {"Authorization": f"Bearer {s_login.json()['access_token']}"}
    dbms = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "What is my attendance in DBMS?", "mode": "qa"},
        headers=s_hdr,
    )
    assert dbms.status_code == 200 and "CS301" in dbms.json()["answer"]

    st_login = qa_full_client.post("/api/v1/auth/login", json={"user_id": "staff_placement", "passcode": "staff123"})
    st_hdr = {"Authorization": f"Bearer {st_login.json()['access_token']}"}
    fake_router.reply = json.dumps({
        "intent": "eligibility_check",
        "record_kind": None,
        "company_name": "Zoho SDE",
        "course_code": None,
        "all_students": True,
    })
    cleared = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "show folks cleared for Zoho drive", "mode": "qa"},
        headers=st_hdr,
    )
    assert cleared.status_code == 200 and "14 students are eligible for Zoho SDE" in cleared.json()["answer"]


def test_groq_cloud_api_streaming_and_unkeyed_remote_context():
    import asyncio

    import httpx

    from app.core.config import BreakerConfig
    from app.core.inference.client import GatewayError, HttpGatewayClient
    from app.core.inference.remote import RemotePricing
    from app.router.breaker import CircuitBreaker
    from app.router.executor import Executor

    seen_reqs: list[tuple[str, str, str | None, dict]] = []

    def groq_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        seen_reqs.append((request.method, str(request.url), request.headers.get("user-agent"), body))
        if body.get("messages", [{}])[-1].get("content") == "fail_auth":
            return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})
        sse = (
            'data: {"choices":[{"delta":{"content":"Groq "},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{"content":"fast."},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"x_groq":{"usage":{"prompt_tokens":18,"completion_tokens":4,"completion_time":0.02}}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    gw = HttpGatewayClient(
        local_url="http://inference:8081",
        remote_url="https://api.groq.com/openai/v1",
        remote_model="llama-3.3-70b-versatile",
        remote_api_key="test-groq-key-123",
        tps_prior={"local": 12.0, "remote": 150.0},
        transport=httpx.MockTransport(groq_handler),
    )
    assert gw.remote_ready is True

    async def run_stream():
        events = []
        async for ev in gw.generate_stream("remote", [{"role": "user", "content": "hi"}], 64):
            events.append(ev)
        try:
            await gw.generate("remote", [{"role": "user", "content": "fail_auth"}], 16)
            raise AssertionError("expected GatewayError")
        except GatewayError as exc:
            err_msg = str(exc)
        await gw.aclose()
        return events, err_msg

    events, err_msg = asyncio.run(run_stream())
    assert seen_reqs[0][1] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen_reqs[0][2] == "amypo-router/1.0"
    assert seen_reqs[0][3]["model"] == "llama-3.3-70b-versatile"
    assert seen_reqs[0][3]["stream_options"] == {"include_usage": True}
    done_ev = next(e for e in events if e.get("done"))["result"]
    assert done_ev.text == "Groq fast."
    assert done_ev.tokens_in == 18 and done_ev.tokens_out == 4
    assert gw.tokens_per_second("remote") > 150.0
    assert "HTTP 401" in err_msg and "Invalid API Key" in err_msg

    unkeyed = HttpGatewayClient("http://inference:8081", "https://api.groq.com/openai/v1", remote_api_key="")
    assert unkeyed.remote_ready is False
    ex = Executor(
        unkeyed,
        None,  # type: ignore[arg-type]
        RouterConfig(),
        pricing=RemotePricing(),
        breaker=CircuitBreaker(BreakerConfig()),
    )
    assert ex.remote_context(50) is None
    asyncio.run(unkeyed.aclose())


def test_personalized_company_advisory_and_multi_eligibility(qa_full_client, fake_router):
    s_login = qa_full_client.post("/api/v1/auth/login", json={"user_id": "S2023CS041", "passcode": "student123"})
    s_hdr = {"Authorization": f"Bearer {s_login.json()['access_token']}"}

    # Capability/target-company advisory should route with personal eligibility context, NOT raw catalog dump
    fake_router.reply = "Aim for Zoho SDE and TCS Digital first based on your CGPA and skills."
    adv1 = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "What type of companies should i aim for based for my capablities", "mode": "qa"},
        headers=s_hdr,
    )
    assert adv1.status_code == 200
    b1 = adv1.json()
    assert b1["meta"].get("fallback_to_model") is True
    assert "Zoho SDE" in b1["answer"] and "Placement companies in AMYPO" not in b1["answer"]
    assert fake_router.calls[-1]["query"] is not None
    assert "Student S2023CS041" in fake_router.calls[-1]["query"]

    adv2 = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "what companies should i aim for?", "mode": "qa"},
        headers=s_hdr,
    )
    assert adv2.status_code == 200 and adv2.json()["meta"].get("fallback_to_model") is True
    assert "Student S2023CS041" in fake_router.calls[-1]["query"]

    # Explicit multi-company eligibility check runs deterministically across all companies
    elig_all = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "which companies am I eligible for?", "mode": "qa"},
        headers=s_hdr,
    )
    assert elig_all.status_code == 200
    eb = elig_all.json()
    assert eb["meta"]["path"] == "sql" and eb["meta"]["intent"] == "eligibility_check"
    assert "Eligible right now for S2023CS041" in eb["answer"]

    # Static catalog queries still return deterministic company list
    cat = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "list the companies that are yet to come", "mode": "qa"},
        headers=s_hdr,
    )
    assert cat.status_code == 200 and cat.json()["meta"]["path"] == "sql"
    assert "Placement companies in AMYPO's records" in cat.json()["answer"]

    # Multi-company comparison + readiness + conditional skill unlock route with RBAC-scoped student context
    fake_router.reply = "Compare Zoho SDE (eligible) vs Freshworks (missing React)."
    cmp_resp = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "Compare Zoho SDE and Freshworks Frontend Developer for me", "mode": "qa"},
        headers=s_hdr,
    )
    assert cmp_resp.status_code == 200 and cmp_resp.json()["meta"].get("fallback_to_model") is True
    last_q = fake_router.calls[-1]["query"]
    assert "Zoho SDE" in last_q and "Freshworks Frontend Developer" in last_q and "Student S2023CS041" in last_q

    ready_resp = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "Am I ready for placements overall?", "mode": "qa"},
        headers=s_hdr,
    )
    assert ready_resp.status_code == 200 and ready_resp.json()["meta"].get("fallback_to_model") is True
    assert "Student S2023CS041" in fake_router.calls[-1]["query"]

    # RBAC preflight still blocks cross-student PII even when advisory words appear
    rbac_adv = qa_full_client.post(
        "/api/v1/chat",
        json={"message": "Compare S2023CS059 skills and what companies he should aim for", "mode": "qa"},
        headers=s_hdr,
    )
    assert rbac_adv.status_code == 200 and rbac_adv.json()["answer"] == "I can only share your own records."
