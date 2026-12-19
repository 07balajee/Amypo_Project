"""Scenario tests (CLAUDE.md §13): set the simulator through the admin API, then assert routed_to and
that the reasoning names the rule that decided."""
import pytest


def route(client, rid, query="What is a primary key?", **kw):
    resp = client.post("/api/v1/route", json={"request_id": rid, "query": query, **kw})
    assert resp.status_code == 200
    return resp.json()


def simulate(client, **body):
    resp = client.post("/api/v1/admin/simulate", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["snapshot"]


def test_steady_routes_local(router_client):
    simulate(router_client, mode="scenario", scenario_file="steady", t_sec=30)
    body = route(router_client, "s-1")
    assert body["routed_to"] == "local_model"
    assert ">= 1500 MB floor" in body["reasoning"]


def test_ram_squeeze_moves_to_cloud_and_quotes_ram(router_client):
    snap = simulate(router_client, mode="scenario", scenario_file="ram_squeeze", t_sec=150)
    assert snap["ram_available_mb"] == 917
    body = route(router_client, "s-2")
    assert body["routed_to"] == "cloud_api"
    assert "RAM 917 MB < 1500 MB floor" in body["reasoning"]
    assert "bandwidth 919 kbps >= 64 kbps floor" in body["reasoning"]
    assert body["estimated_cost"] > 0


def test_ram_squeeze_with_link_down_routes_offline(router_client):
    simulate(router_client, mode="scenario", scenario_file="ram_squeeze", t_sec=180)
    body = route(router_client, "s-2b")
    assert body["routed_to"] == "offline_fallback"
    assert "RAM 937 MB < 1500 MB floor" in body["reasoning"]
    assert "bandwidth 35 kbps < 64 kbps floor" in body["reasoning"]
    assert body["estimated_cost"] == 0.0


def test_cpu_override_makes_local_infeasible(router_client):
    simulate(router_client, mode="manual", cpu_load_pct=97)
    body = route(router_client, "s-3")
    assert body["routed_to"] == "cloud_api"
    assert "CPU 97% >= 90% ceiling" in body["reasoning"]
    simulate(router_client, mode="manual", bandwidth_kbps=20)
    body = route(router_client, "s-3b", query="Define a tuple.")
    assert body["routed_to"] == "offline_fallback"


def test_repeat_is_served_from_cache_even_when_local_is_down(router_client):
    simulate(router_client, mode="scenario", scenario_file="steady", t_sec=30)
    first = route(router_client, "s-4a")
    assert first["routed_to"] == "local_model"
    simulate(router_client, mode="scenario", scenario_file="ram_squeeze", t_sec=150)
    again = route(router_client, "s-4b", query="what is a primary key")
    assert again["routed_to"] == "cache"
    assert again["response"] == first["response"]
    assert again["meta"]["cache_level"] == "exact"


def test_cache_is_scoped_per_user(router_client):
    simulate(router_client, mode="scenario", scenario_file="steady", t_sec=30)
    route(router_client, "s-5a", query="my attendance in CS301", user_scope="S2023CS041")
    other = route(router_client, "s-5b", query="my attendance in CS301", user_scope="S2023CS042")
    assert other["routed_to"] == "local_model"


def test_dry_run_decides_without_generating_or_caching(router_client):
    simulate(router_client, mode="scenario", scenario_file="steady", t_sec=30)
    dry = route(router_client, "s-6a", query="Define normalization", dry_run=True)
    assert dry["routed_to"] == "local_model" and dry["response"] == ""
    real = route(router_client, "s-6b", query="Define normalization")
    assert real["routed_to"] == "local_model"  # the dry run stored nothing


@pytest.mark.parametrize("scenario, t_sec", [("steady", 120), ("bandwidth_drop", 150), ("remote_down", 150)])
def test_bandwidth_only_scenarios_keep_local(router_client, scenario, t_sec):
    """Bandwidth and remote outages only affect cloud_api; low complexity stays local."""
    simulate(router_client, mode="scenario", scenario_file=scenario, t_sec=t_sec)
    assert route(router_client, f"s-7-{scenario}")["routed_to"] == "local_model"


HIGH = "Design a distributed cache. Cover consistency, eviction, scaling and failure handling in detail."


def test_high_complexity_goes_to_cloud_and_is_charged(router_client):
    simulate(router_client, mode="scenario", scenario_file="steady", t_sec=30)
    body = route(router_client, "s-8", query=HIGH, complexity_hint="high")
    assert body["routed_to"] == "cloud_api"
    assert body["meta"]["complexity"] == "high"
    assert "x scarcity" in body["reasoning"]
    assert body["estimated_cost"] > 0 and body["meta"]["tokens_out"] > 0


def test_dry_run_reports_the_estimated_price(router_client):
    simulate(router_client, mode="scenario", scenario_file="steady", t_sec=30)
    body = route(router_client, "s-9", query=HIGH, complexity_hint="high", dry_run=True)
    assert body["routed_to"] == "cloud_api" and body["response"] == ""
    assert body["estimated_cost"] > 0


@pytest.mark.parametrize("scenario, t_sec, fragment", [
    ("bandwidth_drop", 150, "kbps < 64 kbps floor"),
    ("remote_down", 150, "bandwidth 0 kbps < 64 kbps floor"),
    ("quota_exhaustion", 245, "quota exhausted"),
])
def test_high_complexity_falls_back_to_local_when_remote_is_infeasible(router_client, scenario, t_sec,
                                                                        fragment):
    simulate(router_client, mode="scenario", scenario_file=scenario, t_sec=t_sec)
    body = route(router_client, f"s-10-{scenario}", query=HIGH, complexity_hint="high")
    assert body["routed_to"] == "local_model"
    assert fragment in body["reasoning"]


def test_quota_reserve_is_kept_for_high_complexity(router_client):
    # quota_exhaustion at t=200: 10 of 500 left (2%), under the 20% reserve. Local is squeezed out.
    simulate(router_client, mode="scenario", scenario_file="quota_exhaustion", t_sec=200)
    simulate(router_client, mode="manual", ram_available_mb=900)
    low = route(router_client, "s-11a", query="Define a tuple.", complexity_hint="low")
    assert low["routed_to"] == "offline_fallback"
    assert "20% reserve kept for high complexity" in low["reasoning"]
    high = route(router_client, "s-11b", query=HIGH, complexity_hint="high")
    assert high["routed_to"] == "cloud_api"


def test_remote_call_is_recorded_in_the_quota_ledger(router_client):
    from app.core.db.conn import get_ops_conn

    simulate(router_client, mode="live")  # live: api_quota_remaining comes from the ledger
    before = router_client.get("/api/v1/resource-status").json()["api_quota_remaining"]
    body = route(router_client, "s-12", query=HIGH, complexity_hint="high")
    assert body["routed_to"] == "cloud_api"
    with get_ops_conn() as conn:
        rows = conn.execute("SELECT * FROM quota_ledger WHERE request_id = ?", ("s-12",)).fetchall()
    assert len(rows) == 1 and rows[0]["units_consumed"] == 1
    simulate(router_client, mode="live")  # re-sample
    assert router_client.get("/api/v1/resource-status").json()["api_quota_remaining"] == before - 1


def test_health_reports_breaker_state(router_client):
    assert router_client.get("/api/v1/health").json()["components"]["remote_breaker"] == "closed"


def test_semantic_cache_serves_paraphrase(router_client, monkeypatch):
    # HashEmbedder gives ~0.72+ on close paraphrases (lower than Qwen3-Embedding's 0.92).
    router_client.app.state.cache.semantic.threshold = 0.65
    simulate(router_client, mode="scenario", scenario_file="steady", t_sec=30)
    first = route(router_client, "s-sem-1", query="Explain how binary search works")
    assert first["routed_to"] == "local_model"
    again = route(router_client, "s-sem-2", query="Can you explain how binary search works?")
    assert again["routed_to"] == "cache"
    assert again["meta"]["cache_level"] == "semantic"
    assert again["response"] == first["response"]


def test_offline_fallback_returns_cited_faq_when_models_down(router_client):
    simulate(router_client, mode="manual", ram_available_mb=500, bandwidth_kbps=10)
    body = route(router_client, "s-fb-1", query="How much is the tuition fee per semester?")
    assert body["routed_to"] == "offline_fallback"
    assert "65,000" in body["response"]
    assert "[faq#" in body["response"]
    assert body["estimated_cost"] == 0.0
