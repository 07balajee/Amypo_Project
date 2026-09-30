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


def test_ram_squeeze_routes_offline_and_quotes_ram(router_client):
    snap = simulate(router_client, mode="scenario", scenario_file="ram_squeeze", t_sec=150)
    assert snap["ram_available_mb"] == 917
    body = route(router_client, "s-2")
    assert body["routed_to"] == "offline_fallback"
    assert "RAM 917 MB < 1500 MB floor" in body["reasoning"]


def test_cpu_override_makes_local_infeasible(router_client):
    simulate(router_client, mode="manual", cpu_load_pct=97)
    body = route(router_client, "s-3")
    assert body["routed_to"] == "offline_fallback"
    assert "CPU 97% >= 90% ceiling" in body["reasoning"]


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
    """Bandwidth and remote outages only affect cloud_api (M5); local stays the choice."""
    simulate(router_client, mode="scenario", scenario_file=scenario, t_sec=t_sec)
    assert route(router_client, f"s-7-{scenario}")["routed_to"] == "local_model"
