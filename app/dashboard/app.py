"""AMYPO Platform Dashboard (M7): resource gauges, routing mix, cost vs. always-cloud,
latency percentiles, Q&A stats, simulator controls, and live Router / Q&A chat tab."""
from __future__ import annotations

import os
import uuid

import httpx
import numpy as np
import streamlit as st

from app.core.config import REPO_ROOT, get_settings
from app.core.db.conn import get_ops_conn
from app.core.inference.remote import RemotePricing

st.set_page_config(page_title="AMYPO Platform Dashboard", layout="wide")


def _urls() -> tuple[str, str]:
    settings = get_settings()
    router_url = os.getenv("ROUTER_URL") or settings.services.router_url or "http://router:8000"
    qa_url = os.getenv("QA_URL") or "http://qa:8001"
    return router_url.rstrip("/"), qa_url.rstrip("/")


def _pricing() -> RemotePricing:
    path = REPO_ROOT / get_settings().gateway.pricing_file
    return RemotePricing.from_yaml(path) if path.is_file() else RemotePricing()


def _get_json(url: str, timeout: float = 2.5) -> tuple[dict | list | None, str | None]:
    try:
        resp = httpx.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except Exception as exc:  # noqa: BLE001 - best-effort UI status
        return None, str(exc)


def _fetch_ops_logs(limit: int = 200) -> tuple[list[dict], list[dict]]:
    try:
        with get_ops_conn() as conn:
            routes = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM route_log WHERE dry_run = 0 ORDER BY ts DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
            qas = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM qa_log ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
            return routes, qas
    except Exception:  # noqa: BLE001 - fallback when DB isn't reachable directly
        return [], []


def _scenarios_list() -> list[str]:
    folder = (REPO_ROOT / get_settings().simulator.scenario_file).parent
    if not folder.is_dir():
        return ["steady"]
    return sorted(p.stem for p in folder.glob("*.csv")) or ["steady"]


def _render_overview(router_url: str, qa_url: str, pricing: RemotePricing) -> None:
    c1, c2 = st.columns(2)
    r_health, r_err = _get_json(f"{router_url}/api/v1/health")
    q_health, q_err = _get_json(f"{qa_url}/api/v1/health")

    with c1:
        st.subheader("Router service")
        if r_health:
            st.success(f"status: {r_health.get('status')}")
            st.json(r_health.get("components", {}))
        else:
            st.error(f"unreachable: {r_err}")
    with c2:
        st.subheader("Q&A service")
        if q_health:
            st.success(f"status: {q_health.get('status')}")
            st.json(q_health.get("components", {}))
        else:
            st.warning(f"unreachable: {q_err}")

    st.divider()
    st.subheader("Live Resource Gauges")
    status, s_err = _get_json(f"{router_url}/api/v1/resource-status")
    if status:
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Free RAM (MB)", f"{status['ram_available_mb']:.0f}")
        g2.metric("CPU Load (%)", f"{status['cpu_load_pct']:.1f}%")
        g3.metric("Bandwidth (kbps)", f"{status['bandwidth_kbps']:.0f}")
        g4.metric("API Quota Left", f"{status['api_quota_remaining']:.0f}",
                  delta=f"source: {status['source']}")
    else:
        st.info(f"Resource status unavailable ({s_err}).")

    routes, qas = _fetch_ops_logs()
    if not routes and r_health:
        api_decisions, _ = _get_json(f"{router_url}/api/v1/admin/decisions?limit=200")
        if isinstance(api_decisions, list):
            routes = api_decisions

    st.divider()
    st.subheader("Router Telemetry & Cost Savings")
    if not routes:
        st.info("No routed requests logged yet. Send requests in the Chat tab to populate charts.")
    else:
        latencies = [float(r["latency_ms"]) for r in routes]
        actual_cost = sum(float(r["estimated_cost"]) for r in routes)
        always_cloud = sum(
            pricing.price(int(r.get("tokens_in") or 20), int(r.get("tokens_out") or 128))
            for r in routes
        )
        saved_pct = ((always_cloud - actual_cost) / always_cloud * 100.0) if always_cloud > 0 else 0.0
        cache_hits = sum(1 for r in routes if r["routed_to"] == "cache")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Requests", len(routes))
        m2.metric("Actual Cost (INR)", f"{actual_cost:.2f}")
        m3.metric("Always-Cloud Cost", f"{always_cloud:.2f}", delta=f"-{saved_pct:.1f}% saved")
        m4.metric("Latency p50 / p95", f"{np.percentile(latencies, 50):.0f} / {np.percentile(latencies, 95):.0f} ms")
        m5.metric("Cache Hit Rate", f"{cache_hits / len(routes) * 100:.1f}%")

        counts: dict[str, int] = {}
        for r in routes:
            counts[r["routed_to"]] = counts.get(r["routed_to"], 0) + 1
        ch1, ch2 = st.columns(2)
        with ch1:
            st.caption("Routing Mix")
            st.bar_chart(counts)
        with ch2:
            st.caption("Recent Latency (ms)")
            st.line_chart(list(reversed(latencies[:50])))

        with st.expander("Recent routing decisions", expanded=False):
            st.dataframe(
                [
                    {
                        "request_id": r["request_id"],
                        "routed_to": r["routed_to"],
                        "latency_ms": r["latency_ms"],
                        "cost_inr": r["estimated_cost"],
                        "query": str(r["query"])[:80],
                        "reasoning": r["reasoning"],
                    }
                    for r in routes[:25]
                ],
                use_container_width=True,
            )

    st.divider()
    st.subheader("Q&A Stats")
    if not qas:
        st.info("No Q&A queries logged yet.")
    else:
        abstained = sum(1 for q in qas if q.get("abstained"))
        confs = [float(q["confidence"]) for q in qas if q.get("confidence") is not None]
        q1, q2, q3 = st.columns(3)
        q1.metric("Q&A Requests", len(qas))
        q2.metric("Mean Confidence", f"{(sum(confs) / len(confs)):.2f}" if confs else "0.00")
        q3.metric("Abstention Rate", f"{abstained / len(qas) * 100:.1f}%")

        intents: dict[str, int] = {}
        for q in qas:
            k = str(q.get("intent") or "unknown")
            intents[k] = intents.get(k, 0) + 1
        st.bar_chart(intents)


def _render_simulator(router_url: str) -> None:
    st.subheader("Resource Simulator Controls")
    mode = st.radio("Simulator mode", ["scenario", "manual", "live"], horizontal=True)
    payload: dict = {"mode": mode}

    if mode == "scenario":
        scenarios = _scenarios_list()
        scenario_file = st.selectbox("Scenario trace", scenarios)
        hold = st.checkbox("Hold trace at specific timestamp (t_sec)")
        payload["scenario_file"] = scenario_file
        if hold:
            payload["t_sec"] = float(st.slider("t_sec", 0, 300, 150, step=5))
    elif mode == "manual":
        c1, c2 = st.columns(2)
        with c1:
            payload["ram_available_mb"] = float(st.slider("Free RAM (MB)", 256, 8192, 3000, step=64))
            payload["cpu_load_pct"] = float(st.slider("CPU Load (%)", 0, 100, 30, step=1))
        with c2:
            payload["bandwidth_kbps"] = float(st.slider("Bandwidth (kbps)", 0, 2000, 900, step=16))
            payload["api_quota_remaining"] = float(st.slider("API Quota Remaining", 0, 500, 480, step=10))

    if st.button("Apply Simulator Settings", type="primary"):
        try:
            resp = httpx.post(f"{router_url}/api/v1/admin/simulate", json=payload, timeout=5.0)
            resp.raise_for_status()
            st.success("Simulator updated.")
            st.json(resp.json())
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to update simulator: {exc}")


def _render_chat(router_url: str, qa_url: str) -> None:
    st.subheader("Interactive Chat (Q&A & Direct Router)")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "chat_conv_id" not in st.session_state:
        st.session_state.chat_conv_id = f"dash-{uuid.uuid4().hex[:8]}"

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        target = st.selectbox("Target", ["Q&A (/api/v1/ask)", "Router (/api/v1/route)"])
    with c2:
        user_id = st.text_input("User ID / Scope", value="S2023CS041")
    with c3:
        hint = st.selectbox("Complexity Hint (Router)", ["auto", "low", "medium", "high"])

    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item.get("meta"):
                st.caption(item["meta"])
            if item.get("sources"):
                with st.expander("Sources"):
                    for src in item["sources"]:
                        st.markdown(f"- `{src['record_id']}`: {src['snippet']}")

    prompt = st.chat_input("Ask about courses, policies, eligibility, or any AI prompt...")
    if not prompt:
        return

    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            if target.startswith("Q&A"):
                body = {
                    "question": prompt,
                    "user_id": user_id.strip() or None,
                    "conversation_id": st.session_state.chat_conv_id,
                }
                resp = httpx.post(f"{qa_url}/api/v1/ask", json=body, timeout=45.0)
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                meta_str = (
                    f"path={data['meta']['path']} | intent={data['meta']['intent']} | "
                    f"routed_to={data['meta'].get('routed_to')} | confidence={data['confidence']:.2f}"
                )
                sources = data.get("sources", [])
            else:
                body = {
                    "request_id": f"dash-{uuid.uuid4().hex[:10]}",
                    "query": prompt,
                    "user_scope": user_id.strip() or "global",
                    "complexity_hint": None if hint == "auto" else hint,
                }
                resp = httpx.post(f"{router_url}/api/v1/route", json=body, timeout=45.0)
                resp.raise_for_status()
                data = resp.json()
                answer = data.get("response") or "(empty)"
                meta_str = (
                    f"routed_to={data['routed_to']} | latency={data['latency_ms']} ms | "
                    f"cost={data['estimated_cost']:.4f} INR | {data['reasoning']}"
                )
                sources = []

            st.markdown(answer)
            st.caption(meta_str)
            if sources:
                with st.expander("Sources"):
                    for src in sources:
                        st.markdown(f"- `{src['record_id']}`: {src['snippet']}")
            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer, "meta": meta_str, "sources": sources}
            )
        except Exception as exc:  # noqa: BLE001
            err = f"Request failed: {exc}"
            st.error(err)
            st.session_state.chat_history.append({"role": "assistant", "content": err})


def main() -> None:
    st.title("AMYPO Local AI Platform Dashboard")
    router_url, qa_url = _urls()
    pricing = _pricing()

    tab_overview, tab_sim, tab_chat = st.tabs(["Overview & Telemetry", "Simulator", "Chat"])
    with tab_overview:
        _render_overview(router_url, qa_url, pricing)
    with tab_sim:
        _render_simulator(router_url)
    with tab_chat:
        _render_chat(router_url, qa_url)


if __name__ == "__main__":
    main()
