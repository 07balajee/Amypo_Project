"""AMYPO Platform UI: RBAC-gated Staff Dashboard (/overview, /simulator) and dedicated Chat (/chat).

- Students sign in and access ONLY `/chat` (backed by /api/v1/chat and /api/v1/chat/stream).
- Staff sign in and access Overview & Telemetry, Simulator controls, and `/chat`.
"""
from __future__ import annotations

import json
import os
import secrets
import sqlite3
import sys
import tempfile
import time
import uuid
from pathlib import Path

# Streamlit prepends `app/dashboard/` to sys.path, which causes `app.py` to shadow the `app` package.
_HERE = str(Path(__file__).resolve().parent)
_ROOT = str(Path(__file__).resolve().parents[2])
sys.path[:] = [_ROOT, *(p for p in sys.path if p not in (_HERE, _ROOT))]
if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
    del sys.modules["app"]

import httpx
import numpy as np
import streamlit as st

from app.core.auth import AuthError, verify_token
from app.core.config import REPO_ROOT, get_settings
from app.core.conversation import ConversationStore
from app.core.inference.remote import RemotePricing

_SESSION_DB = Path(tempfile.gettempdir()) / "amypo_ui_sessions.sqlite"


def _session_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_SESSION_DB, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS ui_sessions ("
        "sid TEXT PRIMARY KEY, access_token TEXT NOT NULL, user_json TEXT NOT NULL, "
        "chat_conv_id TEXT NOT NULL, expires_at REAL NOT NULL)"
    )
    return conn


def _ui_session_save(sid: str, token: str, user: dict, conv_id: str, ttl_s: int) -> None:
    now = time.time()
    with _session_conn() as conn:
        conn.execute("DELETE FROM ui_sessions WHERE expires_at < ?", (now,))
        conn.execute(
            "REPLACE INTO ui_sessions (sid, access_token, user_json, chat_conv_id, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (sid, token, json.dumps(user), conv_id, now + max(60, ttl_s)),
        )


def _ui_session_load(sid: str) -> dict | None:
    with _session_conn() as conn:
        row = conn.execute(
            "SELECT access_token, user_json, chat_conv_id, expires_at FROM ui_sessions WHERE sid = ?",
            (sid,),
        ).fetchone()
    if row is None or float(row["expires_at"]) < time.time():
        _ui_session_delete(sid)
        return None
    return {
        "access_token": row["access_token"],
        "auth_user": json.loads(row["user_json"]),
        "chat_conv_id": row["chat_conv_id"],
    }


def _ui_session_update_conv(sid: str, conv_id: str) -> None:
    with _session_conn() as conn:
        conn.execute("UPDATE ui_sessions SET chat_conv_id = ? WHERE sid = ?", (conv_id, sid))


def _ui_session_delete(sid: str) -> None:
    with _session_conn() as conn:
        conn.execute("DELETE FROM ui_sessions WHERE sid = ?", (sid,))


def _restore_session() -> None:
    if st.session_state.get("auth_token") and st.session_state.get("auth_user"):
        sid = st.session_state.get("ui_sid")
        if sid and st.query_params.get("sid") != sid:
            st.query_params["sid"] = sid
        return
    sid = st.query_params.get("sid")
    if not sid:
        return
    data = _ui_session_load(sid)
    if not data:
        st.query_params.pop("sid", None)
        return
    try:
        verify_token(data["access_token"], get_settings().auth.secret)
    except AuthError:
        _ui_session_delete(sid)
        st.query_params.pop("sid", None)
        return
    st.session_state.ui_sid = sid
    st.session_state.auth_token = data["access_token"]
    st.session_state.auth_user = data["auth_user"]
    conv_id = data["chat_conv_id"]
    st.session_state.chat_conv_id = conv_id
    try:
        rec = ConversationStore().load(conv_id)
        st.session_state.chat_history = [
            {"role": m["role"], "content": m["content"]}
            for m in rec.turns
            if m.get("role") in ("user", "assistant")
        ]
    except Exception:  # noqa: BLE001
        st.session_state.chat_history = []

st.set_page_config(page_title="AMYPO Local AI Platform", layout="wide")


def _urls() -> tuple[str, str]:
    settings = get_settings()
    router_url = os.getenv("ROUTER_URL") or settings.services.router_url or "http://router:8000"
    qa_url = os.getenv("QA_URL") or settings.services.qa_url or "http://qa:8001"
    return router_url.rstrip("/"), qa_url.rstrip("/")


def _pricing() -> RemotePricing:
    path = REPO_ROOT / get_settings().gateway.pricing_file
    return RemotePricing.from_yaml(path) if path.is_file() else RemotePricing()


def _auth_headers() -> dict[str, str]:
    token = st.session_state.get("auth_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _get_json(url: str, timeout: float = 4.0, headers: dict[str, str] | None = None) -> tuple[dict | list | None, str | None]:
    try:
        resp = httpx.get(url, headers=headers or {}, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


def _scenarios_list() -> list[str]:
    folder = (REPO_ROOT / get_settings().simulator.scenario_file).parent
    if not folder.is_dir():
        return ["steady"]
    return sorted(p.stem for p in folder.glob("*.csv")) or ["steady"]


def _logout() -> None:
    sid = st.session_state.get("ui_sid")
    if sid:
        _ui_session_delete(sid)
    st.query_params.clear()
    for key in ("ui_sid", "auth_token", "auth_user", "chat_history", "chat_conv_id"):
        st.session_state.pop(key, None)


def _render_login(qa_url: str) -> None:
    st.title("AMYPO Local AI Platform — Sign In")
    st.caption("Students sign in to access `/chat`. Staff sign in for Overview Telemetry, Simulation, and `/chat`.")
    with st.form("amypo_login_form"):
        uid = st.text_input("User ID", placeholder="e.g. S2023CS041 or staff_placement")
        passcode = st.text_input("Passcode", type="password", placeholder="student123 / staff123")
        submitted = st.form_submit_button("Sign In", type="primary")
    st.info("Offline demo accounts — Student: `S2023CS041` (`student123`) · Staff: `staff_placement` or `staff_exam_cell` (`staff123`).")
    if not submitted:
        return
    try:
        resp = httpx.post(
            f"{qa_url}/api/v1/auth/login",
            json={"user_id": uid.strip(), "passcode": passcode},
            timeout=5.0,
        )
        if resp.status_code == 401:
            st.error("Invalid User ID or passcode.")
            return
        resp.raise_for_status()
        data = resp.json()
        sid = secrets.token_urlsafe(24)
        user_info = {
            "user_id": data["user_id"],
            "role": data["role"],
            "student_id": data.get("student_id"),
        }
        conv_id = f"dash-{uuid.uuid4().hex[:8]}"
        _ui_session_save(
            sid, data["access_token"], user_info, conv_id, int(data.get("expires_in", 43200))
        )
        st.session_state.ui_sid = sid
        st.session_state.auth_token = data["access_token"]
        st.session_state.auth_user = user_info
        st.session_state.chat_history = []
        st.session_state.chat_conv_id = conv_id
        st.query_params["sid"] = sid
        st.rerun()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Login failed: {exc}")


def _require_staff() -> bool:
    user = st.session_state.get("auth_user") or {}
    if user.get("role") != "staff":
        st.error("Access denied: Overview & Telemetry and Simulation are accessible to staff only.")
        return False
    return True


def _page_overview() -> None:
    if not _require_staff():
        return
    st.title("Overview & Telemetry (Staff)")
    router_url, qa_url = _urls()
    pricing = _pricing()
    headers = _auth_headers()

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

    telemetry, t_err = _get_json(f"{router_url}/api/v1/admin/telemetry?limit=200", headers=headers)
    routes: list[dict] = telemetry.get("routes", []) if isinstance(telemetry, dict) else []
    qas: list[dict] = telemetry.get("qas", []) if isinstance(telemetry, dict) else []
    if t_err:
        st.warning(f"Telemetry unavailable ({t_err}).")

    st.divider()
    st.subheader("Router Telemetry & Cost Savings")
    if not routes:
        st.info("No routed requests logged yet. Send requests in `/chat` to populate charts.")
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
                width="stretch",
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


def _page_simulator() -> None:
    if not _require_staff():
        return
    st.title("Resource Simulator (Staff)")
    router_url, _ = _urls()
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
            resp = httpx.post(
                f"{router_url}/api/v1/admin/simulate",
                json=payload,
                headers=_auth_headers(),
                timeout=5.0,
            )
            resp.raise_for_status()
            st.success("Simulator updated.")
            st.json(resp.json())
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to update simulator: {exc}")


def _page_chat() -> None:
    _, qa_url = _urls()
    user = st.session_state.get("auth_user") or {}
    st.title("Interactive Chat (`/chat`)")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "chat_conv_id" not in st.session_state:
        st.session_state.chat_conv_id = f"dash-{uuid.uuid4().hex[:8]}"

    c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.0, 0.7])
    with c1:
        target = st.selectbox("Target", ["Q&A + Auto Model (/api/v1/chat)", "Router (/api/v1/chat · stream)"])
    with c2:
        st.text_input(
            "Signed-In User (RBAC)",
            value=f"{user.get('user_id', '')} ({user.get('role', '')})",
            disabled=True,
        )
    with c3:
        hint = st.selectbox("Complexity Hint (Router)", ["auto", "low", "medium", "high"])
    with c4:
        st.write("")
        if st.button("New Chat", width="stretch"):
            new_cid = f"dash-{uuid.uuid4().hex[:8]}"
            st.session_state.chat_history = []
            st.session_state.chat_conv_id = new_cid
            if st.session_state.get("ui_sid"):
                _ui_session_update_conv(st.session_state["ui_sid"], new_cid)
            st.rerun()

    turn_caption = st.empty()
    turn_caption.caption(
        f"Conversation `{st.session_state.chat_conv_id}` · {len(st.session_state.chat_history) // 2} turn(s) in thread"
    )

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
            mode = "qa" if target.startswith("Q&A") else "router"
            body = {
                "message": prompt,
                "mode": mode,
                "complexity_hint": None if (mode == "qa" or hint == "auto") else hint,
                "conversation_id": st.session_state.chat_conv_id,
            }
            if mode == "qa":
                resp = httpx.post(
                    f"{qa_url}/api/v1/chat", json=body, headers=_auth_headers(), timeout=75.0
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                m = data.get("meta", {})
                if data.get("mode") == "router" or m.get("fallback_to_model"):
                    meta_str = (
                        f"general model answer | routed_to={data.get('routed_to')} | "
                        f"latency={data.get('latency_ms', 0)} ms | cost={data.get('estimated_cost', 0.0):.4f} INR"
                    )
                    sources = []
                else:
                    conf = data.get("confidence") or 0.0
                    meta_str = (
                        f"path={m.get('path')} | intent={m.get('intent')} | "
                        f"routed_to={data.get('routed_to')} | confidence={conf:.2f}"
                    )
                    sources = data.get("sources", [])
                st.markdown(answer)
            else:
                placeholder = st.empty()
                acc: list[str] = []
                final_data: dict = {}
                with httpx.stream(
                    "POST", f"{qa_url}/api/v1/chat/stream", json=body, headers=_auth_headers(), timeout=75.0
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        evt = json.loads(line[5:].strip())
                        if evt.get("error"):
                            raise RuntimeError(evt["error"])
                        if evt.get("done"):
                            final_data = evt
                        elif "delta" in evt:
                            acc.append(evt["delta"])
                            placeholder.markdown("".join(acc))
                answer = final_data.get("answer") or "".join(acc) or "(empty)"
                placeholder.markdown(answer)
                meta_str = (
                    f"routed_to={final_data.get('routed_to')} | latency={final_data.get('latency_ms', 0)} ms | "
                    f"cost={final_data.get('estimated_cost', 0.0):.4f} INR | {final_data.get('reasoning', '')}"
                )
                sources = []

            st.caption(meta_str)
            if sources:
                with st.expander("Sources"):
                    for src in sources:
                        st.markdown(f"- `{src['record_id']}`: {src['snippet']}")
            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer, "meta": meta_str, "sources": sources}
            )
            turn_caption.caption(
                f"Conversation `{st.session_state.chat_conv_id}` · {len(st.session_state.chat_history) // 2} turn(s) in thread"
            )
        except Exception as exc:  # noqa: BLE001
            err = f"Request failed: {exc}"
            st.error(err)
            st.session_state.chat_history.append({"role": "assistant", "content": err})


def _page_login() -> None:
    _, qa_url = _urls()
    _render_login(qa_url)


def main() -> None:
    _restore_session()
    if not st.session_state.get("auth_token") or not st.session_state.get("auth_user"):
        st.navigation([st.Page(_page_login, title="Sign In", default=True)]).run()
        return

    user = st.session_state["auth_user"]
    with st.sidebar:
        st.markdown(f"**Signed in as:** `{user['user_id']}`")
        st.markdown(f"**Role:** `{user['role']}`")
        if user["role"] == "student":
            st.caption("Student access: `/chat` endpoint only.")
        else:
            st.caption("Staff access: Overview, Simulator & `/chat`.")
        if st.button("Sign Out", width="stretch"):
            _logout()
            st.rerun()

    if user["role"] == "staff":
        pages = [
            st.Page(_page_overview, title="Overview & Telemetry", url_path="overview", default=True),
            st.Page(_page_simulator, title="Simulator", url_path="simulator"),
            st.Page(_page_chat, title="Chat (Staff & Students)", url_path="chat"),
        ]
    else:
        pages = [
            st.Page(_page_chat, title="Student & Staff Chat", url_path="chat", default=True),
        ]

    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
