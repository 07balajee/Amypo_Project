"""Router evaluation runner (CLAUDE.md §12, app/eval/README.md).

Replays `router_prompts` x `router_scenarios` with `dry_run=True`, scores routing accuracy +
confusion matrix against `optimal_route`, checks flapping stability, measures exact/semantic
cache hits on `repeat_of` prompts, and compares cost/latency against always-cloud, always-local,
and length-only baselines.

Run in-process (default, SQLite + MockGateway) or against a live router (`--url http://localhost:8000`).
Writes `app/eval/reports/router_report.{json,md}`.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import REPO_ROOT, get_settings
from app.core.db import conn as conn_module
from app.core.inference.remote import RemotePricing, estimate_tokens
from app.core.monitor.simulator import ScenarioTrace, resolve_scenario
from app.ingest.adapters import get_adapter
from app.router.decision import local_latency_s, remote_latency_s

REPORT_DIR = Path(__file__).resolve().parent / "reports"
ROUTES = ("local_model", "cloud_api", "offline_fallback")


def _inprocess_client(tmp_dir: str) -> TestClient:
    os.environ["DB__BACKEND"] = "sqlite"
    os.environ["DB__SQLITE__DIR"] = tmp_dir
    os.environ["GATEWAY__USE_MOCK"] = "true"
    os.environ["ROUTER__RATE_LIMIT__ENABLED"] = "false"
    get_settings(reload=True)
    conn_module._initialized.clear()
    from app.router.api import app

    return TestClient(app)


def _post(client, path: str, body: dict) -> dict:
    resp = client.post(path, json=body)
    resp.raise_for_status()
    return resp.json()


def evaluate_router(base_url: str | None = None) -> dict:
    adapter = get_adapter()
    benchmarks = adapter.load_benchmarks()
    prompts = {p["id"]: p for p in benchmarks.get("router_prompts", [])}
    scenarios = benchmarks.get("router_scenarios", [])
    settings = get_settings()
    pricing_path = REPO_ROOT / settings.gateway.pricing_file
    pricing = RemotePricing.from_yaml(pricing_path) if pricing_path.is_file() else RemotePricing()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if base_url:
            client_cm = httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0)
        else:
            client_cm = _inprocess_client(tmp)

        with client_cm as client:
            if base_url is None:
                # Calibrate semantic cache threshold for HashEmbedder in mock mode.
                client.app.state.cache.semantic.threshold = 0.65

            # 1. Dry-run accuracy + confusion matrix across router_scenarios
            confusion: dict[str, dict[str, int]] = {g: dict.fromkeys(ROUTES, 0) for g in ROUTES}
            correct = 0
            router_cost = 0.0
            always_cloud_cost = 0.0
            always_local_cost = 0.0
            router_lats: list[float] = []
            cloud_lats: list[float] = []
            local_lats: list[float] = []
            length_correct = 0

            # Group by (scenario, t_sec) to minimize /admin/simulate calls
            by_step: dict[tuple[str, int], list[dict]] = {}
            for row in scenarios:
                by_step.setdefault((row["scenario"], int(row["t_sec"])), []).append(row)

            for (scen, t_sec), rows in sorted(by_step.items()):
                sim_resp = _post(
                    client, "/api/v1/admin/simulate",
                    {"mode": "scenario", "scenario_file": scen, "t_sec": float(t_sec)},
                )
                snap_dict = sim_resp["snapshot"]
                for row in rows:
                    p = prompts[row["prompt_id"]]
                    out_tok = 256
                    in_tok = estimate_tokens(p["query"])
                    res = _post(client, "/api/v1/route", {
                        "request_id": f"eval-{scen}-{t_sec}-{p['id']}",
                        "query": p["query"],
                        "complexity_hint": p["hint"],
                        "max_tokens": out_tok,
                        "dry_run": True,
                    })
                    pred = res["routed_to"]
                    gold = row["optimal_route"]
                    if pred in confusion[gold]:
                        confusion[gold][pred] += 1
                    if pred == gold:
                        correct += 1

                    # Length-only baseline
                    n_words = len(p["query"].split())
                    len_comp = "high" if n_words > 24 else ("medium" if n_words > 10 else "low")
                    len_pred = "cloud_api" if (len_comp == "high" and snap_dict["bandwidth_kbps"] >= 64) else (
                        "local_model" if snap_dict["ram_available_mb"] >= 1500 else "offline_fallback"
                    )
                    if len_pred == gold:
                        length_correct += 1

                    cloud_p = pricing.price(in_tok, out_tok)
                    always_cloud_cost += cloud_p
                    router_cost += float(res["estimated_cost"])

                    # Latency estimates under the scenario snapshot
                    from app.core.monitor.snapshot import Snapshot
                    snap_obj = Snapshot(**{k: snap_dict[k] for k in (
                        "ram_available_mb", "cpu_load_pct", "bandwidth_kbps", "api_quota_remaining",
                        "source", "sampled_at", "local_queue", "remote_queue", "local_tps", "remote_tps",
                    )})
                    loc_lat = local_latency_s(snap_obj, settings.router, out_tok)
                    rem_lat = remote_latency_s(snap_obj, type("R", (), {"pricing": pricing})(), out_tok)
                    cloud_lats.append(rem_lat)
                    local_lats.append(loc_lat)
                    if pred == "cloud_api":
                        router_lats.append(rem_lat)
                    elif pred == "local_model":
                        router_lats.append(loc_lat)
                    else:
                        router_lats.append(0.05)

            # 2. Flapping stability (hysteresis vs raw across the flapping scenario trace)
            from app.core.monitor.hysteresis import Hysteresis
            from app.core.monitor.snapshot import Snapshot as SnapObj
            from app.router.complexity import ComplexityResult
            from app.router.decision import RemoteContext, decide

            flapping_path = resolve_scenario("flapping", (REPO_ROOT / settings.simulator.scenario_file).parent)
            trace = ScenarioTrace.from_csv(flapping_path)
            hyst = Hysteresis(settings.router.thresholds, settings.router.hysteresis)
            comp_high = ComplexityResult("high", 0.9)
            remote_ctx = RemoteContext(pricing, "closed", 20)
            flips = raw_flips = 0
            prev = prev_raw = None
            for t_sec, row in zip(trace.times[:30], trace.rows[:30], strict=True):
                feas = hyst.update(row)
                snap_h = SnapObj(row["ram_available_mb"], row["cpu_load_pct"], row["bandwidth_kbps"],
                                 row["api_quota_remaining"], "scenario", f"t={t_sec}", feasible=feas)
                cur = decide(comp_high, snap_h, settings.router, None, 256, remote=remote_ctx).path
                if prev is not None and cur != prev:
                    flips += 1
                prev = cur
                raw = "cloud_api" if row["bandwidth_kbps"] >= settings.router.thresholds.remote_min_bw_kbps else "local_model"
                if prev_raw is not None and raw != prev_raw:
                    raw_flips += 1
                prev_raw = raw

            # 3. Cache hit rate on repeat_of prompts (steady state)
            _post(client, "/api/v1/admin/simulate", {"mode": "scenario", "scenario_file": "steady", "t_sec": 30})
            originals_seen: set[str] = set()
            repeats = [p for p in prompts.values() if p.get("repeat_of")]
            for p in repeats:
                orig = prompts[p["repeat_of"]]
                if orig["id"] not in originals_seen:
                    _post(client, "/api/v1/route", {
                        "request_id": f"seed-{orig['id']}",
                        "query": orig["query"],
                        "complexity_hint": orig["complexity_label"],
                    })
                    originals_seen.add(orig["id"])
            cache_levels = Counter()
            for p in repeats:
                r = _post(client, "/api/v1/route", {
                    "request_id": f"rep-{p['id']}",
                    "query": p["query"],
                    "complexity_hint": p["complexity_label"],
                })
                cache_levels[r["meta"]["cache_level"] or "miss"] += 1

    total = len(scenarios)
    acc = correct / total if total else 0.0
    len_acc = length_correct / total if total else 0.0
    cost_reduction = ((always_cloud_cost - router_cost) / always_cloud_cost * 100.0) if always_cloud_cost > 0 else 0.0
    cache_hits = sum(v for k, v in cache_levels.items() if k != "miss")

    return {
        "total_scenarios": total,
        "routing_accuracy": round(acc, 4),
        "length_baseline_accuracy": round(len_acc, 4),
        "confusion_matrix": confusion,
        "cost_inr": {
            "router": round(router_cost, 2),
            "always_cloud": round(always_cloud_cost, 2),
            "always_local": round(always_local_cost, 2),
            "reduction_vs_cloud_pct": round(cost_reduction, 2),
        },
        "latency_s": {
            "router_p50": round(float(np.percentile(router_lats, 50)), 3) if router_lats else 0.0,
            "router_p95": round(float(np.percentile(router_lats, 95)), 3) if router_lats else 0.0,
            "always_cloud_p50": round(float(np.percentile(cloud_lats, 50)), 3) if cloud_lats else 0.0,
            "always_local_p50": round(float(np.percentile(local_lats, 50)), 3) if local_lats else 0.0,
        },
        "flapping": {"router_flips": flips, "raw_threshold_flips": raw_flips},
        "cache_repeats": {
            "total": len(repeats),
            "hits": cache_hits,
            "hit_rate": round(cache_hits / len(repeats), 4) if repeats else 0.0,
            "levels": dict(cache_levels),
        },
    }


def write_report(report: dict) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "router_report.json"
    md_path = REPORT_DIR / "router_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    cm = report["confusion_matrix"]
    lines = [
        "# Router Evaluation Report",
        "",
        f"- **Scenarios evaluated:** {report['total_scenarios']}",
        f"- **Routing accuracy:** {report['routing_accuracy']:.1%} (length-only baseline: {report['length_baseline_accuracy']:.1%})",
        f"- **Cost vs always-cloud:** {report['cost_inr']['router']:.2f} INR vs {report['cost_inr']['always_cloud']:.2f} INR (**{report['cost_inr']['reduction_vs_cloud_pct']:.1f}% reduction**)",
        f"- **Latency (p50 / p95):** {report['latency_s']['router_p50']:.2f} s / {report['latency_s']['router_p95']:.2f} s (always-cloud p50: {report['latency_s']['always_cloud_p50']:.2f} s)",
        f"- **Repeat/paraphrase cache hit rate:** {report['cache_repeats']['hit_rate']:.1%} ({report['cache_repeats']['levels']})",
        f"- **Flapping trace route flips:** {report['flapping']['router_flips']} (raw threshold: {report['flapping']['raw_threshold_flips']})",
        "",
        "## Confusion Matrix (gold -> predicted)",
        "",
        "| Gold \\ Pred | local_model | cloud_api | offline_fallback |",
        "|---|---:|---:|---:|",
    ]
    for gold in ROUTES:
        row = cm[gold]
        lines.append(f"| {gold} | {row['local_model']} | {row['cloud_api']} | {row['offline_fallback']} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=None, help="Optional live Router URL (default: in-process TestClient)")
    args = parser.parse_args()
    report = evaluate_router(args.url)
    jp, mp = write_report(report)
    print(f"Router eval: acc={report['routing_accuracy']:.1%}, cost_saved={report['cost_inr']['reduction_vs_cloud_pct']:.1f}% -> {mp}, {jp}")


if __name__ == "__main__":
    main()
