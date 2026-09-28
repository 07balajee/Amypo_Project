"""Measure the model containers' RAM and speed, and write docs/footprint.md (+ .json). CLAUDE.md M2.

Run with the model servers up (weights baked in, no network needed):
    docker compose up -d inference remote-tier embedding reranker
    python scripts/measure_footprint.py

What it measures, per container:
- RAM idle (after load) and peak while serving, from `docker stats` (cgroup memory incl. mmapped weights)
- chat tiers: prompt-processing and generation tokens/s (llama.cpp's own timings), wall latency for a
  short and a long (~RAG-sized) prompt, and local-tier throughput with 2 concurrent requests
- embedding: single-query latency (p50/p95) and a 16-chunk batch; checks the EOS token is appended
- reranker: latency for 1 query x 12 passages (the RRF top-12 of CLAUDE.md §8)
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
URLS = {"inference": "http://localhost:8081", "remote-tier": "http://localhost:8082",
        "embedding": "http://localhost:8083", "reranker": "http://localhost:8084"}
BUDGET_MB, TARGET_MB = 8192, 7168
CLIENT = httpx.Client(timeout=300)

SHORT = "What is the minimum attendance required to write the end-semester exam?"


def _long_prompt() -> str:
    """~800-token grounded prompt, like the Q&A service will send (4 chunks + instructions)."""
    docs = REPO / "data" / "synthetic" / "docs"
    text = (docs / "policy_attendance.md").read_text(encoding="utf-8")
    text += (docs / "policy_exam.md").read_text(encoding="utf-8")
    text += (docs / "faq.md").read_text(encoding="utf-8")[:2500]
    return ("Answer only from the sources below and cite them as [S#].\n\n" + text
            + "\n\nQuestion: How much is the condonation fee and who approves it?")


def _passages(n: int) -> list[str]:
    faq = (REPO / "data" / "synthetic" / "docs" / "faq.md").read_text(encoding="utf-8")
    blocks = [b.strip() for b in faq.split("### ")[1:]]
    return blocks[:n]


# ---------------------------------------------------------------- docker stats

def _mem_mb(usage: str) -> float:
    value = usage.split("/")[0].strip()
    for unit, factor in (("GiB", 1024), ("MiB", 1), ("KiB", 1 / 1024), ("GB", 1000), ("MB", 1), ("kB", 1 / 1000), ("B", 1 / 2**20)):
        if value.endswith(unit):
            return float(value[: -len(unit)]) * factor
    return 0.0


def docker_mem() -> dict[str, float]:
    """Compose service name -> MB for this project's running containers."""
    out = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.MemUsage}}"],
        capture_output=True, text=True, check=True).stdout
    mem = {}
    for line in out.splitlines():
        name, usage = line.split("\t")
        if name.startswith("amypo-platform-"):
            service = name.removeprefix("amypo-platform-").rsplit("-", 1)[0]
            mem[service] = round(_mem_mb(usage))
    return mem


class PeakSampler:
    def __init__(self) -> None:
        self.peak: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            for k, v in docker_mem().items():
                self.peak[k] = max(self.peak.get(k, 0), v)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


# ---------------------------------------------------------------- benchmarks

def chat(url: str, prompt: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    r = CLIENT.post(f"{url}/v1/chat/completions", json={
        "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
        "temperature": 0, "stream": False})
    r.raise_for_status()
    d = r.json()
    t = d.get("timings", {})
    return {"wall_ms": round((time.perf_counter() - t0) * 1000), "prompt_tokens": d["usage"]["prompt_tokens"],
            "gen_tokens": d["usage"]["completion_tokens"], "pp_tps": round(t.get("prompt_per_second", 0), 1),
            "gen_tps": round(t.get("predicted_per_second", 0), 1), "text": d["choices"][0]["message"]["content"]}


def bench_chat(service: str) -> dict:
    url = URLS[service]
    chat(url, "Say OK.", 4)  # warm-up
    short = [chat(url, SHORT, 128) for _ in range(3)]
    long = [chat(url, _long_prompt(), 128) for _ in range(2)]
    res = {
        "short": {k: statistics.median(r[k] for r in short) for k in ("wall_ms", "prompt_tokens", "gen_tokens", "pp_tps", "gen_tps")},
        "long": {k: statistics.median(r[k] for r in long) for k in ("wall_ms", "prompt_tokens", "gen_tokens", "pp_tps", "gen_tps")},
        "sample_answer": short[0]["text"][:200],
    }
    if service == "inference":  # 2 slots: aggregate throughput with 2 concurrent requests
        t0 = time.perf_counter()
        with ThreadPoolExecutor(2) as pool:
            both = list(pool.map(lambda _: chat(url, SHORT, 128), range(2)))
        wall = time.perf_counter() - t0
        res["concurrent_2"] = {"wall_ms": round(wall * 1000),
                               "aggregate_gen_tps": round(sum(r["gen_tokens"] for r in both) / wall, 1)}
    return res


def bench_embedding() -> dict:
    url = URLS["embedding"]
    query = "Instruct: Given a question, retrieve passages that answer it\nQuery:" + SHORT
    CLIENT.post(f"{url}/v1/embeddings", json={"input": [query]}).raise_for_status()  # warm-up
    lat = []
    for _ in range(20):
        t0 = time.perf_counter()
        r = CLIENT.post(f"{url}/v1/embeddings", json={"input": [query]})
        r.raise_for_status()
        lat.append((time.perf_counter() - t0) * 1000)
    dim = len(r.json()["data"][0]["embedding"])
    chunks = _passages(16)
    t0 = time.perf_counter()
    CLIENT.post(f"{url}/v1/embeddings", json={"input": chunks}).raise_for_status()
    batch_ms = (time.perf_counter() - t0) * 1000
    tok = CLIENT.post(f"{url}/tokenize", json={"content": "hello", "add_special": True, "with_pieces": True}).json()
    pieces = [t.get("piece") for t in tok.get("tokens", []) if isinstance(t, dict)]
    return {"dim": dim, "query_p50_ms": round(statistics.median(lat)), "query_p95_ms": round(sorted(lat)[18]),
            "batch16_ms": round(batch_ms), "per_chunk_ms": round(batch_ms / 16),
            "tokenize_hello_with_special": pieces}


def bench_reranker() -> dict:
    url = URLS["reranker"]
    passages = _passages(12)
    query = "How much is the hostel fee?"
    CLIENT.post(f"{url}/v1/rerank", json={"query": query, "documents": passages[:2]}).raise_for_status()
    lat, top = [], None
    for _ in range(3):
        t0 = time.perf_counter()
        r = CLIENT.post(f"{url}/v1/rerank", json={"query": query, "documents": passages, "top_n": 3})
        r.raise_for_status()
        lat.append((time.perf_counter() - t0) * 1000)
        top = r.json()["results"]
    return {"passages": len(passages), "p50_ms": round(statistics.median(lat)),
            "top3": [{"score": round(x["relevance_score"], 3), "passage": " ".join(passages[x["index"]].split())[:60]} for x in top]}


# ---------------------------------------------------------------- report

def main() -> int:
    for service, url in URLS.items():
        try:
            CLIENT.get(f"{url}/health", timeout=3).raise_for_status()
        except httpx.HTTPError:
            print(f"{service} is not up at {url}; start it with `docker compose up -d {service}`", file=sys.stderr)
            return 1
    time.sleep(2)
    idle = docker_mem()
    results: dict = {"measured_at": datetime.now(UTC).isoformat(timespec="seconds"), "idle_mb": idle}
    with PeakSampler() as peak:
        results["inference"] = bench_chat("inference")
        results["remote-tier"] = bench_chat("remote-tier")
        results["embedding"] = bench_embedding()
        results["reranker"] = bench_reranker()
    # docker stats samples ~every 2 s and can miss the spike; peak is never below idle.
    results["peak_mb"] = {k: round(max(v, idle.get(k, 0))) for k, v in peak.peak.items()}
    results["docker_total_mb"] = _docker_total_mb()
    (REPO / "docs").mkdir(exist_ok=True)
    (REPO / "docs" / "footprint.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (REPO / "docs" / "footprint.md").write_text(render_md(results), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


def render_md(r: dict) -> str:
    idle, peak = r["idle_mb"], r["peak_mb"]
    services = [s for s in URLS if s in idle]
    total_idle, total_peak = sum(idle[s] for s in services), sum(peak.get(s, 0) for s in services)
    verdict = "within" if total_peak <= TARGET_MB else ("over target, within" if total_peak <= BUDGET_MB else "OVER")
    lines = [
        "# Model footprint (M2)",
        "",
        (f"Measured {r['measured_at']} by `scripts/measure_footprint.py` (CPU only; Docker VM memory "
         f"{r['docker_total_mb']} MB). Regenerate after changing models, context sizes or thread counts."),
        "",
        "## RAM (docker stats, MB)",
        "",
        "| Container | Idle | Peak |",
        "|---|---:|---:|",
        *[f"| {s} | {idle[s]} | {peak.get(s, 0)} |" for s in services],
        f"| **model servers total** | **{total_idle}** | **{total_peak}** |",
        "",
        (f"Model servers peak at {total_peak} MB: {verdict} the {TARGET_MB} MB target / {BUDGET_MB} MB budget "
         "(router, qa, dashboard and MySQL are extra)."),
        "",
        "## Chat tiers",
        "",
        "| Tier | Prompt | Prompt tok | Gen tok | Prompt tok/s | Gen tok/s | Wall ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in ("inference", "remote-tier"):
        for kind in ("short", "long"):
            x = r[s][kind]
            lines.append(f"| {s} | {kind} | {x['prompt_tokens']:.0f} | {x['gen_tokens']:.0f} | "
                         f"{x['pp_tps']} | {x['gen_tps']} | {x['wall_ms']:.0f} |")
    if "concurrent_2" in r["inference"]:
        c = r["inference"]["concurrent_2"]
        lines += ["", (f"Local tier, 2 concurrent requests: {c['aggregate_gen_tps']} gen tok/s aggregate, "
                       f"{c['wall_ms']} ms wall.")]
    e, k = r["embedding"], r["reranker"]
    lines += [
        "", "## Embedding (Qwen3-Embedding-0.6B)", "",
        f"- dim {e['dim']}; single query p50 {e['query_p50_ms']} ms, p95 {e['query_p95_ms']} ms",
        f"- 16-chunk batch {e['batch16_ms']} ms ({e['per_chunk_ms']} ms/chunk)",
        f"- tokenize('hello', add_special): {e['tokenize_hello_with_special']} (last-token pooling needs EOS)",
        "", "## Reranker (Qwen3-Reranker-0.6B)", "",
        f"- 1 query x {k['passages']} passages: p50 {k['p50_ms']} ms",
        *[f"- {t['score']}: {t['passage']}" for t in k["top3"]],
        "",
    ]
    return "\n".join(lines)


def _docker_total_mb() -> int:
    out = subprocess.run(["docker", "info", "--format", "{{.MemTotal}}"], capture_output=True, text=True, check=True).stdout
    return round(int(out.strip() or 0) / 2**20)


if __name__ == "__main__":
    raise SystemExit(main())
