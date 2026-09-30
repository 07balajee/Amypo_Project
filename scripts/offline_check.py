"""Offline smoke test (CLAUDE.md §1.2, §13), run INSIDE the router container on the no-egress network:

    docker compose -f docker-compose.yml -f docker-compose.offline.yml exec -T router python - < scripts/offline_check.py

(`make offline-test` does the whole cycle.) Checks there is no route out, then that both services
answer from local models only. Exits non-zero on any failure. The full evals join this in M8.
"""
import sys

import httpx

failures: list[str] = []


def check(ok: bool, label: str) -> None:
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


for url in ("https://huggingface.co", "https://pypi.org", "http://1.1.1.1"):
    try:
        httpx.get(url, timeout=5)
        check(False, f"no egress to {url}")
    except httpx.HTTPError:
        check(True, f"no egress to {url}")

c = httpx.Client(timeout=120)
router = c.get("http://router:8000/api/v1/health").json()
check(router["status"] == "ok", f"router health ok ({router['components']})")
qa = c.get("http://qa:8001/api/v1/health").json()
check(qa["status"] == "ok", f"qa health ok ({qa['components']})")

r = c.post("http://router:8000/api/v1/route",
           json={"request_id": "offline-check", "query": "Define an operating system in one sentence."}).json()
check(r["routed_to"] == "local_model" and bool(r["response"]), f"route -> {r['routed_to']} ({r['latency_ms']} ms)")

a = c.post("http://qa:8001/api/v1/ask", json={"question": "How much is the hostel fee?"}).json()
check(not a["meta"]["abstained"] and bool(a["sources"]), f"ask answered with sources {[s['record_id'] for s in a['sources']]}")
u = c.post("http://qa:8001/api/v1/ask", json={"question": "Who won the 2022 football world cup?"}).json()
check(u["meta"]["abstained"] and not u["sources"], "unanswerable question abstains")

print(f"\n{'OFFLINE CHECK FAILED' if failures else 'OFFLINE CHECK PASSED'} ({len(failures)} failures)")
sys.exit(1 if failures else 0)
