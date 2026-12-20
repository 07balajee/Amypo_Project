# AMYPO Local AI Platform — Technical Deep Dive & Study Guide

A complete technical walkthrough of how the platform works internally across **Infrastructure**, **PS1 (AI Request Router)**, **PS7 (Local DB Q&A + Placement + RAG)**, **RBAC & Auth**, **Ingestion**, and **Failure Handling**. Use this alongside [judge_qa_mobile.html](judge_qa_mobile.html) (mobile Q&A cards) and [footprint.md](footprint.md) (hardware benchmarks).

---

## 1. System Architecture & Data Flow

```mermaid
flowchart LR
    UI["Streamlit UI (:8501)<br/>Staff Dashboard + /chat"] -->|Bearer Token + Chat| QA["Q&A Service (:8001)"]
    UI -->|Staff Telemetry & Sim| Router["Router Service (:8000)"]
    QA -->|POST /api/v1/route| Router
    Router -->|HTTP /v1/chat/completions| Local["inference (:8081)<br/>Qwen2.5-1.5B Q4_K_M"]
    Router -->|HTTP + Sim RTT| Remote["remote-tier (:8082)<br/>Llama-3.2-3B Q4_K_M"]
    Router & QA -->|Embeddings| Embed["embedding (:8083)<br/>Qwen3-Embedding-0.6B"]
    QA -->|Optional Rerank| Rerank["reranker (:8084)<br/>Qwen3-Reranker-0.6B"]
    QA & Router --> MySQL[("MySQL 8.4 (:3307)<br/>amypo + amypo_ops")]
    QA --> Chroma[("ChromaDB<br/>/data/chroma")]
```

### Runtime Services (`docker-compose.yml`)

| Container | Port | Responsibility | Memory / Limits (from `docs/footprint.md`) |
|---|---|---|---|
| `inference` | `:8081` | Local LLM (`Qwen2.5-1.5B-Instruct Q4_K_M`, `-np 2`, `8192` total ctx = 2×4096) | 862 MB idle / 1,104 MB peak |
| `remote-tier` | `:8082` | Simulated cloud LLM (`Llama-3.2-3B-Instruct Q4_K_M`, `-np 1`, `4096` ctx) | 2,803 MB idle & peak |
| `embedding` | `:8083` | `Qwen3-Embedding-0.6B Q8_0` (`--embedding --pooling last`, 1024-dim) | 498 MB idle / 714 MB peak |
| `reranker` | `:8084` | `Qwen3-Reranker-0.6B Q8_0` (`--rerank`, disabled by default) | 576 MB idle / 660 MB peak |
| `mysql` | `:3307` (host) | `amypo` (college records/docs) & `amypo_ops` (telemetry/quota/threads) | Tuned: 64M buffer pool, perf schema & binlog OFF |
| `router` | `:8000` | PS1 Request Router API | FastAPI + scikit-learn + rank-bm25 |
| `qa` | `:8001` | PS7 Q&A, Auth, Chat & Placement API | FastAPI + ChromaDB + rapidfuzz + PyMySQL |
| `dashboard` | `:8501` | RBAC UI (`Overview & Telemetry`, `Simulator`, `/chat`) | Streamlit multipage + opaque `?sid=` session store |

- **Total model servers:** `4,739 MB` idle / `5,281 MB` peak (comfortably inside the 7,168 MB target / 8,192 MB system RAM budget).
- **Offline proof (`docker-compose.offline.yml`):** Sets `networks.amypo.internal: true`, blocking all internet egress. `scripts/offline_check.py` proves external URLs fail while `/route` and `/ask` continue working normally. Model GGUFs are downloaded and SHA-256 verified **only** inside `docker/llama.Dockerfile` at image build time.

---

## 2. PS1 — AI Request Router (`app/router/`)

Every `/api/v1/route` (and `/api/v1/route/stream`) request passes through 6 stages:

```
Request -> Validation & Rate Limit -> Thread History -> Complexity (<5 ms) -> Cache (L1/L2) -> Coalescer -> Decision Engine -> Executor (with 1 Re-plan) -> Logging
```

### 2.1 Request Sanitization & Rate Limiting
- **Validation (`app/router/schemas.py`):** Strips NUL and ASCII control characters, rejects empty queries and prompts over `12,000` chars (protecting the 4,096-token `llama.cpp` slots), and bounds `max_tokens` to `[1, 2048]` (`422` in ~45 ms).
- **Sliding-Window Rate Limiter (`app/core/rate_limit.py`):** Per-`user_scope` (or client IP when `"global"`), configured at `120 requests / 60 s` (`config.yaml`: `router.rate_limit`), returning HTTP `429` with `Retry-After`.

### 2.2 Complexity Scorer (`app/router/complexity.py`)
Runs in **< 5 ms** with zero model calls using 12 hand-engineered features fed into `StandardScaler` + `LogisticRegression(class_weight="balanced")`:
1. `log_tokens`, `sentences`
2. Question types: `type_low` (`what is/define/full form`), `type_mid` (`explain/how/list/summarize`), `type_high` (`why/compare/design/prove/derive/architecture/trade-offs`)
3. Domain signals: `code` (fences, keywords like `def`/`class`/languages), `math_words`, `num_density`
4. Structural cues: `multi_part` (`and`/`;`/numbered lists), `long_req` (`in detail`, `step by step`, word counts), `short_req` (`briefly`, `one-line`)
5. `faq_sim`: Max TF-IDF character n-gram (`3–5`) cosine similarity against known-easy FAQ questions & `past_queries`.

- **Hint blending:** If the caller sends `complexity_hint`, it blends:
  $$p_{\text{final}} = 0.6 \cdot \text{onehot}(\text{hint}) + 0.4 \cdot p_{\text{model}}$$
  (5-fold CV accuracy without hints on synthetic prompts: **98.5%**.)

### 2.3 Resource Monitor & Schmitt-Trigger Hysteresis (`app/core/monitor/`)
- `ResourceSampler` samples every **1 s** into an immutable `Snapshot`: live RAM & CPU from `psutil`, queue depth from `llama.cpp` Prometheus `/metrics` (`requests_processing + requests_deferred`), EWMA tokens/s ($\alpha = 0.2$), plus simulator overlays (`live` / `scenario` CSV trace / `manual`).
- **Hysteresis (`hysteresis.py`):** Continuous noisy metrics (`ram_available_mb`, `cpu_load_pct`, `bandwidth_kbps`) only flip feasibility after crossing the threshold by `margin_pct` (**10%**) for `samples` (**3**) consecutive readings:
  - Example (`remote_min_bw_kbps = 64`): feasible link drops to infeasible only after 3 samples `< 57.6 kbps`, and recovers only after 3 samples `>= 70.4 kbps`.
  - Result on `flapping.csv` (`58` ↔ `72` kbps every 10 s): **0 route flips** (vs 14 raw flips).

### 2.4 Two-Level Caching (`app/core/cache/`)
- **Key structure (`keys.py`):** `sha256(normalize(query)) | scope | index_version | tier` (with `messages` hash folded in when multi-turn/RAG prompts are supplied). `normalize()` applies NFKC, lowercase, punctuation removal, and whitespace collapse.
- **L1 (`ExactCache`):** O(1) ordered LRU (`max_entries=5000`, `ttl_hours=24`).
- **L2 (`SemanticCache`):** Embeds query with `Qwen3-Embedding-0.6B` and finds cosine similarity `>= 0.92` strictly within the same `user_scope` and `index_version`. Degrades cleanly to cache miss if the embedding server is down.
- **Admission guards:** Never caches truncated outputs (`finish_reason == "length"`), multi-turn raw threads, or `offline_fallback` messages; only returns hits whose stored `quality >= required`.

### 2.5 In-Flight Request Coalescing (`app/router/coalesce.py`) & Queue Overlay
Designed for 60-student classroom bursts where many students ask the same doubt before the cache warms:
- **Single-flight joining:** Concurrent exact matches (or same-scope semantic paraphrases with similarity `>= 0.92`) wait on the leader's `asyncio.Future` via `asyncio.shield` instead of hitting inference slots repeatedly.
- **Lazy embedding:** The first request pays **0 ms** embedding cost; embeddings are only computed when a second active peer is already waiting in the same scope.
- **`Executor.overlay_snapshot()`:** Overlays real-time in-process semaphore counts (`_inflight_local`, `_inflight_remote`) onto the 1 s `Snapshot` so 100 ms bursts see live queue saturation immediately.

### 2.6 Cost-Latency-Quality Decision Engine (`app/router/decision.py`)
Quality expectations (`required`: `low=1, medium=2, high=3`):
- `local_model` provides `{low: 3, medium: 2, high: 1}` at **0.00 INR** cost.
- `cloud_api` provides `{low: 3, medium: 3, high: 3}` at metered INR pricing (`0.25 / 1K in`, `1.0 / 1K out`, min `0.02 INR`).

**Feasibility gates:**
- `local_model`: `RAM >= 1500 MB`, `CPU < 90%`, `local_queue < 4`
- `cloud_api`: `BW >= 64 kbps`, `quota > 0`, circuit breaker not `open`, `remote_queue < 2`, and if `quota / daily_limit < 20%`, reserved strictly for `complexity == "high"`.

**Scarcity & Objective Function:**
$$\text{scarcity} = 1 + 2.0 \cdot \left(1 - \frac{\text{quota\_remaining}}{\text{daily\_limit}}\right)$$
$$\text{score}(c) = 1.0 \cdot (\text{price} \times \text{scarcity}) + 0.15 \cdot \text{latency\_s} + 5.0 \cdot \max(0, \text{required} - c.\text{quality})$$
Among feasible candidates meeting `required` (or highest quality if none reach `required`), lowest `score` wins. Every decision builds an audit `reasoning` string quoting the live numbers.

### 2.7 Execution, Timeouts, Circuit Breaker & Offline Fallback (`executor.py`, `breaker.py`, `fallback.py`)
- **Concurrencies:** `asyncio.Semaphore` caps `local: 2` (`-np 2`) and `remote: 1` (`-np 1`).
- **Dynamic timeouts:**
  - `local_timeout_s`: `clamp(prompt_tokens/40 + 2 * max_tokens / local_tps, 10 s, 25 s)`
  - `remote_timeout_s`: `clamp(rtt + prompt_tokens/30 + 2 * max_tokens / remote_tps, 12 s, 36 s)` (timeout covers slot wait + RTT + generation).
- **Context budget protection:** `fit_messages_to_context()` trims oldest non-system history pairs before inference so `messages + max_tokens` stays within the 4,096-token `llama.cpp` window.
- **Circuit Breaker (`breaker.py`):** Remote `timeout`/`unavailable` failures (`3` within `30 s`) open the breaker for `20 s`, then enter `half_open` allowing 1 trial request.
- **Single Re-plan & `OfflineFallback`:** If the chosen tier fails, `Executor` excludes it and runs `decide()` once more. If all model tiers fail, `OfflineFallback` runs BM25 + Jaccard-gated (`min_bm25=2.0`, `min_jaccard=0.55`) lookup over `past_queries` and FAQ chunks returning verified `[record_id]` citations — or a static retry notice (`OFFLINE_MESSAGE`), never fabricating.

### 2.8 Bounded Conversation Memory (`app/core/conversation.py`)
- Stores per-thread state (`summary`, `turns_json`, `entities_json`) in `amypo_ops.conversation_state`.
- **Per-thread async lock (`lock_for(cid)`):** Serializes concurrent writes to the same `conversation_id` so simultaneous requests never overwrite each other's turns.
- **Sliding window + rolling summary:** Keeps up to `6` recent turns (`<= 1,200` tokens). Older pairs pushed out of the window are compacted into a deterministic rolling summary (`<= 600` chars, zero LLM cost) preserving the initial topic anchor.

---

## 3. PS7 — Local Database Q&A, RAG & Placement (`app/qa/`)

```
Question -> Follow-up Rewriter -> IntentClassifier (Stage 1 Rules -> Stage 2 Embed LogReg)
  ├── Structured SQL Path -> RBAC (access.py) -> Parameterized SQL / Placement Engine -> Cited Answer
  │     └── If template missing -> DB-Context Synthesis (db_context.py + Verifier) or Document RAG
  ├── Knowledge (RAG) Path -> Quarantine Filter -> BM25 + Chroma RRF -> Router /route -> Per-Sentence Verifier -> Cited Answer or Abstain
  └── /chat Auto-Model Promotion -> Unhandleable Explain OR Open-Ended Model Answer (0 DB leakage)
```

### 3.1 Two-Stage Intent Classifier (`app/qa/classify.py`)
- **Entity Extraction:** Regex extraction for student IDs (`S\d{4}[A-Za-z]{2}\d{3}`), course codes (`[A-Za-z]{2,4}\d{3}`), `top N`, `record_kind` (`attendance`, `grade`, `cgpa`, `backlogs`, `schedule`, `skills`, `courses`, `companies`, `company_criteria`), and fuzzy `rapidfuzz` matching (`>= 82`) against `companies`.
- **Follow-up Rewriting (`rewrite_followup`):** Expands pronoun references (`"for it"`, `"that company"`, `"what about TCS Digital?"`) and short conceptual follow-ups (`"Tell me more"`) using persisted `conversation_state`.
- **Stage 1:** Priority-ordered rules (`out_of_scope` → `match_students` → `skill_gap` → `eligibility_check` → `_KNOWLEDGE_STRONG` → `record_lookup` catalogs/schedules/student records/cohort).
- **Stage 2:** Fallback `LogisticRegression` trained on embedded prototypes (`Qwen3-Embedding-0.6B`), thresholding at probability `>= 0.45`.

### 3.2 Access Control & Parameterized SQL (`app/qa/structured/`)
- **Never LLM-generated SQL:** Every SQL query is a fixed parameterized statement (`?` placeholders) in `sql_templates.py`, `eligibility.py`, `matching.py`, `skill_gap.py`, and `companies.py`.
- **RBAC (`access.py`):**
  - `student` sees **only** their own rows (`attendance`, `grades`, `students`, `student_skills`, personal `eligibility`, `skill_gap`) + public PII-free catalogs (`courses`, `schedules`, `companies`, `company_criteria`). Asking about peers, cohort aggregates, or `match_students` returns `"I can only share your own records."`.
  - `staff` can query any student ID, cohort lookups, placement matching, and admin endpoints.

### 3.3 Deterministic Placement Engine (`eligibility.py`, `matching.py`, `skill_gap.py`)
Why deterministic SQL instead of RAG? Vector similarity cannot enforce numeric cutoffs (`74.9% < 75.0%`, `1 > 0` backlogs).
- **Eligibility:** Checks (1) `dept` in `eligible_depts_json`, (2) `cgpa >= min_cgpa`, (3) `backlogs <= max_backlogs`, (4) average attendance `>= min_attendance`, (5) each required skill `proficiency >= min_proficiency`. Returns criterion-by-criterion pass/fail with `record_id`s.
- **Staff Ranking (`match_students`):** Filters strictly eligible students, then scores 0–100:
  $$\text{score} = \frac{100}{\sum w_i}\left(40 \cdot \text{skill\_cov} + 25 \cdot \frac{\text{cgpa}}{10} + 20 \cdot \frac{\text{coding}}{100} + 15 \cdot \frac{\text{projects}}{\max(\text{projects}, 6)}\right)$$
  Also lists **near misses** (students failing exactly 1 criterion) with their gap.
- **Skill Gap:** Computes `required - owned` proficiencies and joins `module_skill_map` ordered by weight to recommend concrete bootcamps/courses.
- **Incremental Company Ingestion (ADR-2, `companies.py`):** Staff-only `POST /api/v1/admin/companies` parses a JD into a draft (`confirm=false`), normalizes skills via embeddings, and on `confirm=true` upserts DB rows + calls `retriever.add_chunks()` and `classifier.update_companies()` live with zero downtime.

### 3.4 Hybrid Retrieval, Quarantine & Grounding Verification (`retrieval/`, `grounding/`)
- **Ingestion & Chunking (`app/ingest/`):** Markdown, DOCX, and PDF (`pdf.py` promotes bold/larger-font lines to `#`/`##` headings so syllabus units stay grouped) split into `~350`-token chunks with `60`-token overlap (`doc_id#c{n}`).
- **Quarantine (`quarantine.py`):** Load-time regex detector strips prompt-injection chunks (e.g. `notice_hostel_w32#c3`) *before* indexing/retrieval and reports them in `/api/v1/health`.
- **Hybrid RRF (`retriever.py`, `fuse.py`):** Retrieves top-20 BM25 + top-20 Chroma cosine (degrading smoothly to BM25-only while background embedding builds or if embedder fails) and fuses with Reciprocal Rank Fusion:
  $$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{Vec}\}} \frac{1}{60 + \text{rank}_r(d)}$$
  Takes top-4 chunks (`<= 1,400` tokens). `rerank: false` by default because `Qwen3-Reranker-0.6B` adds `13.1 s` CPU p50 latency.
- **Citation Verifier (`verify.py`):** Drops any generated sentence unless it (1) cites a valid `[S#]`, (2) has cosine `>= 0.55` OR content-word overlap `>= 0.60` with the cited chunk, and (3) every number/date/percent appears verbatim in the cited chunk.
- **Confidence (`confidence.py`):** `0.4 * s_ret + 0.4 * s_sup + 0.2 * s_kept`; abstains below `0.35`. SQL answers with rows score `>= 0.95`. On router outage, Q&A falls back to a cited extractive snippet.

### 3.5 Fallback Hierarchy for `/api/v1/ask` vs `/api/v1/chat`
1. **DB-Context Synthesis (`db_context.py`):** If an authorized query has no hardcoded SQL template (e.g., exam lookup by course name `"Java Programming"`), Python collects RBAC-scoped `[S#]` DB passages and calls `answer_over_passages()` so the model synthesizes an answer verified against real `record_id`s.
2. **Interactive Chat (`/api/v1/chat` & `/api/v1/chat/stream`):**
   - Cohort/placement-outcome/unlisted campus gaps and assignment-writing requests stay in Q&A (`0 INR`, explicit explanation, never sent to `cloud_api`).
   - Open-ended study/conceptual/interview-prep queries promote to the Router LLM (`fallback_to_model: True`), injecting matched company DB criteria when relevant.

---

## 4. Security, RBAC & UI Architecture (`app/core/auth.py`, `app/dashboard/app.py`)

- **Stateless Signed Tokens (`auth.py`):** `POST /api/v1/auth/login` verifies credentials against `amypo.users` + `AuthConfig` passcodes (`AUTH__SECRET`), returning an HMAC-SHA256 signed Bearer token (`sub`, `role`, `sid`, `exp`).
- **API Enforcement:**
  - `AUTH__ENFORCE_ADMIN_RBAC=true` in Docker blocks unauthenticated (`401`) and student (`403`) access on `/api/v1/admin/{simulate,decisions,telemetry,reindex,companies}`.
  - `/api/v1/chat` and `/api/v1/chat/stream` require a valid Bearer token for both students and staff and bind identity from the token (preventing ID spoofing).
- **UI Role Separation (`app/dashboard/app.py`):**
  - **Students:** `st.navigation` mounts **only** `/chat` (locked user badge). Overview & Simulator are completely absent.
  - **Staff:** `st.navigation` mounts `Overview & Telemetry` (`/overview`), `Simulator` (`/simulator`), and `/chat`.
  - **Browser Refresh Persistence:** Generates an opaque 192-bit `?sid=...` stored in a local SQLite UI session DB (`amypo_ui_sessions.sqlite`) holding the token and `chat_conv_id`, re-validating HMAC signature on `F5` and hydrating chat turns from `ConversationStore`.

---

## 5. Key Files & Quick Commands Reference

| Component | Key File(s) |
|---|---|
| Config & Settings | [config.yaml](../config.yaml), [app/core/config.py](../app/core/config.py) |
| Router Service | [app/router/api.py](../app/router/api.py), [decision.py](../app/router/decision.py), [executor.py](../app/router/executor.py), [complexity.py](../app/router/complexity.py), [coalesce.py](../app/router/coalesce.py), [fallback.py](../app/router/fallback.py) |
| Cache, Monitor & Auth | [app/core/cache/](../app/core/cache/semantic.py), [hysteresis.py](../app/core/monitor/hysteresis.py), [conversation.py](../app/core/conversation.py), [auth.py](../app/core/auth.py), [rate_limit.py](../app/core/rate_limit.py) |
| Q&A & Placement | [app/qa/api.py](../app/qa/api.py), [classify.py](../app/qa/classify.py), [pipeline.py](../app/qa/pipeline.py), [verify.py](../app/qa/grounding/verify.py), [sql_templates.py](../app/qa/structured/sql_templates.py), [db_context.py](../app/qa/structured/db_context.py), [eligibility.py](../app/qa/structured/eligibility.py), [matching.py](../app/qa/structured/matching.py) |
| Dashboard UI | [app/dashboard/app.py](../app/dashboard/app.py) |
| Eval & Reports | [app/eval/reports/router_report.md](../app/eval/reports/router_report.md), [qa_report.md](../app/eval/reports/qa_report.md) |

```bash
docker compose up --build          # Start full stack (:8000, :8001, :8501)
.venv/Scripts/python.exe -m pytest -q   # Full unit/contract/scenario/adversarial suite (294 tests)
.venv/Scripts/ruff.exe check app tests scripts
make offline-test                  # Verify zero external internet dependency
```
