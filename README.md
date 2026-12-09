# Harmony Memory Engine

A stateful, privacy-aware long-term memory layer for conversational AI — built from first principles with **FastAPI**, **LangGraph**, **SQLite**, local **Sentence Transformers (`all-MiniLM-L6-v2`)**, and **Streamlit**.

Harmony automatically extracts durable user facts and preferences across independent conversations, retrieves only context-relevant memories within strict latency and token budgets, safeguards updates against cross-entity corruption, enforces privacy/guest boundaries, and supports verifiable conversational forgetting (`"forget that"`).

---

## Core Engineering Highlights

- **Asynchronous extraction, zero-blocking chat**: Retrieval and response generation run synchronously; structured extraction, reconciliation, and atomic SQLite writes execute in a background worker (`extraction_mode="background"`).
- **Context-aware hybrid retrieval (`<152 ms` p95 chat overhead at 200 memories)**: Combines vectorized NumPy cosine similarity (`all-MiniLM-L6-v2`) with precompiled domain/intent gating (`coding`, `weight`, `volume`, `temperature`, `distance`, `food`, `travel_local`, `business`, `writing`) and bounded standing preferences — without globally lowering similarity thresholds or triggering intrusive personalization.
- **Verified mutation safety**: `_verify_mutation_target` validates LLM-proposed updates against entity names, sibling slots, unit/coding dimensions, and user-grounded evidence (`inconsistent_target` / `ambiguous_target`), preferring safe no-ops or clarification over corrupting unrelated memories.
- **Privacy & deletion guarantees**: Enforces `user_id` isolation in parameterized SQL with optimistic concurrency (`revision`), blocks sensitive categories (health, financial, religion, children, credentials) at write time, supports sticky `guest:true` threads and per-thread opt-out, and retires short-term context plus pending jobs upon deletion so forgotten facts cannot resurrect.
- **No black-box memory frameworks**: All extraction, reconciliation, retrieval, forgetting, and evaluation logic is custom-built and auditable.

---

## Architecture at a Glance

```text
User turn ──▶ FastAPI / Assistant (LangGraph)
                  ├─▶ Guest / Opt-out / Clarification routing (thread checkpointer)
                  ├─▶ Hybrid Retrieval (SQLite user scope + MiniLM + intent gates)
                  ├─▶ Response LLM (topical + standing memories under 350-tok budget)
                  └─▶ Background Worker (async): Extract ─▶ Policy/Grounding ─▶ Reconcile ─▶ Atomic SQLite Commit
```

See [docs/handoff.md](docs/handoff.md) for the complete technical handoff and [docs/architecture.md](docs/architecture.md) for the initial system design.

---

## Verified Evaluation & Performance

| Dimension | Measured Result | Reference |
|---|---|---|
| **Offline Automated Suite** | **134 passed** (unit, isolation, lifecycle, target guards, MiniLM retrieval, API contracts) | `pytest -q` |
| **Warm Chat Memory Overhead (`n=10 / 50 / 200`)** | **119.8 / 145.2 / 151.7 ms** p95 (`245.3 ms` p99 at `n=200`, isolated offline) | [eval_latency_20261209T061336.md](evaluation/reports/eval_latency_20261209T061336.md) |
| **Warm Retrieval Latency (`n=10 / 50 / 200`)** | **25.3 / 110.5 / 127.0 ms** p95 (`HF_HUB_OFFLINE=1`) | [eval_latency_20261209T061336.md](evaluation/reports/eval_latency_20261209T061336.md) |
| **Gemini Baseline (`gemini-3.5-flash-lite`)** | **12/13** expected retained, **16/18** excluded, **22/25** synthetic, **0** leaks/errors (`85` calls) | [eval_all_20261209T053941.md](evaluation/reports/eval_all_20261209T053941.md) |
| **Uncached Paid Monthly Cost (est.)** | **\$0.0207–\$0.0243 / user / month** (assuming 60 turns/mo; **\$0** on Gemini Free Tier) | [docs/handoff.md](docs/handoff.md) |

> **Note:** Latest corrective fixes (mutation target verification, scoped forgetting, and batched retrieval) are verified across all **134** offline tests and isolated MiniLM benchmarks; a bounded **18-request** live Gemini regression runner ([scripts/targeted_eval.py](scripts/targeted_eval.py)) is ready and awaits explicit API authorization.

---

## Quickstart (Windows PowerShell)

No API keys are required to run tests, the scripted lifecycle demo, the latency benchmark, or the Streamlit offline UI.

```powershell
# 1. Create virtual environment and install dependencies (Python 3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run the full offline test suite
.\.venv\Scripts\python.exe -m pytest -q

# 3. Run the seeded end-to-end lifecycle CLI demo (learn -> retrieve -> update -> forget -> user isolation)
.\.venv\Scripts\python.exe -m scripts.demo

# 4. Launch the interactive Streamlit UI (defaults to Offline Demo Mode)
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py
```

### Live LLM Mode (Gemini / Configurable Provider)

1. Copy `.env.example` to `.env` and configure `GEMINI_API_KEY` (or your provider key) and model settings.
2. Start the FastAPI backend:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
3. In the Streamlit sidebar, switch to **Live FastAPI Backend (HTTP)** (and optionally set `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` once `all-MiniLM-L6-v2` weights are cached locally).

---

## REST API Surface

| Endpoint | Purpose |
|---|---|
| `POST /threads` | Create a new user-scoped conversation thread |
| `POST /chat` | Send a message (`user_id`, optional `thread_id`, `guest:true`) and receive response + `trace_id` |
| `GET /threads/{id}/clarification` | Poll pending conversational ambiguity options (`1..n`, `all`, `none`) |
| `POST /threads/{id}/memory-opt-out` | Disable memory and purge conversation-provenance memories |
| `GET /users/{user_id}/memories` | List active user-scoped memories (`canonical_key`, `value`, `revision`, `expires_at`) |
| `DELETE /users/{user_id}/memories/{memory_id}` | Delete a single memory and retire matching short-term/queued state |
| `DELETE /users/{user_id}/memories` | Bulk-delete all memories and checkpoints for a user |
| `GET /users/{user_id}/traces/{trace_id}` | Inspect retrieval scores, active revisions, privacy rejections, and extraction status |
| `GET /users/{user_id}/jobs` | Monitor background extraction job state (`done`, `failed`, `cancelled`) |
| `GET /config` | View active provider, stage models, and extraction mode |
| `POST /admin/flush` | Wait for queued background extraction jobs (demo/testing) |

---

## Repository Structure

```text
harmony-memory-engine-main/
├── app/
│   ├── api/            # FastAPI endpoints and request/response schemas
│   ├── graph/          # LangGraph assistant orchestration and replay harness
│   ├── llm/            # Provider-agnostic adapters (Gemini, Groq, Mock) + request budget guard
│   ├── memory/         # Extraction, grounding/privacy policy, reconciliation, hybrid retrieval, forgetting
│   ├── storage/        # Transactional SQLite repository with optimistic concurrency and user isolation
│   ├── config.py       # Pydantic environment configuration
│   ├── main.py         # FastAPI application entrypoint
│   └── service.py      # Shared dependency composition root
├── ui/                 # Streamlit app with Offline Demo Mode and Live FastAPI HTTP client
├── evaluation/         # Chronological replay harness, metrics, frozen annotations, and preserved reports
├── scripts/            # CLI lifecycle demo (demo.py), smoke check (smoke_gemini.py), targeted eval runner
├── tests/              # 134 deterministic offline tests
├── docs/               # Architecture proposal (architecture.md) and technical handoff (handoff.md)
└── sessions/           # Unedited coding-agent session logs
```

---

## Additional Benchmarks & Documentation

- **Isolated local latency benchmark**:
  ```powershell
  $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
  .\.venv\Scripts\python.exe -m evaluation.run_eval --part latency
  ```
- **Documentation & Reports**: [docs/handoff.md](docs/handoff.md) · [docs/architecture.md](docs/architecture.md) · [evaluation/reports/README.md](evaluation/reports/README.md)
