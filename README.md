# Harmony Memory Engine

Harmony is a stateful, privacy-aware memory layer for a chat assistant built with **FastAPI**, **LangGraph**, **SQLite**, local **Sentence Transformers (`all-MiniLM-L6-v2`)**, and **Streamlit**. It learns durable user facts and preferences across independent conversations, retrieves relevant context within latency and token budgets, safeguards updates against cross-entity corruption, enforces privacy and guest boundaries, and supports verifiable conversational forgetting (`"forget that"`).

---

## Architecture at a Glance

```text
User turn ──▶ FastAPI / Assistant (LangGraph)
                  ├─▶ Guest / Opt-out / Clarification routing (thread checkpointer)
                  ├─▶ Vectorized Hybrid Retrieval (SQLite user scope + MiniLM + applies_when)
                  ├─▶ Response LLM (topical + standing memories, explicit current override)
                  └─▶ Background Worker (SQLite queue): Extract ─▶ Policy/Grounding ─▶ Reconcile ─▶ Atomic SQLite Commit
```

- **Retrieve:** Active, unexpired, same-user records are scored using vectorized local `all-MiniLM-L6-v2` embeddings (`content` + `applies_when` applicability scope + slot overlap), with no fixed activity taxonomy and explicit current-turn instructions taking precedence over remembered defaults.
- **Learn & Update:** Fresh user-authored text grounds each atomic proposal (`ADD`, `UPDATE`, `MERGE`, `DELETE`). `_verify_mutation_target` and EOL lifecycle repairs protect unrelated siblings and prevent stale/wrong-alias overwrites. External adjudication runs outside `user_lock`, backed by SQLite optimistic concurrency (`revision`).
- **Forget & Privacy:** User-scoped parameterized SQLite rejects sensitive categories (health, finances, religion, children, credentials) across values and nested metadata, supports sticky `guest:true` threads and `/memory-opt-out`, and retires short-term context plus pending jobs on deletion so forgotten facts cannot resurface.

---

## Quickstart (Windows PowerShell)

Install with Python 3.12 (on macOS/Linux, create `.venv` with `python3.12` and use `.venv/bin/python`). The default Streamlit UI runs scripted demo responses with temporary storage per browser session and requires no API key or weight downloads.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1
```

1. Click **Try a running preference** to save kilometres.
2. Start a **New conversation** and ask: *"How far should I run today?"*
3. Say: *"Actually, use miles for running distances from now on."* Confirm the updated value and revision under **Saved memories**.
4. Ask *"What do you remember about me?"*, then say *"forget that"* (answer clarification if prompted) and confirm deletion in **Saved memories**.

Run the scripted FastAPI lifecycle demo in a terminal:

```powershell
.\.venv\Scripts\python.exe -m scripts.demo
```

### FastAPI HTTP Mode & Live LLM Configuration

1. Copy `.env.example` to `.env` and configure provider settings (e.g., `GEMINI_API_KEY`, `LLM_PROVIDER=gemini`, `LLM_ALLOW_INFERENCE=true`) — defaults use `LLM_PROVIDER=mock`.
2. Start FastAPI on loopback (callers pass `user_id` directly for local evaluation):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
3. In Streamlit, switch **Connection settings** from **Offline demo** to **FastAPI backend**. Once MiniLM weights are cached, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` to run completely offline.

---

## REST API Surface

| Endpoint | Purpose |
|---|---|
| `POST /threads` | Create a new user-scoped conversation thread |
| `POST /chat` | Send a turn (`user_id`, optional `thread_id`, `guest:true`) and receive reply, status, and `trace_id` |
| `GET /threads/{id}/clarification` | Fetch active disambiguation options (`1..n`, `all`, `none`) |
| `POST /threads/{id}/memory-opt-out` | Disable persistence and delete conversation-provenance memories |
| `GET /users/{user_id}/memories` | List active user memories (`key`, `value`, `kind`, `revision`, `expires_at`, `applies_when`) |
| `DELETE /users/{user_id}/memories/{memory_id}` | Delete a single memory and retire matching short-term/queued state |
| `DELETE /users/{user_id}/memories` | Bulk-delete all memories and checkpoints for a user |
| `GET /users/{user_id}/traces/{trace_id}` | Inspect retrieval scores, active revisions, privacy rejections, and extraction status |
| `GET /users/{user_id}/jobs` | Monitor background SQLite extraction jobs (`pending`, `running`, `done`, `failed`, `cancelled`) |
| `GET /config` | View active provider, stage models, and extraction mode |
| `POST /admin/flush` | Drain pending local extraction jobs |

---

## Validation & Limits

Run offline tests (uses local MiniLM where marked; mock/scripted HTTP elsewhere):

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.run_eval --part latency
```

- **Offline Test Suite:** **202 passed** (`pytest -q`, covering isolation, OCC concurrency, non-blocking `user_lock`, EOL lifecycle repair, sibling selection, privacy/UUID scanning, API contracts, and UI client behavior).
- **Local Latency (`all-MiniLM-L6-v2`, scripted reply, stopped extraction worker on reply path):**
  - Clean Dec 15 run (`f5f1e20`, `tracked changes: False`, `93.7 s` cold MiniLM load): warm retrieval p95 = **31.1 / 69.3 / 144.2 ms**, warm chat overhead p95 = **377.1 / 423.8 / 288.0 ms** at `n=10 / 50 / 200` (`n=10` and `n=50` saw warm-up spikes above 300 ms while `n=200` stayed within 300 ms; [eval_latency_20261215T094526.md](evaluation/reports/eval_latency_20261215T094526.md)).
  - Prior clean baseline on `ba7aac0`: warm chat overhead p95 = **164.7 / 183.2 / 270.0 ms** at `n=10 / 50 / 200` ([eval_latency_20261209T140002.md](evaluation/reports/eval_latency_20261209T140002.md)); Dec 11 audit: **381.7 / 207.7 / 274.2 ms** ([eval_latency_20261211T135202.md](evaluation/reports/eval_latency_20261211T135202.md)).
- **Live Gemini Runs & Cost:** Last live Pass 2 evaluation (`53deda1`) completed 8/9 synthetic scenarios before an HTTP 503 (`4/11` expected retrieval hits, `1` false positive, `6/6` pure-negative exclusions, `0` leaks). Current post-audit improvements are verified offline; uncached list-price scaling under `$0.02/user/month` remains unverified. See [evaluation/reports/README.md](evaluation/reports/README.md) and [docs/handoff.md](docs/handoff.md).
- **Boundaries:** Keyword/lexicon privacy guards are conservative and English-centric; local API trusts caller-supplied `user_id` and requires server-side authentication before public deployment. See [docs/architecture.md](docs/architecture.md) and [docs/handoff.md](docs/handoff.md).

---

## Repository Structure

```text
harmony-memory-engine-main/
├── app/
│   ├── graph/          # LangGraph assistant routing, interrupts, and dataset replay
│   ├── llm/            # Provider adapters (Gemini, Groq, Mock, OfflineDemo) + RequestBudget
│   ├── memory/         # Extraction, privacy policy, reconciliation, retrieval, forgetting
│   ├── storage/        # Transactional SQLite repository with OCC and user isolation
│   ├── config.py       # Pydantic environment configuration
│   ├── main.py         # FastAPI router and ASGI app entrypoint
│   └── service.py      # Shared dependency wiring
├── ui/                 # Streamlit app, API client, and offline demo backend
├── evaluation/         # Chronological replay harness, metrics, annotations, and preserved reports
├── scripts/            # CLI lifecycle demo and bounded evaluation runners
├── tests/              # 202 automated offline tests
├── docs/               # Architecture proposal (architecture.md) and technical handoff (handoff.md)
└── sessions/           # Unedited coding-agent session logs
```
