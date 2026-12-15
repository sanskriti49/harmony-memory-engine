# Harmony Memory Engine

Harmony is a FastAPI and LangGraph memory layer for a chat assistant. It learns durable user facts and preferences, retrieves relevant memories across independent conversations, validates updates safely, enforces privacy and guest boundaries, and supports inspection and conversational forgetting (`"forget that"`). SQLite stores user-scoped memory, and `all-MiniLM-L6-v2` runs locally for semantic retrieval.

## Run locally

Install with Python 3.12 (commands use Windows PowerShell; on macOS/Linux, create `.venv` with `python3.12` and run `.venv/bin/python`).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1
```

The default Streamlit demo runs scripted replies against temporary per-session storage with no API key or model download required.

1. Click **Try a running preference** to store kilometres.
2. Start a **New conversation** and ask: *"How far should I run today?"*
3. Say: *"Actually, use miles for running distances from now on."* Confirm the updated value and revision in **Saved memories**.
4. Ask *"What do you remember about me?"*, then say *"forget that"* (answer any clarification prompt) and check **Saved memories** to verify removal.

Run `.venv/Scripts/python.exe -m scripts.demo` for the same flow via the terminal. For HTTP mode, copy `.env.example` to `.env`, keep FastAPI on loopback (callers pass `user_id` directly), start the server, and choose **FastAPI backend** in Streamlit **Connection settings**:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## How memory works

- **Retrieve:** Active, unexpired, same-user records are scored with vectorized local embeddings (`content` + `applies_when` scope + slot overlap), without fixed domain taxonomies. Explicit current-turn instructions override remembered defaults.
- **Learn and update:** Fresh user-authored text grounds each atomic proposal. `_verify_mutation_target` and EOL status repair reject mismatched aliases and preserve unrelated siblings. External adjudication runs outside `user_lock` under SQLite optimistic concurrency (`revision`).
- **Forget and privacy:** Sensitive categories (health, finances, religion, children, credentials) are blocked across values and nested metadata. Sticky `guest:true` threads and `/memory-opt-out` block persistence, and deletion retires short-term context plus pending SQLite extraction jobs to prevent resurrection.

## REST API

- `POST /threads` — create a user-scoped thread
- `POST /chat` — send a message (`user_id`, optional `thread_id`, `guest:true`) and receive reply, status, and `trace_id`
- `GET /threads/{id}/clarification` — fetch active disambiguation options (`1..n`, `all`, `none`)
- `POST /threads/{id}/memory-opt-out` — disable saving and delete conversation-provenance memories
- `GET /users/{user_id}/memories` — list active user memories (`key`, `value`, `kind`, `revision`, `expires_at`, `applies_when`)
- `DELETE /users/{user_id}/memories/{memory_id}` — delete one memory and retire matching short-term/queued state
- `DELETE /users/{user_id}/memories` — bulk-delete all memories and checkpoints for a user
- `GET /users/{user_id}/traces/{trace_id}` — inspect retrieval scores, revisions, rejections, and job status
- `GET /users/{user_id}/jobs` — inspect SQLite extraction job status (`pending`, `running`, `done`, `failed`, `cancelled`)
- `GET /config` and `POST /admin/flush` — inspect active provider config and wait for local queued extraction

## Validation and limits

Run the offline suite with cached MiniLM weights (`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`):

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.run_eval --part latency
```

- **Offline tests:** **202 passed** (`pytest -q`).
- **Local latency (`all-MiniLM-L6-v2`, scripted reply, worker stopped on reply path):**
  - Clean Dec 15 run (`f5f1e20`, `tracked changes: False`, `93.7 s` cold MiniLM load): warm retrieval p95 = **31.1 / 69.3 / 144.2 ms**; warm chat overhead p95 = **377.1 / 423.8 / 288.0 ms** at 10, 50, and 200 memories (`n=10` and `n=50` saw warm-up spikes over 300 ms; `n=200` stayed within 300 ms). [Dec 15 benchmark](evaluation/reports/eval_latency_20261215T094526.md)
  - Earlier baselines measured **164.7 / 183.2 / 270.0 ms p95** on `ba7aac0` ([Dec 9 benchmark](evaluation/reports/eval_latency_20261209T140002.md)) and **381.7 / 207.7 / 274.2 ms p95** on [Dec 11](evaluation/reports/eval_latency_20261211T135202.md).
- **Live Gemini baseline & limits:** Last live Pass 2 evaluation (`53deda1`) completed 8/9 scenarios before an HTTP 503 (`4/11` expected retrieval hits, `1` false positive, `6/6` negative exclusions, `0` leaks). Current post-audit fixes are verified offline; uncached list-price scaling under `$0.02/user/month` remains unverified. Privacy rules are English-centric, and local API routes trust caller-supplied `user_id` until wrapped by production auth.

See [evaluation ledger](evaluation/reports/README.md), [architecture](docs/architecture.md), and [handoff](docs/handoff.md) for details and session archives under `sessions/`.
