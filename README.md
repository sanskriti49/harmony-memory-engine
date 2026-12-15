# Harmony Memory Engine

Harmony is a FastAPI and LangGraph memory layer for a chat assistant. It learns durable facts and preferences, recalls them across conversations, applies corrections, and lets users inspect or forget what was saved. SQLite stores per-profile memory, and MiniLM runs locally for semantic retrieval.

## Run locally

Install with Python 3.12. These commands use Windows PowerShell. On macOS or Linux, create the environment with `python3.12` and use `.venv/bin/python`.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1
```

The default Streamlit demo uses scripted replies and temporary storage per browser session. It works after installation with no provider key or model download.

1. Click **Try a running preference** to save kilometres.
2. Start a **New conversation** and ask “How far should I run today?”
3. Say “Actually, use miles for running distances from now on.” In **Saved memories**, confirm the new value and revision.
4. Ask “What do you remember about me?” then say “forget that” and answer the clarification if prompted. Inspect **Saved memories** to verify the deletion.

Run `.venv/Scripts/python.exe -m scripts.demo` for the same workflow in a terminal using the FastAPI routes. To attach a separately running API, start `.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`, then choose **FastAPI backend** under **Connection settings** in Streamlit. Configure the API through `.env.example`. The API defaults to scripted replies and downloads MiniLM weights on first use. Keep the API on loopback for review because callers supply their own profile IDs.

## How memory works

- **Retrieve.** Same-user, current and unexpired rows are scored with vectorized local embeddings. Explicit scopes describe the task where a note helps. Scoped matching combines semantics and slot wording, with no fixed activity taxonomy. Explicit current instructions take precedence over remembered defaults.
- **Learn and update.** The user-authored turn grounds each proposal. Scoped and named memories are checked against competing records, and uncertain changes are deferred. The repository rechecks durable text including nested metadata. Raw chat text stays in a bounded in-process transcript.
- **Forget.** Provenance narrows the candidate set. A dependent artifact must also match the authorized topic. Deletion removes the row and vectors, retires older volatile context, and guards against stale extraction commits and historical replay.

## Validation and limits

Run `.venv/Scripts/python.exe -m pytest -q` for offline regressions. Some tests use local MiniLM. Once the weights are cached, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` to prevent Hugging Face downloads. For a local performance run, use `.venv/Scripts/python.exe -m evaluation.run_eval --part latency`.

- In the December 11 offline audit, warm chat memory overhead measured **381.7 / 207.7 / 274.2 ms p95** at 10, 50 and 200 memories per profile. The 10-memory case exceeded the 300 ms target on that run. The benchmark used local MiniLM and scripted replies and measured the 39.0 s cold start separately. [Audit benchmark](evaluation/reports/eval_latency_20261211T135202.md)
- The last saved live Gemini run tested `53deda1`. It completed 8 of 9 scenarios and recorded 4 of 11 expected retrieval hits, one false positive and six successful pure-negative checks before an HTTP 503. Current model quality and the $0.02/user/month target at scale remain unverified. [Evaluation ledger](evaluation/reports/README.md)
- Sensitive-data filters are intentionally conservative. The local API demonstrates profile boundaries, and production operation would require authenticated identity. [Architecture](docs/architecture.md)

See the [handoff](docs/handoff.md) for the API, replay commands, and submission records.
