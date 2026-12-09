# Harmony Memory Engine

Harmony is a FastAPI and LangGraph memory layer for conversational assistants. It learns durable facts from user turns, retrieves relevant notes across conversations, updates existing facts, and supports inspection and conversational deletion. SQLite stores per-user memory, and MiniLM runs locally for retrieval.

## Run locally

Use Python 3.12 and the existing virtual environment, or install from `requirements.txt`. For offline validation with cached MiniLM:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:LLM_PROVIDER = 'mock'
$env:LLM_ALLOW_INFERENCE = 'false'
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m scripts.demo
.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py
```

The Streamlit page opens in the scripted offline demo. Use a new conversation to see a learned preference carry over. The memory and trace panels show the active revision, applicability, deletion controls and retrieval reasons.

## How memory works

- **Retrieve.** Same-user, current and unexpired rows are scored with vectorized local embeddings. Explicit scopes describe the task where a note helps. Scoped matching combines semantics and slot wording, with no fixed activity taxonomy. Explicit current instructions take precedence over remembered defaults.
- **Learn and update.** The user-authored turn grounds each proposal. Scoped and named memories are checked against competing records, and uncertain changes are deferred. The repository rechecks durable text including nested metadata. Raw chat text stays in a bounded in-process transcript.
- **Forget.** Provenance narrows the candidate set. A dependent artifact must also match the authorized topic. Deletion removes the row and vectors, retires older volatile context, and guards against stale extraction commits and historical replay.

## Validation

The corrective branch passed **171 offline tests**, including **21 independent development cases** and **12 frozen challenge cases**. The Streamlit browser smoke passed learning, retrieval in a new thread, update, trace inspection and deletion. The unchanged supplied-data checks expose a legacy retrieval trade-off. The same unscoped historical snapshots produced **4/7 positive hits**, compared with **6/7** at the corrective baseline. Both revisions passed **4/4 negative controls**.

The [engineering report](evaluation/reports/generalization_corrective_pass.md) records the isolated latency results, privacy counts, scripted replay outcomes, paid cost projection and pending bounded real-model evaluation. The [historic Gemini report](evaluation/reports/eval_all_20261209T053941.md) tested an earlier revision. This corrective pass used no live model inference.

See the [architecture](docs/architecture.md) and [handoff](docs/handoff.md) for local setup, API contracts, offline replay, and the boundaries of privacy, identity and deletion.
