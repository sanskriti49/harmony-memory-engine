# Harmony Memory Engine

A persistent, privacy-aware memory layer for a chat assistant: it learns what is
worth remembering, uses it in later conversations, updates it when things change,
and forgets on request ("forget that"), with LangGraph orchestration and a FastAPI API.

Start with **[docs/handoff.md](docs/handoff.md)**: architecture, guarantees, measured results and known weaknesses.

## Setup (Linux/macOS; Windows: `.venv\Scripts\Activate.ps1`)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # set LLM_PROVIDER / LLM_MODEL; export GROQ_API_KEY (or OPENAI_API_KEY)
```

## Run

```bash
uvicorn app.main:app --reload                      # API, see docs/handoff.md section 4
python -m scripts.demo                             # 7-step end-to-end demo via the API
pytest -q                                          # deterministic + mocked-provider tests
python -m evaluation.run_eval --provider groq --model openai/gpt-oss-120b --part all
```

## Layout

```text
app/
  main.py               FastAPI routes (chat, threads, memories, traces, jobs)
  service.py            composition root shared by API, demo and evaluation
  graph/assistant.py    LangGraph StateGraph, interrupt/resume clarification
  graph/replay.py       replays recorded conversations through the same graph
  memory/engine.py      MemoryEngine: write pipeline stages, background worker, deletion
  memory/extraction.py  structured extraction prompt + schemas, slot adjudication
  memory/reconcile.py   deterministic validation/reconciliation of proposals
  memory/privacy.py     persistent-memory privacy gate
  memory/retrieval.py   hybrid retrieval + traces
  memory/forgetting.py  conversational deletion target resolution
  memory/intents.py     rule-based memory-command router
  storage/sqlite_repo.py transactional SQLite store, guarded writes, tombstones
  llm/                  provider interface, OpenAI-compatible client, scripted mock
evaluation/             harness, annotations, real-model runner, reports/
data/conversations.jsonl supplied dataset
```
