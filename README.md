# Harmony Memory Engine

Harmony learns useful information from conversations, applies it in future chats, updates it when circumstances change, and lets users inspect or forget memories. It uses FastAPI, LangGraph, SQLite, and local embeddings.

## Run the offline demo

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m scripts.demo
.venv/Scripts/python.exe -m pytest -q
```

The demo uses scripted model responses and a fresh temporary database. It exercises learning, cross-conversation personalization, correction, clarification, forgetting, and user isolation.

See the [backend handoff](docs/handoff.md) for the Streamlit API, provider configuration, replay commands, benchmarks, and submission steps. The [evaluation reports](evaluation/reports/) retain the historical runs and the partial Groq pilot. Hosted and local LLM inference require explicit opt-in.
