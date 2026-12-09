# Harmony Memory Engine

Harmony learns useful information from conversations, applies it in future chats, updates it when circumstances change, and lets users inspect or forget memories. It uses FastAPI, LangGraph, SQLite, local embeddings, and Streamlit.

## Run the offline demo & UI

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m scripts.demo
.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py
```

The CLI demo and Streamlit UI **Offline Demo Mode** use scripted model responses and fresh temporary SQLite databases with zero external API calls. To connect Streamlit to a live backend (e.g., Gemini), configure `.env` from `.env.example`, start `.venv/Scripts/python.exe -m uvicorn app.main:app --reload`, and choose **Live FastAPI Backend (HTTP)** in the Streamlit sidebar.

See the [backend handoff](docs/handoff.md) for the Streamlit API, provider configuration, replay commands, benchmarks, and submission steps. The [evaluation reports](evaluation/reports/) include the complete `gemini-3.5-flash-lite` full-suite evaluation (`eval_all_20261209T053941.*`), historical runs, and the partial Groq pilot. Hosted and local LLM inference require explicit opt-in.
