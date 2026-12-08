# Harmony Memory Engine

A stateful, privacy-aware memory layer for an AI assistant.

## Project Structure

```text
harmony-memory-engine/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI application & health endpoint
│   ├── config.py        # Environment-based configuration
│   ├── api/             # REST API routes (planned)
│   ├── graph/           # LangGraph workflow & routing (planned)
│   ├── memory/          # Extraction, retrieval, reconciliation (planned)
│   ├── storage/         # SQLite persistence (planned)
│   └── llm/             # Configurable LLM provider abstraction (planned)
├── ui/                  # Streamlit demo interface (planned)
├── data/                # Local SQLite database & dataset
├── evaluation/          # Evaluation scripts & benchmarks (planned)
├── tests/               # Pytest suite
├── docs/                # Architecture & design docs
├── sessions/            # Coding-agent session exports
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)

1. **Create and activate the virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```

4. **Run the FastAPI server:**
   ```powershell
   uvicorn app.main:app --reload
   ```
   Health check: `http://127.0.0.1:8000/health`

5. **Run tests:**
   ```powershell
   pytest
   ```
