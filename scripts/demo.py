"""End-to-end demo through the HTTP API (FastAPI TestClient, fresh temp database).

    python -m scripts.demo          # scripted, offline
    python -m scripts.demo --live   # uses explicitly enabled provider settings

Shows: learn a preference -> use it in a new conversation -> correct it ->
retrieve the updated value -> forget it conversationally -> verify it is gone ->
another user cannot see or delete it.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.llm.mock import ScriptedLLM
from app.service import build_services


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run with configured provider and explicit inference permission")
    with tempfile.TemporaryDirectory(prefix="harmony-demo-") as folder:
        demo(Path(folder), live=parser.parse_args().live)


def demo(tmp: Path, *, live: bool) -> None:
    local = {} if live else {"llm_provider": "mock", "llm_model": "", "embedding_model": "hashing",
                             "extraction_mode": "sync"}
    cfg = Settings(database_url=f"sqlite:///{tmp / 'demo.db'}", checkpoint_db_path=str(tmp / "demo.ckpt"), **local)
    if live and cfg.llm_provider == "mock":
        raise SystemExit("Configure a real provider before using --live.")
    app.state.services = svc = build_services(cfg, llm=None if live else scripted_model())
    print(f"provider={cfg.llm_provider} model={cfg.llm_model} extraction_mode={cfg.extraction_mode}\n")
    with TestClient(app) as c:
        play(c, svc)


def scripted_model() -> ScriptedLLM:
    llm = ScriptedLLM()
    llm.add("extraction",
            {"memories": [{"action": "add", "key": "units.distance", "kind": "preference",
                           "value": "Prefers kilometres for distances", "evidence": "I think in kilometres"}]},
            {"memories": []},
            {"memories": [{"action": "update", "target": "E1", "kind": "preference",
                           "value": "Prefers miles for distances", "evidence": "switched to miles now"}]},
            {"memories": []},
            {"memories": []})

    def answer(messages: list[dict]) -> str:
        notes = messages[0]["content"]
        if "Prefers kilometres" in notes:
            return "Try 6 to 7 kilometres."
        if "Prefers miles" in notes:
            return "Try 3 to 4 miles."
        return "How far have you been running lately?"

    llm.add("response", "Got it.", answer, "Got it. I'll use miles.", answer, answer)
    return llm


def play(c: TestClient, svc) -> None:

    def chat(user, thread, msg):
        r = c.post("/chat", json={"user_id": user, "thread_id": thread, "message": msg}).json()
        c.post("/admin/flush")  # wait for background extraction so the demo is deterministic
        print(f"[{user} @ {r['thread_id']}] USER: {msg}\n  ASSISTANT ({r['status']}): {r['reply']}")
        if r.get("trace_id"):
            tr = c.get(f"/users/{user}/traces/{r['trace_id']}").json()
            sel = (tr.get("retrieval") or {}).get("selected", [])
            if sel:
                print("  trace.retrieval: " + json.dumps([{"id": s["memory_id"][:8], "reasons": s["reasons"],
                                                         "final": s["scores"]["final"],
                                                         "current": s["current"]} for s in sel]))
            if tr.get("forget"):
                print(f"  trace.forget: {tr['forget']}")
        return r

    def memories(user):
        ms = c.get(f"/users/{user}/memories").json()
        print(f"  memories[{user}] = {[m['value'] for m in ms]}\n")
        return ms

    new = lambda u: c.post("/threads", json={"user_id": u}).json()["thread_id"]

    print("1) Learn a preference")
    t1 = new("alice")
    chat("alice", t1, "I'm training for a 10k. By the way, I think in kilometres, never miles.")
    memories("alice")

    print("2) Use it in a separate conversation")
    t2 = new("alice")
    chat("alice", t2, "How long should my long run be this weekend?")

    print("3) Correct it")
    chat("alice", t2, "Actually my new watch only shows miles, so I've switched to miles now.")
    memories("alice")

    print("4) Retrieve the updated value in another new conversation")
    t3 = new("alice")
    chat("alice", t3, "Suggest a distance for an easy recovery run.")

    print("5) Forget it conversationally")
    r = chat("alice", t3, "forget that")
    if r["status"] == "clarification_needed":   # "that" = my last message or the memory used in the reply?
        chat("alice", t3, "1")
    memories("alice")

    print("6) Verify it stays absent")
    t4 = new("alice")
    chat("alice", t4, "What do you remember about me?")
    chat("alice", t4, "Suggest a distance for a tempo run.")

    print("7) Another user cannot access alice's memories")
    chat("bob", new("bob"), "What do you remember about me?")
    memories("bob")
    print("\nLLM usage:", json.dumps({k: v for k, v in svc.llm.usage.snapshot().items() if k != "latency_ms"}))


if __name__ == "__main__":
    main()
