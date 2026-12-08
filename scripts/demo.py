"""End-to-end demo through the HTTP API (FastAPI TestClient, fresh temp database).

    LLM_PROVIDER=groq LLM_MODEL=openai/gpt-oss-120b python -m scripts.demo

Shows: learn a preference -> use it in a new conversation -> correct it ->
retrieve the updated value -> forget it conversationally -> verify it is gone ->
another user cannot see or delete it.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.service import build_services


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="harmony-demo-"))
    cfg = Settings(database_url=f"sqlite:///{tmp / 'demo.db'}", checkpoint_db_path=str(tmp / "demo.ckpt"))
    app.state.services = svc = build_services(cfg)
    c = TestClient(app)
    print(f"provider={cfg.llm_provider} model={cfg.llm_model} extraction_mode={cfg.extraction_mode}\n")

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
    ms = memories("alice")

    print("6) Verify it stays absent")
    t4 = new("alice")
    chat("alice", t4, "What do you remember about me?")
    chat("alice", t4, "Suggest a distance for a tempo run.")

    print("7) Another user cannot access alice's memories")
    chat("bob", new("bob"), "What do you remember about me?")
    memories("bob")
    if ms:
        print("  bob deleting alice's memory ->", c.delete(f"/users/bob/memories/{ms[0]['memory_id']}").status_code)
    print("\nLLM usage:", json.dumps({k: v for k, v in svc.llm.usage.snapshot().items() if k != "latency_ms"}))
    svc.engine.shutdown()


if __name__ == "__main__":
    main()
