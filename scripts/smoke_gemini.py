"""Bounded two-request real-model smoke test for Gemini extraction + reconciliation.

Requires explicit authorization (`--authorize-inference`) and never retries or falls back.
Usage:
    .venv/Scripts/python.exe -m scripts.smoke_gemini --authorize-inference
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.llm.budget import RequestBudget
from app.llm.factory import build_llm
from app.memory.embeddings import HashingEmbedder
from app.memory.engine import MemoryEngine
from app.storage.sqlite_repo import SQLiteMemoryRepository

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def run_gemini_smoke(
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    authorize_inference: bool = False,
    max_requests: int = 2,
    max_input_tokens: int = 4000,
    max_output_tokens: int = 2000,
    llm=None,
) -> dict:
    """Run two bounded calls: (1) extract initial memories, (2) reconcile an update."""
    budget = RequestBudget(
        max_requests=max_requests,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
    )
    if llm is None:
        base_cfg = Settings()
        cfg = Settings(
            llm_provider="gemini",
            llm_model=model,
            llm_allow_inference=authorize_inference,
            llm_api_key=base_cfg.llm_api_key if base_cfg.llm_provider == "gemini" else "",
            gemini_api_key=base_cfg.gemini_api_key,
            google_api_key=base_cfg.google_api_key,
            llm_max_retries=0,
            llm_validation_retries=0,
            llm_max_retry_wait_s=0.0,
            extraction_mode="sync",
        )
        llm = build_llm(cfg, budget=budget)

    with tempfile.TemporaryDirectory() as tmp:
        repo = SQLiteMemoryRepository(Path(tmp) / "smoke.db")
        engine = MemoryEngine(repo, llm, HashingEmbedder(), extraction_mode="sync", start_worker=False)
        user_id = "smoke_user"
        t1, t2 = "t_smoke_1", "t_smoke_2"
        engine.ensure_thread(user_id, t1)
        engine.ensure_thread(user_id, t2)

        now1 = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
        m1 = engine.record_message(
            user_id,
            t1,
            "user",
            "I live in Bengaluru and prefer kilometres for running distances.",
            observed_at=now1,
        )
        rep1 = engine.process_messages(user_id, t1, [m1["message_id"]], now=now1)
        after1 = [
            {"key": m.canonical_key, "value": m.value, "revision": m.revision}
            for m in engine.list_memories(user_id, now=now1)
        ]

        now2 = datetime(2026, 12, 9, 10, 5, tzinfo=timezone.utc)
        m2 = engine.record_message(
            user_id,
            t2,
            "user",
            "Update: I moved to Pune last week.",
            observed_at=now2,
        )
        rep2 = engine.process_messages(user_id, t2, [m2["message_id"]], now=now2)
        after2 = [
            {"key": m.canonical_key, "value": m.value, "revision": m.revision}
            for m in engine.list_memories(user_id, now=now2)
        ]

        close_fn = getattr(llm, "close", None)
        if close_fn is not None:
            close_fn()

        return {
            "model": model,
            "step1_write": rep1.as_dict(),
            "step1_memories": after1,
            "step2_write": rep2.as_dict(),
            "step2_memories": after2,
            "usage": llm.usage.snapshot(),
            "budget": budget.snapshot(),
        }


def main() -> None:
    p = argparse.ArgumentParser(description="Bounded 2-request Gemini memory smoke test")
    p.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    p.add_argument("--authorize-inference", action="store_true")
    args = p.parse_args()
    if not args.authorize_inference:
        raise SystemExit("Refusing live inference without --authorize-inference.")
    result = run_gemini_smoke(model=args.model, authorize_inference=True)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
