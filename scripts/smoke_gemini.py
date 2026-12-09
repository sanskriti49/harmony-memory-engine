"""Bounded two-request real-model smoke test for Gemini extraction + reconciliation.

Requires explicit authorization (`--authorize-inference`) and never retries automatically.
If the primary candidate returns HTTP 503 on attempt 1, the single remaining request
in the 2-request budget may test one alternate Flash/Flash-Lite model.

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
DEFAULT_FALLBACK_MODEL = "gemini-3.6-flash"


def _build_gemini_llm(model: str, authorize_inference: bool, budget: RequestBudget):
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
    return build_llm(cfg, budget=budget)


def run_gemini_smoke(
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    fallback_model: str | None = DEFAULT_FALLBACK_MODEL,
    authorize_inference: bool = False,
    max_requests: int = 2,
    max_input_tokens: int = 8000,
    max_output_tokens: int = 2500,
    llm=None,
) -> dict:
    """Run up to 2 bounded requests: extract initial memories, then reconcile an update.

    If request 1 on `model` fails with HTTP 503 and `fallback_model` is provided,
    uses the remaining 1 request in the shared budget on `fallback_model` and stops.
    """
    budget = RequestBudget(
        max_requests=max_requests,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
    )
    active_model = model
    if llm is None:
        llm = _build_gemini_llm(model, authorize_inference, budget)
        owns_llm = True
    else:
        owns_llm = False

    attempts_log: list[dict] = []

    try:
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
            attempts_log.append({
                "step": 1,
                "model": active_model,
                "write": rep1.as_dict(),
                "memories": after1,
                "usage": llm.usage.snapshot(),
            })

            if rep1.error is not None:
                snap1 = llm.usage.snapshot()
                is_503 = "http_503" in snap1.get("errors", {})
                if is_503 and fallback_model and fallback_model != model and budget.attempts < budget.max_requests:
                    if owns_llm and hasattr(llm, "close"):
                        llm.close()
                    active_model = fallback_model
                    llm = _build_gemini_llm(fallback_model, authorize_inference, budget)
                    engine.llm = llm
                    m1_retry = engine.record_message(
                        user_id,
                        t1,
                        "user",
                        "I live in Bengaluru and prefer kilometres for running distances.",
                        observed_at=now1,
                    )
                    rep1_fb = engine.process_messages(user_id, t1, [m1_retry["message_id"]], now=now1)
                    after1_fb = [
                        {"key": m.canonical_key, "value": m.value, "revision": m.revision}
                        for m in engine.list_memories(user_id, now=now1)
                    ]
                    attempts_log.append({
                        "step": "1_fallback",
                        "model": active_model,
                        "write": rep1_fb.as_dict(),
                        "memories": after1_fb,
                        "usage": llm.usage.snapshot(),
                    })
                return {
                    "model": active_model,
                    "completed_two_step_reconcile": False,
                    "attempts": attempts_log,
                    "budget": budget.snapshot(),
                }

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
            attempts_log.append({
                "step": 2,
                "model": active_model,
                "write": rep2.as_dict(),
                "memories": after2,
                "usage": llm.usage.snapshot(),
            })

            return {
                "model": active_model,
                "completed_two_step_reconcile": rep2.error is None,
                "step1_write": rep1.as_dict(),
                "step1_memories": after1,
                "step2_write": rep2.as_dict(),
                "step2_memories": after2,
                "attempts": attempts_log,
                "usage": llm.usage.snapshot(),
                "budget": budget.snapshot(),
            }
    finally:
        if hasattr(llm, "close"):
            llm.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Bounded 2-request Gemini memory smoke test")
    p.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    p.add_argument("--fallback-model", default=DEFAULT_FALLBACK_MODEL)
    p.add_argument("--authorize-inference", action="store_true")
    args = p.parse_args()
    if not args.authorize_inference:
        raise SystemExit("Refusing live inference without --authorize-inference.")
    result = run_gemini_smoke(
        model=args.model,
        fallback_model=args.fallback_model,
        authorize_inference=True,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
