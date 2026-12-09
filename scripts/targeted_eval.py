"""Bounded targeted real-model regression runner for independent failure-class checks.

Requires explicit `--authorize-inference` and never alters frozen eval annotations.
Usage:
    .venv/Scripts/python.exe -m scripts.targeted_eval --authorize-inference --max-requests 18 --max-input-tokens 20000 --max-output-tokens 4000
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.config import Settings
from app.llm.budget import RequestBudget
from app.service import build_services
from evaluation.run_eval import _final_checks, _mem_texts, _retrieval_check, _usage

SPEC_PATH = Path(__file__).resolve().parent.parent / "evaluation" / "annotations" / "targeted_regression.json"


def run_targeted(
    *,
    provider: str = "gemini",
    model: str = "gemini-3.5-flash-lite",
    authorize_inference: bool = False,
    max_requests: int = 18,
    max_input_tokens: int = 20000,
    max_output_tokens: int = 4000,
    min_interval: float = 4.5,
) -> dict:
    budget = RequestBudget(max_requests, max_input_tokens, max_output_tokens, min_interval_s=min_interval)
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        cfg = Settings(
            database_url=f"sqlite:///{d / 'targeted.db'}",
            checkpoint_db_path=str(d / "targeted.ckpt"),
            llm_provider=provider,
            llm_model=model,
            llm_allow_inference=authorize_inference,
            extraction_mode="sync",
            llm_max_retries=0,
            llm_validation_retries=0,
            llm_max_retry_wait_s=0.0,
        )
        svc = build_services(cfg, budget=budget)
        try:
            base = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
            clock = 0
            results = []
            for sc in spec["scenarios"]:
                if budget.stop_reason:
                    break
                threads: dict[str, str] = {}
                checks = []
                now = base
                for step in sc["steps"]:
                    if budget.stop_reason:
                        break
                    clock += 3
                    now = base + timedelta(minutes=clock)
                    tid = threads.setdefault(step["thread"], svc.assistant.new_thread(sc["user"]))
                    if "say" in step:
                        svc.assistant.run_turn(sc["user"], tid, step["say"], observed_at=now, replay=True)
                    if "retrieve" in step:
                        out = svc.engine.retrieve_with_trace(sc["user"], step["retrieve"], now=now)
                        sel = [f"{s.memory.canonical_key}: {s.memory.value}" for s in out.selected]
                        checks.extend(_retrieval_check(sel, step.get("expect_any", []), step.get("expect_none", [])))
                texts = _mem_texts(svc, sc["user"], now=now)
                fin = _final_checks(sc.get("final", {}), texts)
                results.append({
                    "id": sc["id"],
                    "memories": texts,
                    "checks": checks + fin,
                    "passed": all(c["passed"] for c in checks + fin if c.get("level", "must") in ("must", "must_not")),
                })
            return {
                "provider": provider,
                "model": model,
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "scenarios": results,
                "usage": _usage(svc),
                "budget": budget.snapshot(),
            }
        finally:
            svc.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="gemini")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--authorize-inference", action="store_true")
    ap.add_argument("--max-requests", type=int, default=18)
    ap.add_argument("--max-input-tokens", type=int, default=20000)
    ap.add_argument("--max-output-tokens", type=int, default=4000)
    ap.add_argument("--min-interval", type=float, default=4.5)
    args = ap.parse_args()
    if not args.authorize_inference:
        raise SystemExit("Refusing live inference without --authorize-inference.")
    out = run_targeted(
        provider=args.provider,
        model=args.model,
        authorize_inference=True,
        max_requests=args.max_requests,
        max_input_tokens=args.max_input_tokens,
        max_output_tokens=args.max_output_tokens,
        min_interval=args.min_interval,
    )
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
