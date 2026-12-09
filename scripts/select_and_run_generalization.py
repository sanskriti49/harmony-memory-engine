"""Model selection + single bounded live generalization evaluation under cumulative limits."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.llm.base import LLMError, LLMInvalidOutputError, LLMUnavailableError, structured_call
from app.llm.budget import RequestBudget
from app.llm.openai_compat import OpenAICompatibleProvider
from app.memory.extraction import ExtractionResult
from evaluation import live_generalization_eval as runner

# Verified Google AI Studio paid list pricing (USD per 1M tokens, text input / output incl. thinking).
# Excludes deprecated gemini-3.7-flash (auto-routed to newer models).
CANDIDATES = [
    {"model": "gemini-3.5-flash-lite", "in_rate": 0.30, "out_rate": 2.50, "free_tier": True,
     "note": "Original historical baseline model (prioritized for comparability)"},
    {"model": "gemini-3.1-flash-lite", "in_rate": 0.25, "out_rate": 1.50, "free_tier": True,
     "note": "Lower-cost Flash-Lite variant"},
    {"model": "gemini-2.5-flash-lite", "in_rate": 0.10, "out_rate": 0.40, "free_tier": True,
     "note": "Previous-gen Flash-Lite (lowest cost)"},
    {"model": "gemini-2.5-flash", "in_rate": 0.30, "out_rate": 2.50, "free_tier": True,
     "note": "Standard Flash at Flash-Lite pricing"},
    {"model": "gemini-3.8-flash", "in_rate": 0.75, "out_rate": 3.75, "free_tier": True,
     "note": "Current Flash (introductory pricing through Dec 31, 2026)"},
    {"model": "gemini-3.6-flash", "in_rate": 1.50, "out_rate": 7.50, "free_tier": True,
     "note": "Standard Flash fallback (conservative standard rate)"},
    {"model": "gemini-3.5-flash", "in_rate": 1.50, "out_rate": 9.00, "free_tier": True,
     "note": "High-cost Flash fallback (likely cost-capped before full completion)"},
]

PROBE_MESSAGES = [
    {"role": "system", "content": "Return JSON {\"memories\":[...]} extracting durable user facts with evidence and applies_when."},
    {"role": "user", "content": "I commute to work by bicycle on weekdays."},
]


class MultiModelCumulativeBudget(RequestBudget):
    """Enforces request, token, start-interval, and per-model USD cost caps across probes + eval."""

    def __init__(
        self,
        max_requests: int = 44,
        max_input_tokens: int = 55000,
        max_output_tokens: int = 12000,
        *,
        max_cost_usd: float = 0.0465,
        min_interval_s: float = 5.0,
    ) -> None:
        super().__init__(max_requests, max_input_tokens, max_output_tokens, min_interval_s=min_interval_s)
        self.max_cost_usd = max_cost_usd
        self.input_rate_per_1m = 0.30
        self.output_rate_per_1m = 2.50
        self.committed_cost_usd = 0.0
        self.reserved_cost_usd = 0.0
        self.start_times: list[float] = []
        self._in_flight: list[tuple[int, int, float, float]] = []

    def set_active_rates(self, in_rate: float, out_rate: float) -> None:
        with self._lock:
            self.input_rate_per_1m = in_rate
            self.output_rate_per_1m = out_rate

    def clear_candidate_stop(self) -> bool:
        """Clear non-budget provider stop_reason between distinct candidate probes."""
        with self._lock:
            hard = {
                "request_budget", "input_token_budget", "output_token_budget",
                "cost_budget", "reported_usage_exceeded_budget", "reported_cost_exceeded_budget",
            }
            if self.stop_reason in hard:
                return False
            self.stop_reason = None
            return True

    def reserve(self, messages: list[dict[str, str]], max_tokens: int,
                response_schema: dict | None = None) -> tuple[int, int]:
        estimated = 32 + sum(16 + len(m["content"].encode("utf-8")) for m in messages)
        if response_schema is not None:
            estimated += len(json.dumps(response_schema, ensure_ascii=False).encode("utf-8"))
        with self._lock:
            if not self.stop_reason:
                est_cost = estimated * self.input_rate_per_1m / 1e6 + max_tokens * self.output_rate_per_1m / 1e6
                if self.committed_cost_usd + self.reserved_cost_usd + est_cost > self.max_cost_usd + 1e-9:
                    self.stop_reason = "cost_budget"
                    raise LLMUnavailableError(self.stop_reason)
        reserved = super().reserve(messages, max_tokens, response_schema)
        with self._lock:
            r_cost = reserved[0] * self.input_rate_per_1m / 1e6 + reserved[1] * self.output_rate_per_1m / 1e6
            self.reserved_cost_usd += r_cost
            self._in_flight.append((reserved[0], reserved[1], self.input_rate_per_1m, self.output_rate_per_1m))
            self.start_times.append(self._last_request_at)
        return reserved

    def settle(self, reservation: tuple[int, int], prompt: int, completion: int) -> None:
        super().settle(reservation, prompt, completion)
        with self._lock:
            idx = next(
                (i for i, item in enumerate(self._in_flight) if item[0] == reservation[0] and item[1] == reservation[1]),
                None,
            )
            if idx is not None:
                est_i, est_o, r_in, r_out = self._in_flight.pop(idx)
                self.reserved_cost_usd = max(0.0, self.reserved_cost_usd - (est_i * r_in / 1e6 + est_o * r_out / 1e6))
            else:
                r_in, r_out = self.input_rate_per_1m, self.output_rate_per_1m
            self.committed_cost_usd += prompt * r_in / 1e6 + completion * r_out / 1e6
            if self.committed_cost_usd + self.reserved_cost_usd > self.max_cost_usd + 1e-9:
                self.stop_reason = self.stop_reason or "reported_cost_exceeded_budget"

    def snapshot(self) -> dict:
        snap = super().snapshot()
        gaps = [round(b - a, 3) for a, b in zip(self.start_times, self.start_times[1:])]
        snap["max_cost_usd"] = self.max_cost_usd
        snap["min_interval_s"] = self.min_interval_s
        snap["observed_min_gap_s"] = min(gaps) if gaps else None
        snap["committed_cost_usd"] = round(self.committed_cost_usd, 6)
        snap["reserved_cost_usd"] = round(self.reserved_cost_usd, 6)
        snap["accounted_cost_usd"] = round(self.committed_cost_usd + self.reserved_cost_usd, 6)
        snap["actual_cost_usd"] = round(self.committed_cost_usd, 6)
        return snap


def probe_candidates(
    *,
    api_key: str,
    budget: MultiModelCumulativeBudget,
    transport: httpx.BaseTransport | None = None,
) -> tuple[dict | None, list[dict]]:
    probes: list[dict] = []
    for cand in CANDIDATES:
        model = cand["model"]
        budget.set_active_rates(cand["in_rate"], cand["out_rate"])
        llm = OpenAICompatibleProvider(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=api_key,
            model=model,
            timeout_s=30.0,
            max_retries=0,
            validation_retries=0,
            max_retry_wait_s=0.0,
            budget=budget,
            name="gemini",
            transport=transport,
        )
        t0 = time.perf_counter()
        try:
            out = structured_call(llm, PROBE_MESSAGES, ExtractionResult, purpose="extraction", max_tokens=300)
            snap = llm.usage.snapshot()
            in_tok = snap["prompt_tokens"].get("extraction", 0)
            out_tok = snap["completion_tokens"].get("extraction", 0)
            think_tok = snap["reasoning_tokens"].get("extraction", 0)
            probes.append({
                "model": model,
                "status": "available",
                "structured_ok": True,
                "extracted_count": len(out.memories),
                "input_tokens": in_tok,
                "output_tokens_including_thinking": out_tok,
                "thinking_tokens": think_tok,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "cost_usd": round(in_tok * cand["in_rate"] / 1e6 + out_tok * cand["out_rate"] / 1e6, 6),
                "pricing": {"in_per_1m": cand["in_rate"], "out_per_1m": cand["out_rate"]},
            })
            return cand, probes
        except (LLMUnavailableError, LLMInvalidOutputError, LLMError) as exc:
            snap = llm.usage.snapshot()
            probes.append({
                "model": model,
                "status": "unavailable",
                "error": str(exc),
                "errors": snap.get("errors", {}),
                "detail": snap.get("last_error_detail", ""),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            })
            if not budget.clear_candidate_stop():
                break
        finally:
            llm.close()
    return None, probes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorize-inference", action="store_true")
    args = ap.parse_args()
    if not args.authorize_inference:
        raise SystemExit("Refusing live inference without --authorize-inference.")

    cfg = Settings()
    api_key = cfg.gemini_api_key.get_secret_value() or cfg.llm_api_key.get_secret_value()
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not configured.")

    budget = MultiModelCumulativeBudget(
        max_requests=44,
        max_input_tokens=55000,
        max_output_tokens=12000,
        max_cost_usd=0.0465,
        min_interval_s=5.0,
    )
    selected, probe_log = probe_candidates(api_key=api_key, budget=budget)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out_path = ROOT / "evaluation" / "reports" / f"eval_live_generalization_{ts}.json"

    if selected is None:
        report = {
            "provider": "gemini",
            "selected_model": None,
            "probes": probe_log,
            "budget": budget.snapshot(),
            "blocker": "No candidate Gemini model succeeded within availability probes.",
        }
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"saved": str(out_path), "selected": None, "probes": probe_log}, indent=2))
        return

    budget.set_active_rates(selected["in_rate"], selected["out_rate"])
    plan_data = json.loads(runner.PLAN_PATH.read_text(encoding="utf-8"))
    plan_data["model"] = selected["model"]
    plan_data["limits"]["input_rate_per_1m"] = selected["in_rate"]
    plan_data["limits"]["output_rate_per_1m"] = selected["out_rate"]

    with tempfile.TemporaryDirectory() as td:
        temp_plan = Path(td) / "active_plan.json"
        temp_plan.write_text(json.dumps(plan_data), encoding="utf-8")

        def shared_budget_factory(*_a, **_kw):
            return budget

        with patch.object(runner, "CostGuardedBudget", shared_budget_factory):
            eval_report = runner.run_live_evaluation(
                authorize_inference=True,
                model=selected["model"],
                plan_path=temp_plan,
            )

    eval_report["model_selection"] = {
        "selected": selected,
        "probes": probe_log,
        "confounded_vs_historical_3_5_flash_lite": selected["model"] != "gemini-3.5-flash-lite",
    }
    eval_report["pricing"] = {
        "input_rate_per_1m": selected["in_rate"],
        "output_rate_per_1m": selected["out_rate"],
    }
    out_path.write_text(json.dumps(eval_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "saved": str(out_path),
        "selected_model": selected["model"],
        "probes": probe_log,
        "budget": eval_report["budget"],
        "token_summary": eval_report["token_summary"],
        "retrieval_summary": eval_report["retrieval_summary"],
        "scenarios": [(s["id"], s["passed"], s["incomplete"]) for s in eval_report["scenarios"]],
    }, indent=2))


if __name__ == "__main__":
    main()
