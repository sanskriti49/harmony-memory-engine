"""Execute the authorized bounded live evaluation starting directly on gemini-3.1-flash-lite.

No gemini-3.5-flash-lite calls. Preserves separate per-model reports and
shares one cumulative budget (44 reqs, 55k in, 12k out, $0.0465, 5s interval, 0 retries).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import live_generalization_eval as runner
from scripts.select_and_run_generalization import MultiModelCumulativeBudget

# Ordered per explicit user authorization (no gemini-3.5-flash-lite).
AUTHORIZED_MODELS = [
    {"model": "gemini-3.1-flash-lite", "in_rate": 0.25, "out_rate": 1.50,
     "tier": "Flash-Lite (primary authorized)"},
    {"model": "gemini-2.5-flash-lite", "in_rate": 0.10, "out_rate": 0.40,
     "tier": "Flash-Lite fallback (lowest cost)"},
    {"model": "gemini-2.5-flash", "in_rate": 0.30, "out_rate": 2.50,
     "tier": "Standard Flash fallback"},
    {"model": "gemini-3.8-flash", "in_rate": 0.75, "out_rate": 3.75,
     "tier": "Standard Flash fallback (introductory rate)"},
    {"model": "gemini-3.6-flash", "in_rate": 1.50, "out_rate": 7.50,
     "tier": "Standard Flash fallback (conservative rate)"},
    {"model": "gemini-3.5-flash", "in_rate": 1.50, "out_rate": 9.00,
     "tier": "High-cost Flash fallback"},
]


def run_sequence(authorize_inference: bool = False) -> dict:
    if not authorize_inference:
        raise SystemExit("Refusing live inference without --authorize-inference.")

    budget = MultiModelCumulativeBudget(
        max_requests=44,
        max_input_tokens=55000,
        max_output_tokens=12000,
        max_cost_usd=0.0465,
        min_interval_s=5.0,
    )
    base_plan = json.loads(runner.PLAN_PATH.read_text(encoding="utf-8"))
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    reports_dir = ROOT / "evaluation" / "reports"
    saved_runs: list[dict] = []

    for cand in AUTHORIZED_MODELS:
        if budget.stop_reason:
            break
        # Require enough remaining headroom to run at least 1 meaningful turn cleanly.
        if budget.attempts >= budget.max_requests:
            budget.stop("request_budget")
            break
        budget.set_active_rates(cand["in_rate"], cand["out_rate"])
        min_first_cost = 2500 * cand["in_rate"] / 1e6 + 1200 * cand["out_rate"] / 1e6
        cur_acct = budget.committed_cost_usd + budget.reserved_cost_usd
        if cur_acct + min_first_cost > budget.max_cost_usd + 1e-9:
            saved_runs.append({
                "model": cand["model"],
                "skipped_reason": "insufficient_remaining_cost_budget",
                "report_path": None,
            })
            continue

        plan_data = json.loads(json.dumps(base_plan))
        plan_data["model"] = cand["model"]
        plan_data["limits"]["input_rate_per_1m"] = cand["in_rate"]
        plan_data["limits"]["output_rate_per_1m"] = cand["out_rate"]

        with tempfile.TemporaryDirectory() as td:
            temp_plan = Path(td) / "active_plan.json"
            temp_plan.write_text(json.dumps(plan_data), encoding="utf-8")
            with patch.object(runner, "CostGuardedBudget", lambda *a, **kw: budget):
                report = runner.run_live_evaluation(
                    authorize_inference=True,
                    model=cand["model"],
                    plan_path=temp_plan,
                )

        report["pricing"] = {
            "input_rate_per_1m": cand["in_rate"],
            "output_rate_per_1m": cand["out_rate"],
            "tier": cand["tier"],
        }
        slug = cand["model"].replace(".", "_").replace("-", "_")
        out_path = reports_dir / f"eval_live_generalization_{slug}_{ts}.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        incomplete_count = sum(1 for s in report["scenarios"] if s["incomplete"])
        passed_count = sum(1 for s in report["scenarios"] if s["passed"])
        saved_runs.append({
            "model": cand["model"],
            "report_path": str(out_path),
            "passed": passed_count,
            "incomplete": incomplete_count,
            "total": len(report["scenarios"]),
            "errors": report["token_summary"].get("errors", {}),
            "stop_reason": report["budget"].get("stop_reason"),
            "totals": report["token_summary"].get("totals", {}),
        })

        # Stop immediately if the whole suite finished without provider interruption.
        if incomplete_count == 0:
            break
        # Otherwise only continue to the next authorized model if a non-budget provider issue interrupted.
        if not budget.clear_candidate_stop():
            break

    return {
        "runs": saved_runs,
        "cumulative_budget": budget.snapshot(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorize-inference", action="store_true")
    args = ap.parse_args()
    summary = run_sequence(authorize_inference=args.authorize_inference)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
