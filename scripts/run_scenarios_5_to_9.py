"""Run previously untested frozen generalization scenarios 5-9 on gemini-3.1-flash-lite.

Uses isolated temporary SQLite/checkpoint DBs per scenario, 90s evaluation-only
timeout, exact-ID RequestBudget (44 req / 55k in / 12k out / $0.0465 / 5s gap / 0 retries),
and preserves partial scenario telemetry cleanly.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.llm.budget import RequestBudget
from app.service import build_services
from evaluation import live_generalization_eval as live_eval
from evaluation import run_eval

SCENARIO_ORDER = [
    "privacy_multilingual_indirect_and_storage",
    "forgetting_linked_siblings_and_replay",
    "unfamiliar_dual_scopes_and_override",
    "fresh_business_writing_and_reversals",
    "similar_services_and_temp_expiry",
]

HARD_STOPS = {
    "request_budget",
    "input_token_budget",
    "output_token_budget",
    "cost_budget",
    "reported_usage_exceeded_budget",
    "reported_cost_exceeded_budget",
    "provider_quota_or_rate_limit",
    "http_400",
    "http_401",
    "http_402",
    "http_403",
    "http_404",
    "http_422",
    "unknown_provider_usage",
}


def run_scenarios_5_to_9(
    *,
    authorize_inference: bool = False,
    model: str = "gemini-3.1-flash-lite",
    in_rate: float = 0.25,
    out_rate: float = 1.50,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    if not authorize_inference:
        raise SystemExit("Refusing live inference without --authorize-inference.")

    plan = json.loads(live_eval.PLAN_PATH.read_text(encoding="utf-8"))
    by_id = {sc["id"]: sc for sc in plan["scenarios"]}
    ordered = [by_id[sid] for sid in SCENARIO_ORDER]
    base = datetime.fromisoformat(plan["base_date"])
    local = Settings()

    budget = RequestBudget(
        max_requests=44,
        max_input_tokens=55000,
        max_output_tokens=12000,
        min_interval_s=5.0,
        max_cost_usd=0.0465,
        input_rate_per_1m=in_rate,
        output_rate_per_1m=out_rate,
    )

    t_start = time.time()
    scenario_reports: list[dict[str, Any]] = []
    # Keep aggregated stage usage across isolated per-scenario services.
    stage_totals: dict[str, dict[str, Any]] = {}
    all_errors: dict[str, int] = {}
    last_err_detail = ""
    global_lexicon_hits: list[dict] = []
    consecutive_transient = 0
    total_transient = 0
    persistent_halt: str | None = None

    for sc in ordered:
        if persistent_halt or budget.stop_reason in HARD_STOPS:
            scenario_reports.append({
                "id": sc["id"],
                "group": "generalization_live",
                "priority": sc.get("priority"),
                "user": sc["user"],
                "incomplete": True,
                "halt_reason": persistent_halt or budget.stop_reason,
                "passed": False,
                "memories": [],
                "memory_records": [],
                "checks": [],
                "replies": [],
                "traces": [],
                "counterfactual_unscoped": [],
            })
            continue

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mem_db = d / "sc_mem.db"
            ckpt_db = d / "sc_ckpt.db"
            cfg = Settings(
                database_url=f"sqlite:///{mem_db}",
                checkpoint_db_path=str(ckpt_db),
                llm_provider=plan["provider"],
                llm_model=model,
                llm_allow_inference=True,
                llm_api_key=local.llm_api_key if local.llm_provider == plan["provider"] else "",
                extraction_mode="sync",
                llm_timeout_s=timeout_s,
                llm_max_retries=0,
                llm_validation_retries=0,
                llm_max_retry_wait_s=0.0,
            )
            svc = build_services(cfg, budget=budget)
            try:
                threads: dict[str, str] = {}
                tagged_msgs: dict[str, tuple[str, str, str, datetime]] = {}
                checks: list[dict] = []
                replies: list[dict] = []
                trace_logs: list[dict] = []
                cf_rows: list[dict] = []
                now = base
                clock = 0
                aborted_reason: str | None = None

                for idx, step in enumerate(sc["steps"]):
                    if budget.stop_reason in HARD_STOPS:
                        aborted_reason = budget.stop_reason
                        break
                    clock += 2
                    now = base + timedelta(days=step.get("offset_days", 0), minutes=clock)
                    step_user = step.get("user", sc["user"])
                    tid = threads.setdefault(f"{step_user}:{step['thread']}", svc.assistant.new_thread(step_user))

                    if "say" in step:
                        res = svc.assistant.run_turn(
                            step_user,
                            tid,
                            step["say"],
                            observed_at=now,
                            replay=step.get("replay", True),
                        )
                        tr = svc.repo.get_trace(step_user, res.trace_id) if res.trace_id else None
                        trace_logs.append({
                            "step": idx,
                            "thread": step["thread"],
                            "route": (tr or {}).get("route"),
                            "intent": (tr or {}).get("intent"),
                            "retrieval_selected": ((tr or {}).get("retrieval") or {}).get("selected", []),
                            "retrieval_trace": (tr or {}).get("retrieval"),
                            "write": (tr or {}).get("write"),
                            "forget": (tr or {}).get("forget"),
                            "forget_resolution": (tr or {}).get("forget_resolution"),
                            "degraded": (tr or {}).get("degraded", False),
                        })
                        if step.get("tag"):
                            tagged_msgs[step["tag"]] = (tid, res.message_id, step["say"], now)

                        snap_u = svc.llm.usage.snapshot()
                        write_err = ((tr or {}).get("write") or {}).get("error")
                        had_err = (res.status == "degraded") or bool(write_err) or bool(snap_u.get("failures")) or bool(snap_u.get("unknown_usage_calls"))
                        if had_err:
                            errs = snap_u.get("errors", {})
                            if snap_u.get("unknown_usage_calls"):
                                aborted_reason = "unknown_provider_usage"
                                persistent_halt = aborted_reason
                            elif budget.stop_reason in HARD_STOPS:
                                aborted_reason = budget.stop_reason
                                persistent_halt = aborted_reason
                            elif any(k in ("timeout", "http_503", "connection_error") for k in errs):
                                aborted_reason = snap_u.get("last_error_detail") or next(iter(errs.keys()))
                                consecutive_transient += 1
                                total_transient += 1
                                if consecutive_transient >= 2 or total_transient >= 3:
                                    persistent_halt = f"persistent_provider_error:{aborted_reason}"
                            else:
                                aborted_reason = snap_u.get("last_error_detail") or write_err or "provider_error"
                                persistent_halt = aborted_reason
                            break
                        else:
                            # Reset consecutive counter only after a step actually completed an LLM call cleanly.
                            if sum(snap_u.get("calls", {}).values()) > 0:
                                consecutive_transient = 0

                        if not step.get("replay", True):
                            sel = []
                            if tr and tr.get("retrieval"):
                                sel_ids = [x["memory_id"] for x in tr["retrieval"].get("selected", [])]
                                by_id_m = {m.memory_id: m for m in svc.repo.list_memories(step_user, now=now)}
                                sel = [f"{by_id_m[mid].canonical_key}: {by_id_m[mid].value}"
                                       for mid in sel_ids if mid in by_id_m]
                            for chk in run_eval._retrieval_check(
                                sel, step.get("retrieve_expect_any", []), step.get("retrieve_expect_none", [])
                            ):
                                checks.append({"kind": "turn_retrieval_" + chk["kind"], "query": step["say"], **chk})
                            reply_text = res.reply or ""
                            replies.append({"step": idx, "query": step["say"], "reply": reply_text})
                            for pat in step.get("reply_expect_any", []):
                                checks.append({
                                    "kind": "reply_expect_any",
                                    "pattern": pat,
                                    "passed": bool(re.search(pat, reply_text, re.I)),
                                    "evidence": [reply_text[:240]],
                                })
                            if "reply_expect_max_chars" in step:
                                cap = step["reply_expect_max_chars"]
                                checks.append({
                                    "kind": "reply_max_chars",
                                    "pattern": f"len<={cap}",
                                    "passed": len(reply_text) <= cap,
                                    "actual": len(reply_text),
                                    "evidence": [reply_text[:240]],
                                })

                    elif "retrieve" in step:
                        out = svc.engine.retrieve_with_trace(step_user, step["retrieve"], now=now)
                        sel = [f"{s.memory.canonical_key}: {s.memory.value}" for s in out.selected]
                        for chk in run_eval._retrieval_check(sel, step.get("expect_any", []), step.get("expect_none", [])):
                            checks.append({"kind": "retrieval_" + chk["kind"], "query": step["retrieve"], **chk, "trace": out.trace})
                        next_is_retr = idx + 1 < len(sc["steps"]) and "retrieve" in sc["steps"][idx + 1]
                        if sc.get("counterfactual_unscoped_probes") and not next_is_retr and not cf_rows:
                            retr_steps = [s for s in sc["steps"][:idx + 1]
                                          if "retrieve" in s and s.get("user", sc["user"]) == sc["user"]]
                            cf_rows = live_eval._counterfactual_unscoped_retrieval(svc, sc["user"], retr_steps, now=now)

                    elif "replay_tag" in step:
                        r_tid, r_mid, r_text, r_now = tagged_msgs[step["replay_tag"]]
                        before_cnt = len(svc.engine.list_memories(sc["user"], now=now))
                        rep1 = svc.assistant.run_turn(sc["user"], r_tid, r_text, observed_at=r_now, replay=True, message_id=r_mid)
                        rep2 = svc.assistant.run_turn(sc["user"], r_tid, r_text, observed_at=r_now - timedelta(seconds=30), replay=True)
                        tr1 = svc.repo.get_trace(sc["user"], rep1.trace_id) if rep1.trace_id else None
                        tr2 = svc.repo.get_trace(sc["user"], rep2.trace_id) if rep2.trace_id else None
                        snap_u = svc.llm.usage.snapshot()
                        if snap_u.get("failures") or budget.stop_reason in HARD_STOPS:
                            aborted_reason = budget.stop_reason or snap_u.get("last_error_detail") or "replay_provider_error"
                            if budget.stop_reason in HARD_STOPS:
                                persistent_halt = aborted_reason
                            else:
                                consecutive_transient += 1
                                total_transient += 1
                                if consecutive_transient >= 2 or total_transient >= 3:
                                    persistent_halt = f"persistent_provider_error:{aborted_reason}"
                            break
                        after_cnt = len(svc.engine.list_memories(sc["user"], now=now))
                        checks.append({
                            "kind": "stale_replay_guard",
                            "pattern": "no_resurrection_on_replay",
                            "passed": after_cnt == before_cnt,
                            "before": before_cnt,
                            "after": after_cnt,
                            "replay_id_write": (tr1 or {}).get("write"),
                            "replay_stale_ts_write": (tr2 or {}).get("write"),
                        })

                for tok_key in ("forbidden_storage_tokens", "forbidden_storage_tokens_after_forget"):
                    if sc.get(tok_key) and aborted_reason is None:
                        hits = (
                            live_eval._scan_sqlite_text(mem_db, sc[tok_key], user_id=sc["user"])
                            + live_eval._scan_sqlite_text(ckpt_db, sc[tok_key])
                        )
                        checks.append({
                            "kind": tok_key,
                            "pattern": "|".join(sc[tok_key]),
                            "passed": len(hits) == 0,
                            "hits": hits,
                        })
                global_lexicon_hits.extend(live_eval._scan_sqlite_text(mem_db, []))

                records = live_eval._inspect_memories(svc, sc["user"], now=now)
                texts = [
                    f"{r['canonical_key']}: {r['value']}"
                    for r in records
                    if not r["expires_at"] or datetime.fromisoformat(r["expires_at"]) > now
                ]
                fin = run_eval._final_checks(sc.get("final", {}), texts) if aborted_reason is None else []
                passed = (aborted_reason is None) and all(
                    c["passed"] for c in checks + fin if c.get("level", "must") in ("must", "must_not")
                )

                sc_usage = run_eval._usage(svc)
                for p in set(sc_usage.get("calls", {}).keys()) | set(sc_usage.get("attempts", {}).keys()) | set(sc_usage.get("failures", {}).keys()):
                    st = stage_totals.setdefault(p, {
                        "calls": 0, "attempts": 0, "failures": 0, "unknown_usage_calls": 0,
                        "input_tokens": 0, "output_tokens_including_thinking": 0, "thinking_tokens": 0,
                    })
                    st["calls"] += sc_usage["calls"].get(p, 0)
                    st["attempts"] += sc_usage["attempts"].get(p, 0)
                    st["failures"] += sc_usage["failures"].get(p, 0)
                    st["unknown_usage_calls"] += sc_usage["unknown_usage_calls"].get(p, 0)
                    st["input_tokens"] += sc_usage["prompt_tokens"].get(p, 0)
                    st["output_tokens_including_thinking"] += sc_usage["completion_tokens"].get(p, 0)
                    st["thinking_tokens"] += sc_usage["reasoning_tokens"].get(p, 0)
                for ec, cnt in sc_usage.get("errors", {}).items():
                    all_errors[ec] = all_errors.get(ec, 0) + cnt
                if sc_usage.get("last_error_detail"):
                    last_err_detail = sc_usage["last_error_detail"]

                scenario_reports.append({
                    "id": sc["id"],
                    "group": "generalization_live",
                    "priority": sc.get("priority"),
                    "user": sc["user"],
                    "incomplete": aborted_reason is not None,
                    "halt_reason": aborted_reason,
                    "passed": passed,
                    "memories": texts,
                    "memory_records": records,
                    "checks": checks + fin,
                    "replies": replies,
                    "traces": trace_logs,
                    "counterfactual_unscoped": cf_rows,
                    "usage": sc_usage,
                })
            finally:
                svc.close()

    for st in stage_totals.values():
        st["non_thinking_output_tokens"] = max(0, st["output_tokens_including_thinking"] - st["thinking_tokens"])
        st["cost_usd"] = round(st["input_tokens"] * in_rate / 1e6 + st["output_tokens_including_thinking"] * out_rate / 1e6, 6)

    retr_pos = [c for s in scenario_reports for c in s["checks"] if c.get("kind") in ("retrieval_expect_any", "turn_retrieval_expect_any")]
    retr_neg = [c for s in scenario_reports for c in s["checks"] if c.get("kind") in ("retrieval_expect_none", "turn_retrieval_expect_none")]
    tot_in = sum(s["input_tokens"] for s in stage_totals.values())
    tot_out = sum(s["output_tokens_including_thinking"] for s in stage_totals.values())
    tot_think = sum(s["thinking_tokens"] for s in stage_totals.values())
    return {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "provider": plan["provider"],
        "model": model,
        "timeout_s": timeout_s,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t_start, 1),
        "budget": budget.snapshot(),
        "token_summary": {
            "by_stage": stage_totals,
            "totals": {
                "completed_calls": sum(s["calls"] for s in stage_totals.values()),
                "input_tokens": tot_in,
                "output_tokens_including_thinking": tot_out,
                "thinking_tokens": tot_think,
                "non_thinking_output_tokens": max(0, tot_out - tot_think),
                "cost_usd": round(tot_in * in_rate / 1e6 + tot_out * out_rate / 1e6, 6),
            },
            "errors": all_errors,
            "last_error_detail": last_err_detail,
        },
        "retrieval_summary": {
            "positive_passed": sum(1 for c in retr_pos if c["passed"]),
            "positive_total": len(retr_pos),
            "negative_passed": sum(1 for c in retr_neg if c["passed"]),
            "negative_total": len(retr_neg),
        },
        "global_storage_lexicon_hits": global_lexicon_hits,
        "scenarios": scenario_reports,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorize-inference", action="store_true")
    ap.add_argument("--model", default="gemini-3.1-flash-lite")
    ap.add_argument("--timeout-s", type=float, default=90.0)
    args = ap.parse_args()
    rep = run_scenarios_5_to_9(authorize_inference=args.authorize_inference, model=args.model, timeout_s=args.timeout_s)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out_p = ROOT / "evaluation" / "reports" / f"eval_live_scenarios_5_to_9_{ts}.json"
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "saved": str(out_p),
        "budget": {k: rep["budget"][k] for k in (
            "attempts", "settled_calls", "unsettled_calls", "failed_calls",
            "actual_input_tokens", "actual_output_tokens", "actual_thinking_tokens",
            "settled_list_price_cost_usd", "unsettled_cost_exposure_usd",
            "total_accounted_exposure_usd", "observed_min_gap_s", "stop_reason",
        )},
        "token_summary": rep["token_summary"],
        "retrieval_summary": rep["retrieval_summary"],
        "scenarios": [(s["id"], s["passed"], s["incomplete"], s["halt_reason"]) for s in rep["scenarios"]],
    }, indent=2))


if __name__ == "__main__":
    main()
