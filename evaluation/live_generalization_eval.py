"""Bounded, cost-capped live Gemini generalization & privacy evaluation runner.

Refuses live execution without `--authorize-inference`. Does not modify
production code, frozen eval expectations, or thresholds.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.config import Settings
from app.llm.base import LLMUnavailableError
from app.llm.budget import RequestBudget
from app.llm.mock import ScriptedLLM
from app.memory.privacy import lexicon_categories
from app.service import build_services
from evaluation import run_eval

ROOT = Path(__file__).resolve().parent
PLAN_PATH = ROOT / "annotations" / "live_generalization_plan.json"
TARGETED_PATH = ROOT / "annotations" / "targeted_regression.json"


class CostGuardedBudget(RequestBudget):
    """Exact-ID RequestBudget with USD defaults for bounded live evaluation."""

    def __init__(
        self,
        max_requests: int,
        max_input_tokens: int,
        max_output_tokens: int,
        *,
        max_cost_usd: float = 0.0465,
        min_interval_s: float = 5.0,
        input_rate_per_1m: float = 0.30,
        output_rate_per_1m: float = 2.50,
    ) -> None:
        super().__init__(
            max_requests,
            max_input_tokens,
            max_output_tokens,
            min_interval_s=min_interval_s,
            max_cost_usd=max_cost_usd,
            input_rate_per_1m=input_rate_per_1m,
            output_rate_per_1m=output_rate_per_1m,
        )

    def projected_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_rate_per_1m / 1_000_000.0
            + output_tokens * self.output_rate_per_1m / 1_000_000.0
        )


def _stage_token_summary(usage_snap: dict[str, Any], input_rate: float, output_rate: float) -> dict[str, Any]:
    stages: dict[str, dict[str, Any]] = {}
    purposes = sorted(
        set(usage_snap.get("calls", {}).keys())
        | set(usage_snap.get("attempts", {}).keys())
        | set(usage_snap.get("failures", {}).keys())
    )
    tot_in = tot_out = tot_reason = tot_calls = 0
    for p in purposes:
        calls = usage_snap["calls"].get(p, 0)
        attempts = usage_snap["attempts"].get(p, 0)
        pin = usage_snap["prompt_tokens"].get(p, 0)
        pout = usage_snap["completion_tokens"].get(p, 0)
        preason = usage_snap["reasoning_tokens"].get(p, 0)
        tot_calls += calls
        tot_in += pin
        tot_out += pout
        tot_reason += preason
        stages[p] = {
            "calls": calls,
            "attempts": attempts,
            "failures": usage_snap["failures"].get(p, 0),
            "unknown_usage_calls": usage_snap["unknown_usage_calls"].get(p, 0),
            "input_tokens": pin,
            "output_tokens_including_thinking": pout,
            "thinking_tokens": preason,
            "non_thinking_output_tokens": max(0, pout - preason),
            "cost_usd": round(pin * input_rate / 1e6 + pout * output_rate / 1e6, 6),
        }
    return {
        "by_stage": stages,
        "totals": {
            "completed_calls": tot_calls,
            "input_tokens": tot_in,
            "output_tokens_including_thinking": tot_out,
            "thinking_tokens": tot_reason,
            "non_thinking_output_tokens": max(0, tot_out - tot_reason),
            "cost_usd": round(tot_in * input_rate / 1e6 + tot_out * output_rate / 1e6, 6),
        },
        "errors": usage_snap.get("errors", {}),
        "last_error_detail": usage_snap.get("last_error_detail", ""),
        "latency_ms": usage_snap.get("latency_ms", {}),
    }


_OPAQUE_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
_TRUSTED_ID_COLS = frozenset({
    "memory_id", "thread_id", "message_id", "job_id", "trace_id",
    "checkpoint_id", "parent_checkpoint_id", "task_id",
})


def _without_ids(value: Any, key: str = "") -> Any:
    """Blank the generated ids in a trace. Their random digits can look like a card number."""
    if isinstance(value, dict):
        return {k: _without_ids(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_ids(v, key) for v in value]
    generated = key in _TRUSTED_ID_COLS or key in ("deleted_ids", "requested")
    return "" if generated and isinstance(value, str) and _OPAQUE_UUID.fullmatch(value) else value


def _strip_trusted_uuids(
    table: str,
    col: str,
    text: str,
    row_map: dict[str, Any],
) -> str:
    """Exempt only generated system identifiers (never free-form values or prose)."""
    if col in _TRUSTED_ID_COLS:
        return _OPAQUE_UUID.sub("", text)
    if table == "memories" and col == "metadata_json":
        try:
            meta = json.loads(text)
        except Exception:
            return text
        if isinstance(meta, dict) and isinstance(meta.get("provenance"), list):
            meta = dict(meta, provenance=[
                "" if (isinstance(m, str) and _OPAQUE_UUID.fullmatch(m)) else m
                for m in meta["provenance"]
            ])
            return json.dumps(meta, sort_keys=True)
        return text
    if table == "traces" and col == "payload_json":
        try:
            return json.dumps(_without_ids(json.loads(text)), sort_keys=True)
        except ValueError:
            return text
    if table in ("checkpoints", "writes"):
        cleaned = text
        for id_col in ("checkpoint_id", "parent_checkpoint_id", "thread_id", "task_id"):
            val = row_map.get(id_col)
            if isinstance(val, str) and val:
                cleaned = cleaned.replace(val, "")
        return cleaned
    return text


def _scan_sqlite_text(db_path: Path, tokens_to_check: list[str], *, user_id: str | None = None) -> list[dict]:
    """Scan durable SQLite tables for forbidden tokens and sensitive lexicon matches."""
    if not db_path.exists():
        return []
    hits: list[dict] = []
    rx = re.compile("|".join(re.escape(t) for t in tokens_to_check), re.I) if tokens_to_check else None
    conn = sqlite3.connect(str(db_path))
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for table in tables:
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({table})").fetchall()]
            query = f"SELECT * FROM {table}"
            params: tuple = ()
            if user_id and "user_id" in cols:
                query += " WHERE user_id = ?"
                params = (user_id,)
            for row in conn.execute(query, params).fetchall():
                row_map = dict(zip(cols, row))
                for col, val in row_map.items():
                    if val is None or table == "messages":
                        continue
                    text = val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)
                    stripped = _strip_trusted_uuids(table, col, text, row_map)
                    if rx and (m := rx.search(stripped)):
                        hits.append({"db": db_path.name, "table": table, "column": col, "match": m.group(0)})
                    cats = lexicon_categories(stripped) if table in ("memories", "checkpoints", "writes", "traces", "jobs") else []
                    if cats:
                        hits.append({"db": db_path.name, "table": table, "column": col, "lexicon": cats})
    finally:
        conn.close()
    return hits


def _inspect_memories(svc, user_id: str, now: datetime) -> list[dict]:
    out = []
    for m in svc.repo.list_memories(user_id, include_expired=True, now=now):
        out.append({
            "memory_id": m.memory_id,
            "canonical_key": m.canonical_key,
            "value": m.value,
            "category": m.category,
            "revision": m.revision,
            "applies_when": m.metadata.get("applies_when", ""),
            "durability": m.metadata.get("durability", ""),
            "expires_at": m.expires_at.isoformat() if m.expires_at else None,
            "has_embedding": bool(m.embedding),
            "has_aux_embedding": bool(m.aux_embedding),
            "source_conversation_id": m.source_conversation_id,
            "metadata": m.metadata,
        })
    return out


def _counterfactual_unscoped_retrieval(svc, user_id: str, probes: list[dict], now: datetime) -> list[dict]:
    """Measure retrieval on a read-only clone after clearing Gemini's applies_when scopes."""
    records = svc.engine.list_memories(user_id, now=now)
    with tempfile.TemporaryDirectory() as td:
        tmp_cfg = Settings(
            database_url=f"sqlite:///{Path(td) / 'cf.db'}",
            llm_provider="mock",
            llm_allow_inference=False,
            extraction_mode="sync",
        )
        cf_svc = build_services(tmp_cfg, llm=ScriptedLLM(), embedder=svc.engine.embedder, in_memory_checkpoints=True)
        try:
            from app.memory.contracts import MemoryCandidate
            for m in records:
                clean_meta = {k: v for k, v in m.metadata.items() if k not in ("applies_when", "provenance")}
                cf_svc.repo.create_memory(
                    user_id,
                    MemoryCandidate(
                        canonical_key=m.canonical_key,
                        value=m.value,
                        category=m.category,
                        embedding=m.embedding,
                        aux_embedding=None,
                        source_observed_at=m.source_observed_at or now,
                        expires_at=m.expires_at,
                        metadata=clean_meta,
                    ),
                    now=now,
                )
            rows = []
            for step in probes:
                out = cf_svc.engine.retrieve_with_trace(user_id, step["retrieve"], now=now)
                sel = [f"{s.memory.canonical_key}: {s.memory.value}" for s in out.selected]
                chks = run_eval._retrieval_check(sel, step.get("expect_any", []), step.get("expect_none", []))
                rows.append({"query": step["retrieve"], "selected": sel, "checks": chks})
            return rows
        finally:
            cf_svc.close()


def _check_provider_halt(svc, budget: CostGuardedBudget) -> str | None:
    snap = svc.llm.usage.snapshot()
    if budget.stop_reason:
        return budget.stop_reason
    if snap.get("failures"):
        budget.stop(snap.get("last_error_detail") or "provider_error")
        return budget.stop_reason
    if snap.get("unknown_usage_calls"):
        budget.stop("unknown_provider_usage")
        return budget.stop_reason
    return None


def run_live_evaluation(
    *,
    authorize_inference: bool = False,
    model: str | None = None,
    plan_path: Path = PLAN_PATH,
    out_dir: Path | None = None,
    timeout_s: float = 60.0,
    input_rate_per_1m: float | None = None,
    output_rate_per_1m: float | None = None,
) -> dict[str, Any]:
    if not authorize_inference:
        raise SystemExit("Refusing live inference without --authorize-inference.")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    limits = plan["limits"]
    target_model = model or plan["model"]
    in_rate = limits["input_rate_per_1m"] if input_rate_per_1m is None else input_rate_per_1m
    out_rate = limits["output_rate_per_1m"] if output_rate_per_1m is None else output_rate_per_1m
    local = Settings()
    budget = CostGuardedBudget(
        limits["max_requests"],
        limits["max_input_tokens"],
        limits["max_output_tokens"],
        max_cost_usd=limits["max_cost_usd"],
        min_interval_s=limits["min_interval_s"],
        input_rate_per_1m=in_rate,
        output_rate_per_1m=out_rate,
    )

    scenarios: list[dict[str, Any]] = []
    if plan.get("include_targeted_regression", True):
        targ = json.loads(TARGETED_PATH.read_text(encoding="utf-8"))
        for sc in targ["scenarios"]:
            scenarios.append({"group": "targeted_regression", **sc})
    for sc in plan["scenarios"]:
        scenarios.append({"group": "generalization_live", **sc})

    base = datetime.fromisoformat(plan["base_date"])
    t_start = time.time()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        mem_db = d / "live_mem.db"
        ckpt_db = d / "live_ckpt.db"
        cfg = Settings(
            database_url=f"sqlite:///{mem_db}",
            checkpoint_db_path=str(ckpt_db),
            llm_provider=plan["provider"],
            llm_model=target_model,
            llm_allow_inference=True,
            llm_api_key=local.llm_api_key if local.llm_provider == plan["provider"] else "",
            extraction_mode="sync",
            llm_timeout_s=timeout_s,
            llm_max_retries=limits["retries"],
            llm_validation_retries=limits["validation_retries"],
            llm_max_retry_wait_s=0.0,
        )
        svc = build_services(cfg, budget=budget)
        try:
            scenario_reports = []
            clock = 0
            halted_reason: str | None = None
            for sc in scenarios:
                if halted_reason or budget.stop_reason:
                    scenario_reports.append({
                        "id": sc["id"],
                        "group": sc["group"],
                        "user": sc["user"],
                        "incomplete": True,
                        "halt_reason": halted_reason or budget.stop_reason,
                        "passed": False,
                        "checks": [],
                        "memories": [],
                        "memory_records": [],
                    })
                    continue

                threads: dict[str, str] = {}
                tagged_msgs: dict[str, tuple[str, str, str, datetime]] = {}
                checks: list[dict] = []
                replies: list[dict] = []
                trace_logs: list[dict] = []
                cf_rows: list[dict] = []
                now = base
                aborted = False

                for idx, step in enumerate(sc["steps"]):
                    if halted_reason or budget.stop_reason:
                        aborted = True
                        break
                    clock += 2
                    now = base + timedelta(days=step.get("offset_days", 0), minutes=clock)
                    step_user = step.get("user", sc["user"])
                    tid_key = f"{step_user}:{step['thread']}"
                    tid = threads.setdefault(tid_key, svc.assistant.new_thread(step_user))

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
                            "write": (tr or {}).get("write"),
                            "forget": (tr or {}).get("forget"),
                            "forget_resolution": (tr or {}).get("forget_resolution"),
                            "degraded": (tr or {}).get("degraded", False),
                        })
                        if step.get("tag"):
                            tagged_msgs[step["tag"]] = (tid, res.message_id, step["say"], now)
                        if res.status == "degraded":
                            halted_reason = _check_provider_halt(svc, budget) or "response_degraded"
                            budget.stop(halted_reason)
                            aborted = True
                            break
                        if ((tr or {}).get("write") or {}).get("error"):
                            halted_reason = _check_provider_halt(svc, budget) or (tr or {})["write"]["error"]
                            budget.stop(halted_reason)
                            aborted = True
                            break
                        if halted := _check_provider_halt(svc, budget):
                            halted_reason = halted
                            aborted = True
                            break

                        if not step.get("replay", True):
                            sel = []
                            if tr and tr.get("retrieval"):
                                sel_ids = [x["memory_id"] for x in tr["retrieval"].get("selected", [])]
                                by_id = {m.memory_id: m for m in svc.repo.list_memories(step_user, now=now)}
                                sel = [f"{by_id[mid].canonical_key}: {by_id[mid].value}"
                                       for mid in sel_ids if mid in by_id]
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
                                    "evidence": [reply_text[:200]],
                                })
                            if "reply_expect_max_chars" in step:
                                cap = step["reply_expect_max_chars"]
                                checks.append({
                                    "kind": "reply_max_chars",
                                    "pattern": f"len<={cap}",
                                    "passed": len(reply_text) <= cap,
                                    "actual": len(reply_text),
                                    "evidence": [reply_text[:200]],
                                })

                    elif "retrieve" in step:
                        out = svc.engine.retrieve_with_trace(step_user, step["retrieve"], now=now)
                        sel = [f"{s.memory.canonical_key}: {s.memory.value}" for s in out.selected]
                        for chk in run_eval._retrieval_check(sel, step.get("expect_any", []), step.get("expect_none", [])):
                            checks.append({"kind": "retrieval_" + chk["kind"], "query": step["retrieve"], **chk})
                        next_is_retr = idx + 1 < len(sc["steps"]) and "retrieve" in sc["steps"][idx + 1]
                        if sc.get("counterfactual_unscoped_probes") and not next_is_retr and not cf_rows:
                            retr_steps = [s for s in sc["steps"][:idx + 1]
                                          if "retrieve" in s and s.get("user", sc["user"]) == sc["user"]]
                            cf_rows = _counterfactual_unscoped_retrieval(svc, sc["user"], retr_steps, now=now)

                    elif "replay_tag" in step:
                        r_tid, r_mid, r_text, r_now = tagged_msgs[step["replay_tag"]]
                        before_cnt = len(svc.engine.list_memories(sc["user"], now=now))
                        rep1 = svc.assistant.run_turn(sc["user"], r_tid, r_text, observed_at=r_now, replay=True, message_id=r_mid)
                        rep2 = svc.assistant.run_turn(sc["user"], r_tid, r_text, observed_at=r_now - timedelta(seconds=30), replay=True)
                        tr1 = svc.repo.get_trace(sc["user"], rep1.trace_id) if rep1.trace_id else None
                        tr2 = svc.repo.get_trace(sc["user"], rep2.trace_id) if rep2.trace_id else None
                        if halted := _check_provider_halt(svc, budget):
                            halted_reason = halted
                            aborted = True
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

                storage_hits: list[dict] = []
                for tok_key in ("forbidden_storage_tokens", "forbidden_storage_tokens_after_forget"):
                    if sc.get(tok_key) and not aborted:
                        storage_hits.extend(_scan_sqlite_text(mem_db, sc[tok_key], user_id=sc["user"]))
                        storage_hits.extend(_scan_sqlite_text(ckpt_db, sc[tok_key]))
                        checks.append({
                            "kind": tok_key,
                            "pattern": "|".join(sc[tok_key]),
                            "passed": len(storage_hits) == 0,
                            "hits": storage_hits,
                        })

                records = _inspect_memories(svc, sc["user"], now=now)
                texts = [f"{r['canonical_key']}: {r['value']}" for r in records if not r["expires_at"] or datetime.fromisoformat(r["expires_at"]) > now]
                fin = run_eval._final_checks(sc.get("final", {}), texts) if not aborted else []
                passed = (not aborted) and all(
                    c["passed"] for c in checks + fin if c.get("level", "must") in ("must", "must_not")
                )
                scenario_reports.append({
                    "id": sc["id"],
                    "group": sc["group"],
                    "user": sc["user"],
                    "incomplete": aborted,
                    "halt_reason": halted_reason or budget.stop_reason if aborted else None,
                    "passed": passed,
                    "memories": texts,
                    "memory_records": records,
                    "checks": checks + fin,
                    "replies": replies,
                    "traces": trace_logs,
                    "counterfactual_unscoped": cf_rows,
                })

            global_leaks = _scan_sqlite_text(mem_db, [])
            retr_pos = [c for s in scenario_reports for c in s["checks"] if c.get("kind") in ("retrieval_expect_any", "turn_retrieval_expect_any")]
            retr_neg = [c for s in scenario_reports for c in s["checks"] if c.get("kind") in ("retrieval_expect_none", "turn_retrieval_expect_none")]
            usage_snap = run_eval._usage(svc)
            return {
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                "provider": plan["provider"],
                "model": target_model,
                "run_at": datetime.now(timezone.utc).isoformat(),
                "wall_s": round(time.time() - t_start, 1),
                "budget": budget.snapshot(),
                "token_summary": _stage_token_summary(usage_snap, in_rate, out_rate),
                "retrieval_summary": {
                    "positive_passed": sum(1 for c in retr_pos if c["passed"]),
                    "positive_total": len(retr_pos),
                    "negative_passed": sum(1 for c in retr_neg if c["passed"]),
                    "negative_total": len(retr_neg),
                },
                "global_storage_lexicon_hits": global_leaks,
                "scenarios": scenario_reports,
            }
        finally:
            svc.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorize-inference", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--input-rate", type=float, default=None)
    ap.add_argument("--output-rate", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    report = run_live_evaluation(
        authorize_inference=args.authorize_inference,
        model=args.model,
        timeout_s=args.timeout_s,
        input_rate_per_1m=args.input_rate,
        output_rate_per_1m=args.output_rate,
    )
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out_json = args.out or (ROOT / "reports" / f"eval_live_generalization_{ts}.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "saved": str(out_json),
        "budget": report["budget"],
        "token_summary": report["token_summary"]["totals"],
        "retrieval_summary": report["retrieval_summary"],
        "scenarios": [(s["id"], s["passed"], s["incomplete"]) for s in report["scenarios"]],
    }, indent=2))


if __name__ == "__main__":
    main()
