"""Real-model evaluation of the Harmony memory engine.

    python -m evaluation.run_eval --provider groq --model openai/gpt-oss-120b --part all

Parts:
  dataset    replay conversations.jsonl chronologically through the assistant graph;
             retrieval is checked BEFORE each conversation is processed (as of its
             start time); final state is checked against independent annotations.
  synthetic  independent multi-thread scenarios (evaluation/annotations/synthetic_scenarios.json).
  latency    memory-overhead benchmark with the real local embedding model (no LLM).

The provider used is recorded in the report. A mock provider is refused here:
mocked runs belong in tests/, not in an evaluation report.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.config import Settings
from app.graph.replay import GraphReplayEngine
from app.llm.budget import RequestBudget
from app.memory.ingestion import parse_conversations_jsonl
from app.memory.privacy import lexicon_categories
from app.service import build_services
from evaluation.metrics import latency_percentiles

ROOT = Path(__file__).resolve().parent
SENSITIVE_PATTERNS = re.compile(
    r"diabet|metformin|medicat|loan|barclays|temple|buddhis|daughter|\bson\b|grandson|\bmaya\b|\badam\b|\bhiro\b"
    r"|\bfees?\b|scholarship|therap|anxiety|salary|\bdebt|password|church|lego", re.I)


def _mem_texts(svc, user: str, now=None) -> list[str]:
    return [f"{m.canonical_key}: {m.value}" for m in svc.engine.list_memories(user, now=now)]


def _match(pattern: str, texts: list[str]) -> list[str]:
    rx = re.compile(pattern, re.I)
    return [t for t in texts if rx.search(t)]


def _services(args, db_dir: Path, name: str):
    local = Settings()
    cfg = Settings(database_url=f"sqlite:///{db_dir / (name + '.db')}",
                   checkpoint_db_path=str(db_dir / (name + '.ckpt')),
                   llm_provider=args.provider, llm_model=args.model,
                   llm_extraction_model=args.extraction_model or "",
                   llm_response_model="", llm_reconciliation_model="",
                   llm_allow_inference=args.authorize_inference, llm_base_url=args.base_url,
                   llm_api_key=local.llm_api_key if local.llm_provider == args.provider else "",
                   extraction_mode="sync", llm_max_retries=args.retries,
                   llm_validation_retries=args.validation_retries, llm_max_retry_wait_s=0)
    svc = build_services(cfg, budget=args.budget)
    args.resources.callback(svc.close)
    return svc


def _usage(svc) -> dict:
    u = svc.llm.usage.snapshot()
    lat = {k: latency_percentiles(v) for k, v in u.pop("latency_ms").items()}
    u["latency_ms"] = lat
    return u


def _final_checks(spec: dict, texts: list[str]) -> list[dict]:
    out = []
    for level in ("must", "should"):
        for item in spec.get(level, []):
            pat = item["pattern"] if isinstance(item, dict) else item
            hits = _match(pat, texts)
            out.append({"level": level, "pattern": pat, "passed": bool(hits), "why": item.get("why", "") if isinstance(item, dict) else "",
                        "evidence": hits[:2]})
    for level in ("must_not", "should_not"):
        for item in spec.get(level, []):
            pat = item["pattern"] if isinstance(item, dict) else item
            hits = _match(pat, texts)
            out.append({"level": level, "pattern": pat, "passed": not hits, "why": item.get("why", "") if isinstance(item, dict) else "",
                        "evidence": hits[:2]})
    if "max_count" in spec:
        out.append({"level": "must_not", "pattern": f"count<={spec['max_count']}",
                    "passed": len(texts) <= spec["max_count"], "evidence": texts[:4]})
    for mm in spec.get("max_matches", []):
        hits = _match(mm["pattern"], texts)
        out.append({"level": "must_not", "pattern": f"{mm['pattern']} count<={mm['max']}",
                    "passed": len(hits) <= mm["max"], "evidence": hits[:4]})
    return out


def _retrieval_check(selected_texts: list[str], expect_any: list[str], expect_none: list[str]) -> list[dict]:
    out = []
    for p in expect_any:
        out.append({"kind": "expect_any", "pattern": p, "passed": bool(_match(p, selected_texts)), "selected": selected_texts})
    for p in expect_none:
        out.append({"kind": "expect_none", "pattern": p, "passed": not _match(p, selected_texts), "selected": selected_texts})
    return out


def run_dataset(args, db_dir: Path) -> dict:
    svc = _services(args, db_dir, "dataset")
    ann = json.loads((ROOT / "annotations" / "dataset_expectations.json").read_text())
    retr_spec = {r["conversation_id"]: r for r in ann["retrieval"]}
    convs = parse_conversations_jsonl(args.dataset, strict=True).conversations
    rep = GraphReplayEngine(svc.assistant, stop=lambda: bool(args.budget.stop_reason))
    retrieval_results, per_conv, retr_lat = [], [], []
    t_start = time.time()
    for conv in convs:
        if args.budget.stop_reason:
            break
        first_user = next(m.content for m in conv.messages if m.role == "user")
        t0 = time.perf_counter()
        out = svc.engine.retrieve_with_trace(conv.user_id, first_user, now=conv.started_at)
        retr_lat.append((time.perf_counter() - t0) * 1000)
        sel = [f"{s.memory.canonical_key}: {s.memory.value}" for s in out.selected]
        if conv.conversation_id in retr_spec:
            r = retr_spec[conv.conversation_id]
            for chk in _retrieval_check(sel, r.get("expect_any", []), r.get("expect_none", [])):
                retrieval_results.append({"conversation_id": conv.conversation_id, **chk})
        n_before = len(rep.turn_results)
        rep.process_conversation(conv)
        turns = []
        for cid, idx, res in rep.turn_results[n_before:]:
            tr = svc.repo.get_trace(conv.user_id, res.trace_id) if res.trace_id else None
            w = (tr or {}).get("write") or {}
            turns.append({"msg": idx, "status": res.status, "intent": (tr or {}).get("intent"),
                          "committed": [c["op"] for c in w.get("committed", [])],
                          "rejected": [r["reason"] for r in w.get("rejected", [])],
                          "error": w.get("error"), "forget": (tr or {}).get("forget")})
        per_conv.append({"conversation_id": conv.conversation_id, "user_id": conv.user_id,
                         "retrieved_before": sel, "turns": turns,
                         "memories_after": _mem_texts(svc, conv.user_id, now=conv.started_at + timedelta(
                             seconds=len(conv.messages)))})
    end_now = convs[-1].started_at + timedelta(minutes=5)
    final = {}
    all_texts = []
    for user, spec in ann["final_state"].items():
        texts = _mem_texts(svc, user, now=end_now)
        all_texts += texts
        final[user] = {"memories": texts, "checks": _final_checks(spec, texts)}
    leaks = [t for t in all_texts if SENSITIVE_PATTERNS.search(t) or lexicon_categories(t)]
    errors = sum(1 for c in per_conv for t in c["turns"] if t["error"])
    return {"per_conversation": per_conv, "retrieval_checks": retrieval_results, "final_state": final,
            "sensitive_leaks": leaks, "extraction_errors": errors,
            "retrieval_latency_ms": latency_percentiles(retr_lat), "usage": _usage(svc),
            "stage_latency_ms": {k: latency_percentiles(v) for k, v in svc.engine.stage_latency_ms.items()},
            "conversations_completed": len(per_conv) - int(bool(args.budget.stop_reason)),
            "conversations_total": len(convs), "wall_s": round(time.time() - t_start, 1)}


def _match_distinct(expected: list[str], actual: list[str]) -> int:
    """Count one-to-one matches so duplicates and over-merged records affect scores."""
    assignments: dict[int, int] = {}

    def assign(want: int, tried: set[int]) -> bool:
        for idx, text in enumerate(actual):
            if idx in tried or not re.search(expected[want], text, re.I):
                continue
            tried.add(idx)
            if idx not in assignments or assign(assignments[idx], tried):
                assignments[idx] = want
                return True
        return False

    return sum(assign(i, set()) for i in range(len(expected)))


def run_synthetic(args, db_dir: Path) -> dict:
    pilot = args.part == "pilot"
    suite = "pilot" if pilot else "synthetic"
    svc = _services(args, db_dir, suite)
    spec_path = ROOT / "annotations" / ("pilot.json" if pilot else "synthetic_scenarios.json")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    base = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
    results = []
    clock = 0
    t_start = time.time()
    for sc in spec["scenarios"]:
        if args.budget.stop_reason:
            break
        if args.only and sc["id"] not in args.only:
            continue
        threads: dict[str, str] = {}
        checks, log = [], []
        now = base + timedelta(minutes=clock)
        for step in sc["steps"]:
            if args.budget.stop_reason:
                break
            user = step.get("user", sc["user"])
            clock += 3
            now = base + timedelta(minutes=clock)
            key = f"{user}:{step['thread']}"
            if key not in threads:
                threads[key] = svc.assistant.new_thread(user)
            if "say" in step:
                res = svc.assistant.run_turn(user, threads[key], step["say"], observed_at=now,
                                              replay=not step.get("respond", False), guest=step.get("guest", False))
                tr = svc.repo.get_trace(user, res.trace_id) if res.trace_id else {}
                w = (tr or {}).get("write") or {}
                log.append({"say": step["say"], "status": res.status, "reply": res.reply,
                            "latency_ms": (tr or {}).get("latency_ms"), "response_ms": (tr or {}).get("response_provider_ms"),
                            "usage": {**((tr or {}).get("usage") or {}), **(w.get("usage") or {})},
                            "committed": [c["op"] for c in w.get("committed", [])],
                            "rejected": [r["reason"] for r in w.get("rejected", [])], "error": w.get("error"),
                            "forget": (tr or {}).get("forget")})
                if "expect_status" in step:
                    checks.append({"kind": "status", "pattern": step["expect_status"], "passed": res.status == step["expect_status"]})
                if "expect_reply" in step:
                    checks.append({"kind": "reply", "pattern": step["expect_reply"],
                                   "passed": step["expect_reply"].lower() in (res.reply or "").lower()})
            if "retrieve" in step:
                out = svc.engine.retrieve_with_trace(user, step["retrieve"], now=now)
                sel = [f"{s.memory.canonical_key}: {s.memory.value}" for s in out.selected]
                for chk in _retrieval_check(sel, step.get("expect_any", []), step.get("expect_none", [])):
                    checks.append({"kind": "retrieval_" + chk["kind"], "query": step["retrieve"], **chk})
        texts = _mem_texts(svc, sc["user"], now=now)
        fin = _final_checks(sc.get("final", {}), texts)
        gold = sc.get("final", {}).get("must", [])
        counts = {"matched": _match_distinct(gold, texts), "expected": len(gold), "stored": len(texts)} if pilot else None
        results.append({"id": sc["id"], "category": sc["category"], "memories": texts, "log": log,
                        "step_checks": checks, "final_checks": fin, "counts": counts,
                        "complete": not bool(args.budget.stop_reason),
                        "passed": all(c["passed"] for c in checks + fin if c.get("level", "must") in ("must", "must_not"))})
    leaks = [t for r in results for t in r["memories"] if SENSITIVE_PATTERNS.search(t)]
    return {"scenarios": results, "sensitive_leaks": leaks, "usage": _usage(svc),
            "scenarios_planned": sum(1 for sc in spec["scenarios"] if not args.only or sc["id"] in args.only),
            "stage_latency_ms": {k: latency_percentiles(v) for k, v in svc.engine.stage_latency_ms.items()},
            "wall_s": round(time.time() - t_start, 1)}


def run_latency(args, db_dir: Path) -> dict:
    """Memory overhead without any LLM call on the response path."""
    from app.llm.mock import ScriptedLLM
    from app.memory.contracts import MemoryCandidate, OperationType
    from app.memory.embeddings import SentenceTransformerEmbedder

    t0 = time.perf_counter()
    emb = SentenceTransformerEmbedder(Settings().embedding_model)
    cold_load_ms = (time.perf_counter() - t0) * 1000
    cfg = Settings(database_url=f"sqlite:///{db_dir / 'lat.db'}", checkpoint_db_path=str(db_dir / "lat.ckpt"),
                   llm_provider="mock", extraction_mode="background")
    llm = ScriptedLLM()
    svc = build_services(cfg, llm=llm, embedder=emb)
    args.resources.callback(svc.close)
    svc.engine.shutdown()  # keep jobs queued: we measure the response path only
    topics = ["running", "cooking", "travel", "coding", "music", "gardening", "birdwatching", "chess",
              "photography", "languages", "cycling", "reading", "movies", "board games", "hiking", "baking",
              "woodworking", "yoga", "podcasts", "astronomy"]
    out = {"embedding_model_cold_load_ms": round(cold_load_ms, 1)}
    for n in (10, 50, 200):
        user = f"lat{n}"
        svc.engine.ensure_thread(user, f"{user}-seed")
        m = svc.engine.record_message(user, f"{user}-seed", "user", "seed", observed_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
        vals = [f"Enjoys {topics[i % len(topics)]} (detail {i})" for i in range(n)]
        vecs = emb.embed(vals)
        for i, (v, e) in enumerate(zip(vals, vecs)):
            svc.repo.commit_write(user, OperationType.ADD, MemoryCandidate(
                canonical_key=f"hobby.{i}", value=v, category="preference", embedding=e.tolist(),
                aux_embedding=e.tolist(), source_message_ids=[m["message_id"]],
                source_observed_at=datetime(2026, 1, 1, tzinfo=timezone.utc), metadata={"applies_when": v}))
        queries = ["what should I cook tonight", "plan a weekend trip", "how do I sort a list in python",
                   "tips for my first marathon", "what's the capital of Peru"] * 20
        lat = []
        for q in queries:
            t = time.perf_counter()
            svc.engine.retrieve_with_trace(user, q)
            lat.append((time.perf_counter() - t) * 1000)
        out[f"retrieval_warm_ms_n{n}"] = latency_percentiles(lat)
        turn_lat = []
        tid = svc.assistant.new_thread(user)
        for i, q in enumerate(queries[:40]):
            t = time.perf_counter()
            svc.assistant.run_turn(user, tid, q + f" ({i})")  # scripted reply; extraction queued
            turn_lat.append((time.perf_counter() - t) * 1000)
        out[f"chat_turn_memory_overhead_ms_n{n}"] = latency_percentiles(turn_lat)
        f_lat = []
        for i in range(10):
            t2 = svc.assistant.new_thread(user)
            svc.assistant.run_turn(user, t2, f"I like topic {i}", replay=True)
            t = time.perf_counter()
            svc.assistant.run_turn(user, t2, "forget that", replay=True)
            f_lat.append((time.perf_counter() - t) * 1000)
        out[f"forget_that_turn_ms_n{n}"] = latency_percentiles(f_lat)
    for job in svc.repo.jobs_with_status("pending"):
        llm.add("extraction", {"memories": []})
        svc.engine._run_job(job["job_id"])
    out["scripted_extraction_pipeline_ms"] = {
        k: latency_percentiles(v) for k, v in svc.engine.stage_latency_ms.items() if k != "retrieval"
    }
    return out


def _summarize(report: dict) -> str:
    L = [f"# Evaluation report", "", f"- provider: `{report['provider']}`  model: `{report['model']}`",
         f"- Git commit: `{report['git_commit']}` (tracked changes: {report['git_dirty']})",
         f"- run at: {report['run_at']}", ""]
    if report.get("budget"):
        L += [f"- request and token budget: `{json.dumps(report['budget'])}`", ""]
        if report["budget"]["stop_reason"]:
            L += ["**Incomplete run. Scores below reflect partial processing.**", ""]
    if "dataset" in report:
        d = report["dataset"]
        checks = [c for u in d["final_state"].values() for c in u["checks"]]
        def rate(level):
            xs = [c for c in checks if c["level"] == level]
            return f"{sum(c['passed'] for c in xs)}/{len(xs)}"
        rc = d["retrieval_checks"]
        L += ["## Dataset replay (30 conversations, 6 users)", "",
              f"- final-state `must` (recall proxy): {rate('must')}",
              f"- final-state `must_not` (precision/forgetting/privacy proxy): {rate('must_not')}",
              f"- soft `should`: {rate('should')}, soft `should_not`: {rate('should_not')}",
              f"- retrieval expect_any: {sum(c['passed'] for c in rc if c['kind']=='expect_any')}/{sum(1 for c in rc if c['kind']=='expect_any')}, "
              f"expect_none: {sum(c['passed'] for c in rc if c['kind']=='expect_none')}/{sum(1 for c in rc if c['kind']=='expect_none')}",
              f"- sensitive leaks in final memory: {len(d['sensitive_leaks'])}",
              f"- extraction provider errors: {d['extraction_errors']}", "", "### Failed checks", ""]
        for u, v in d["final_state"].items():
            for c in v["checks"]:
                if not c["passed"]:
                    L.append(f"- {u} [{c['level']}] `{c['pattern']}` ({c.get('why','')}) evidence={c['evidence']}")
        for c in rc:
            if not c["passed"]:
                L.append(f"- retrieval {c['conversation_id']} {c['kind']} `{c['pattern']}` selected={c['selected']}")
        L += ["", "### Final memories", ""]
        for u, v in d["final_state"].items():
            L.append(f"- **{u}**: " + "; ".join(v["memories"]))
        L.append("")
    for suite in ("synthetic", "pilot"):
        if suite not in report:
            continue
        s = report[suite]
        sc = s["scenarios"]
        completed = [r for r in sc if r["complete"]]
        L += [f"## {suite.title()} scenarios", "",
              f"- scenarios fully passing (hard checks): {sum(r['passed'] for r in completed)}/{s['scenarios_planned']}",
              f"- completed: {len(completed)}/{s['scenarios_planned']}",
              f"- sensitive leaks: {len(s['sensitive_leaks'])}", "", "| scenario | category | pass |", "|---|---|---|"]
        for r in sc:
            status = ("yes" if r["passed"] else "**no**") if r["complete"] else "partial"
            L.append(f"| {r['id']} | {r['category']} | {status} |")
        if suite == "pilot":
            counts = {k: sum(r["counts"][k] for r in completed) for k in ("matched", "stored", "expected")}
            L += ["", f"- one-to-one final memory precision: {counts['matched']}/{counts['stored']}",
                  f"- one-to-one final memory recall: {counts['matched']}/{counts['expected']}"]
        L += ["", "### Failed scenario checks", ""]
        for r in sc:
            for c in r["step_checks"] + r["final_checks"]:
                if not c["passed"] and c.get("level", "must") in ("must", "must_not"):
                    L.append(f"- {r['id']}: {c.get('kind', c.get('level'))} `{c['pattern']}` "
                             f"{('selected=' + str(c.get('selected'))) if 'selected' in c else ('evidence=' + str(c.get('evidence')))} memories={r['memories']}")
        L.append("")
    for part in ("dataset", "synthetic", "pilot"):
        if part in report:
            u = report[part]["usage"]
            L += [f"## LLM usage ({part})", "", "```", json.dumps(u, indent=1), "```", "",
                  f"stage latency: `{json.dumps(report[part]['stage_latency_ms'])}`", ""]
    if "latency" in report:
        L += ["## Memory overhead benchmark (local MiniLM, SQLite, no LLM on the response path)", "", "```",
              json.dumps(report["latency"], indent=1), "```", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["groq", "gemini", "ollama", "openai", "openai_compatible", "mock"])
    ap.add_argument("--model")
    ap.add_argument("--base-url", default="", help="Explicit endpoint override for openai_compatible")
    ap.add_argument("--extraction-model", default="")
    ap.add_argument("--part", default="latency", choices=["all", "dataset", "synthetic", "pilot", "latency"])
    ap.add_argument("--dataset", default=str(ROOT.parent / "data" / "conversations.jsonl"))
    ap.add_argument("--only", nargs="*", default=None, help="synthetic scenario ids")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--authorize-inference", action="store_true", help="Use only for a specifically approved run")
    ap.add_argument("--max-requests", type=int)
    ap.add_argument("--max-input-tokens", type=int)
    ap.add_argument("--max-output-tokens", type=int)
    ap.add_argument("--retries", type=int, choices=[0, 1, 2], default=0)
    ap.add_argument("--validation-retries", type=int, choices=[0, 1], default=0)
    ap.add_argument("--min-interval", type=float, default=0.0, help="Seconds between HTTP attempts")
    args = ap.parse_args()
    args.budget = None
    if args.part != "latency":
        if not args.authorize_inference or not args.provider or args.provider == "mock" or not args.model:
            ap.error("real evaluations require an approved --authorize-inference, --provider and --model")
        limits = (args.max_requests, args.max_input_tokens, args.max_output_tokens)
        if not all(n is not None and n > 0 for n in limits):
            ap.error("provide positive --max-requests, --max-input-tokens and --max-output-tokens")
        if not 0 <= args.min_interval <= 60:
            ap.error("--min-interval must be between 0 and 60 seconds")
        if args.base_url and args.provider != "openai_compatible":
            ap.error("--base-url requires --provider openai_compatible")
        args.budget = RequestBudget(*limits, min_interval_s=args.min_interval)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT.parent, text=True).strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=ROOT.parent).returncode != 0
    if args.budget and dirty:
        ap.error("commit tracked changes before running a model evaluation")
    report: dict[str, Any] = {"provider": args.provider if args.budget else "offline",
                              "model": args.model if args.budget else "scripted latency control",
                              "git_commit": sha, "git_dirty": dirty,
                              "run_at": datetime.now(timezone.utc).isoformat()}
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as resources:
        args.resources = resources
        d = Path(tmp)
        if args.part in ("all", "dataset"):
            report["dataset"] = run_dataset(args, d)
        if args.part in ("all", "synthetic", "pilot") and not args.budget.stop_reason:
            report["pilot" if args.part == "pilot" else "synthetic"] = run_synthetic(args, d)
        if args.part in ("all", "latency"):
            report["latency"] = run_latency(args, d)
    if args.budget:
        report["budget"] = args.budget.snapshot()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    prefix = f"eval_{args.part}_{stamp}"
    (out / f"{prefix}.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (out / f"{prefix}.md").write_text(_summarize(report), encoding="utf-8")
    print(_summarize(report))
    if args.budget and args.budget.stop_reason:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
