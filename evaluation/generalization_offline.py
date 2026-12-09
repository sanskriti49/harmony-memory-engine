"""Offline controls for the supplied dataset and frozen corrective scenarios.

The no-learning control runs the existing chronological dataset harness. The
targeted control supplies hand-authored outputs to the graph. Neither estimates
the extraction or response quality of an external model.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.config import Settings
from app.llm.mock import ScriptedLLM
from app.memory.contracts import MemoryCandidate
from app.memory.embeddings import SentenceTransformerEmbedder
from app.memory.ingestion import parse_conversations_jsonl
from app.service import build_services
from app.storage.sqlite_repo import WriteRejectedError
from evaluation import run_eval


def _proposal(key, value, evidence, **fields):
    return {"action": "add", "key": key, "value": value, "evidence": evidence, **fields}


def _targeted(root, embedder):
    spec = json.loads((root / "annotations" / "targeted_regression.json").read_text(encoding="utf-8"))

    def complete_search_forget(messages):
        return {"scope": "group", "targets": [
            line.split(":", 1)[0] for line in messages[-1]["content"].splitlines()
            if line.startswith("F") and "job search" in line.lower().replace("_", " ")
        ]}

    fixtures = [
        [
            [_proposal("project.billing", "Building a billing portal at work", "billing portal at work", kind="project"),
             _proposal("project.gardening", "Building a gardening tracker", "gardening tracker", kind="project")],
            [_proposal("project.gardening", "Finished the billing portal", "finished the billing portal",
                       action="update", target="project.gardening", kind="project")],
        ],
        [
            [_proposal("residence.city", "Lives in Porto", "live in Porto", applies_when="suggesting local recreation and excursions from the home city"),
             _proposal("units.mass.baking", "Uses grams when baking", "measure baking ingredients in grams not cups",
                       kind="preference", applies_when="weighing recipe ingredients for making bread"),
             _proposal("profession.business", "Operates a bookshop named Page Turner", "run a small bookshop called Page Turner",
                       applies_when="budgeting and buying equipment for the user's retail store")],
            [_proposal("project.novel", "Writing a sci-fi novel", "writing a sci-fi novel", kind="project",
                       applies_when="editing dialogue and revising chapters in the user's manuscript")],
        ],
        [
            [_proposal("career.experience", "Has 7 years of backend engineering experience", "7 years of backend engineering experience")],
            [_proposal("residence.city", "Lives in Hyderabad", "moved to Hyderabad"),
             _proposal("search.space", "Looking for coworking spaces", "Need recommendations for coworking spaces")],
            [_proposal("goal.job_search", "Looking for a new job in staff engineering", "looking for a new job",
                       kind="goal"),
             _proposal("project.portfolio", "Portfolio intro emphasizes calm systems", "I build calm systems",
                       kind="project", applies_when="job search application material")],
        ],
        [
            [],
            [_proposal("reply.format", "Prefers bullet points", "always give me options as bullet points",
                       kind="communication_preference", applies_when="always")],
        ],
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        cfg = Settings(database_url=f"sqlite:///{path / 'targeted.db'}", llm_provider="mock",
                       llm_allow_inference=False, extraction_mode="sync")
        llm = ScriptedLLM()
        svc = build_services(cfg, llm=llm, embedder=embedder, in_memory_checkpoints=True)
        try:
            base = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
            results = []
            for scenario, scripted in zip(spec["scenarios"], fixtures, strict=True):
                user = scenario["user"]
                llm.add("extraction", *({"memories": proposals} for proposals in scripted))
                if scenario["id"] == "one_time_search_and_job_search_forgetting":
                    llm.add("forget_resolve", complete_search_forget)
                threads = {}
                checks = []
                for i, step in enumerate(scenario["steps"]):
                    now = base + timedelta(minutes=i)
                    if step["thread"] not in threads:
                        threads[step["thread"]] = svc.assistant.new_thread(user)
                    if "say" in step:
                        svc.assistant.run_turn(user, threads[step["thread"]], step["say"], observed_at=now, replay=True)
                    if "retrieve" in step:
                        result = svc.engine.retrieve_with_trace(user, step["retrieve"], now=now)
                        selected = [f"{s.memory.canonical_key}: {s.memory.value}" for s in result.selected]
                        checks.extend(run_eval._retrieval_check(selected, step.get("expect_any", []), step.get("expect_none", [])))
                values = run_eval._mem_texts(svc, user, now=now)
                checks.extend(run_eval._final_checks(scenario.get("final", {}), values))
                results.append({"scenario": scenario["id"], "checks": checks})
            return results
        finally:
            svc.close()


def _historical_retrieval(root, dataset, embedder):
    """Freeze candidate content across revisions. Report prior-memory availability."""
    historical = json.loads((root / "reports" / "eval_all_20261209T053941.json").read_text(encoding="utf-8"))
    frozen = {c["conversation_id"]: c for c in historical["dataset"]["per_conversation"]}
    annotations = json.loads((root / "annotations" / "dataset_expectations.json").read_text(encoding="utf-8"))
    probes = {row["conversation_id"]: row for row in annotations["retrieval"]}
    previous = {}
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Settings(database_url=f"sqlite:///{Path(tmp) / 'historical.db'}", llm_provider="mock",
                       llm_allow_inference=False, extraction_mode="sync")
        svc = build_services(cfg, llm=ScriptedLLM(), embedder=embedder, in_memory_checkpoints=True)
        try:
            for conv in parse_conversations_jsonl(dataset, strict=True).conversations:
                cid, user = conv.conversation_id, conv.user_id
                if cid in probes:
                    # Each query gets its own isolated copy of the preceding state.
                    state = previous.get(user, [])
                    pairs = [row.split(": ", 1) for row in state]
                    vectors = embedder.embed([value for _, value in pairs])
                    skipped = 0
                    for (key, value), vector in zip(pairs, vectors):
                        try:
                            svc.repo.create_memory(cid, MemoryCandidate(
                                canonical_key=key, value=value, embedding=vector.tolist(),
                                metadata={"embedding_model": embedder.name},
                            ), now=conv.started_at)
                        except WriteRejectedError:
                            skipped += 1
                    q = next(m.content for m in conv.messages if m.is_user_authored)
                    result = svc.engine.retrieve_with_trace(cid, q, now=conv.started_at)
                    selected = [f"{s.memory.canonical_key}: {s.memory.value}" for s in result.selected]
                    spec = probes[cid]
                    for check in run_eval._retrieval_check(selected, spec.get("expect_any", []), spec.get("expect_none", [])):
                        checks.append({"conversation": cid, "eligible_seed_count": len(state) - skipped,
                                       "seed_matches_gold": any(re.search(check["pattern"], row, re.I) for row in state),
                                       **check})
                previous[user] = frozen[cid]["memories_after"]
            return checks
        finally:
            svc.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=run_eval.ROOT.parent / "data" / "conversations.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    embedder = SentenceTransformerEmbedder()
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        llm = ScriptedLLM()
        llm.add("extraction", *({"memories": []} for _ in range(100)))
        cfg = Settings(database_url=f"sqlite:///{Path(tmp) / 'dataset.db'}", llm_provider="mock",
                       llm_allow_inference=False, extraction_mode="sync")
        svc = build_services(cfg, llm=llm, embedder=embedder, in_memory_checkpoints=True)
        stack.callback(svc.close)
        control = SimpleNamespace(dataset=args.dataset, budget=SimpleNamespace(stop_reason=None))
        with patch.object(run_eval, "_services", return_value=svc):
            dataset = run_eval.run_dataset(control, Path(tmp))
    report = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "embedding_model": embedder.name,
        "dataset_no_learning": dataset,
        "historical_snapshot_retrieval": _historical_retrieval(run_eval.ROOT, args.dataset, embedder),
        "scripted_targeted": _targeted(run_eval.ROOT, embedder),
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
