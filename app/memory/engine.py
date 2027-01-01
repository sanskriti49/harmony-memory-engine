"""MemoryEngine: the single implementation of memory policy and persistence
used by the LangGraph assistant, the REST API, the background worker and the
evaluation harness.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from app.llm.base import LLMError, LLMInvalidOutputError, LLMProvider
from app.llm.personal import acting_for
from app.memory.contracts import MemoryRecord, OperationType, RetrievalResult
from app.memory.embeddings import Embedder, valid_content_vectors
from app.memory.extraction import Proposal, extract, is_passing_request
from app.memory.reconcile import Plan, plan_operations
from app.memory.retrieval import RetrievalOutcome, retrieve
from app.memory.review import ReviewQueue
from app.memory.text import is_plain_question, is_trivial_ack, overlap
from app.memory.privacy import is_guest_source, is_injection_source
from app.preferences import KINDS, load_preferences
from app.storage.sqlite_repo import (
    DuplicateKeyError,
    MemoryNotFoundError,
    SQLiteMemoryRepository,
    StaleRevisionError,
    WriteRejectedError,
)

log = logging.getLogger("harmony.memory")

MAX_EXISTING_IN_PROMPT = 12
WORKERS = 4  # people learned from at the same time. One person's messages are always taken in order.


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ProposalBatch:
    user_id: str
    thread_id: str
    message_ids: list[str]
    user_texts: list[str]
    observed_at: datetime
    now: datetime
    proposals: list[Proposal] = field(default_factory=list)
    alias_map: dict[str, MemoryRecord] = field(default_factory=dict)
    all_records: list[MemoryRecord] = field(default_factory=list)
    skipped_reason: Optional[str] = None


@dataclass
class WriteReport:
    committed: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    error: Optional[str] = None
    skipped_reason: Optional[str] = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    waiting: list[str] = field(default_factory=list)  # review ids, never values

    def as_dict(self) -> dict:
        return {"committed": self.committed, "rejected": self.rejected, "error": self.error,
                "skipped_reason": self.skipped_reason, "timings_ms": self.timings_ms, "usage": self.usage,
                "waiting": self.waiting}


class MemoryEngine:
    def __init__(
        self,
        repo: SQLiteMemoryRepository,
        llm: Optional[LLMProvider],
        embedder: Embedder,
        *,
        extraction_mode: str = "background",
        extraction_model: Optional[str] = None,
        reconciliation_model: Optional[str] = None,
        start_worker: bool = True,
    ) -> None:
        self.repo = repo
        self.reviews = ReviewQueue(self)
        self.verdicts: dict[str, dict] = {}  # Tune-up's model answers, per user, until a memory changes
        self.llm = llm
        self.embedder = embedder
        self.extraction_mode = extraction_mode
        self.extraction_model = extraction_model or None
        self.reconciliation_model = reconciliation_model or self.extraction_model
        self.stats = {"jobs_done": 0, "jobs_failed": 0, "jobs_cancelled": 0}
        self.stage_latency_ms: dict[str, list[float]] = {}
        self._work = threading.Condition()
        self._work_ready = False
        self._working = 0
        self._claiming = threading.Lock()
        self._busy_users: set[str] = set()
        self._workers: list[threading.Thread] = []
        self._stop = threading.Event()
        self._user_locks = [threading.RLock() for _ in range(128)]
        if extraction_mode == "background" and start_worker:
            self._start_workers()

    def user_lock(self, user_id: str):
        return self._user_locks[hash(user_id) % len(self._user_locks)]

    def ensure_thread(self, user_id: str, thread_id: str, now: Optional[datetime] = None) -> None:
        self.repo.ensure_thread(user_id, thread_id, now=now)

    def record_message(self, user_id: str, thread_id: str, role: str, content: str,
                       observed_at: Optional[datetime] = None, message_id: Optional[str] = None) -> dict:
        return self.repo.append_message(user_id, thread_id, role, content,
                                        observed_at or utcnow(), message_id=message_id)

    def list_memories(self, user_id: str, now: Optional[datetime] = None) -> list[MemoryRecord]:
        return self.repo.list_memories(user_id, now=now)

    def retrieve_with_trace(self, user_id: str, query: str, *, now: Optional[datetime] = None,
                            context_query: str = "", k: int = 5) -> RetrievalOutcome:
        t0 = time.perf_counter()
        out = retrieve(self.repo, self.embedder, user_id, query, now=now, context_query=context_query, k=k)
        ms = (time.perf_counter() - t0) * 1000
        out.trace["latency_ms"] = round(ms, 2)
        self._lat("retrieval", ms)
        return out

    def retrieve(self, user_id: str, query: str, k: int = 5, now: Optional[datetime] = None) -> list[RetrievalResult]:
        """MemoryEngineProtocol adapter for the replay harness."""
        out = self.retrieve_with_trace(user_id, query, now=now, k=k)
        return [RetrievalResult(memory=s.memory, score=s.score) for s in out.selected]

    def _lat(self, stage: str, ms: float) -> None:
        samples = self.stage_latency_ms.setdefault(stage, [])
        samples.append(ms)
        if len(samples) >= 4096:
            del samples[:2048]

    def propose(self, user_id: str, thread_id: str, message_ids: list[str],
                now: Optional[datetime] = None) -> ProposalBatch:
        """Stage 1: load user-authored sources and ask the LLM for proposals.

        Raises LLMError on provider failure (caller decides; nothing is mutated).
        """
        msgs = [self.repo.get_message(user_id, mid) for mid in message_ids]
        usable = [m for m in msgs if m and m["role"] == "user" and not m["no_store"] and not m["redacted"]
                  and m["thread_id"] == thread_id]
        observed = max((m["observed_at"] for m in usable), default=now or utcnow())
        batch = ProposalBatch(user_id, thread_id, [m["message_id"] for m in usable],
                              [m["content"] for m in usable if m["content"] is not None], observed, now or observed)
        if not usable:
            batch.skipped_reason = "no_storable_user_message"
            return batch
        if len(batch.user_texts) != len(usable):
            batch.skipped_reason = "source_unavailable"
            return batch
        if any(is_guest_source(m["content"]) for m in usable) or self.repo.thread_is_guest(user_id, thread_id):
            batch.skipped_reason = "guest"
            return batch
        if any(is_injection_source(m["content"]) for m in usable):
            batch.skipped_reason = "injection_source"
            return batch
        if all(is_trivial_ack(m["content"]) for m in usable):
            batch.skipped_reason = "trivial_ack"
            return batch
        if all(is_plain_question(m["content"]) for m in usable):
            batch.skipped_reason = "question"
            return batch
        if self.repo.thread_do_not_store(user_id, thread_id):
            batch.skipped_reason = "thread_do_not_store"
            return batch
        if self.llm is None:
            raise LLMError("no LLM provider configured")

        first_idx = min(m["idx"] for m in usable)
        ctx = [(m["role"], m["content"]) for m in
               self.repo.recent_messages(user_id, thread_id, limit=2, before_idx=first_idx, for_model=True)
               if not m["redacted"] and not m["no_store"] and m["observed_at"] <= observed]
        batch.all_records = self.repo.list_memories(user_id, include_expired=True, now=batch.now)
        existing = [r for r in batch.all_records if (r.expires_at is None or r.expires_at > batch.now)
                    and (r.source_observed_at is None or r.source_observed_at <= observed)]
        if len(existing) > MAX_EXISTING_IN_PROMPT:
            q = self.embedder.embed([" ".join(batch.user_texts)])[0]
            vecs = valid_content_vectors(self.embedder, existing)
            def sim(r: MemoryRecord) -> float:
                semantic = float(np.dot(q, vecs[r.memory_id]))
                return semantic + 0.25 * overlap(" ".join(batch.user_texts), f"{r.canonical_key} {r.value}")
            existing = sorted(existing, key=sim, reverse=True)[:MAX_EXISTING_IN_PROMPT]
        batch.alias_map = {f"E{i + 1}": r for i, r in enumerate(existing)}

        t0 = time.perf_counter()
        result = extract(
            self.llm,
            new_user_messages=batch.user_texts,
            context=ctx,
            existing=[(a, r.canonical_key, r.value) for a, r in batch.alias_map.items()],
            today=batch.observed_at.date(),
            model=self.extraction_model,
        )
        self._lat("extraction_llm", (time.perf_counter() - t0) * 1000)
        batch.proposals = [p for p in result.memories if not is_passing_request(p, batch.user_texts)]
        return batch

    def plan(self, batch: ProposalBatch) -> Plan:
        """Stage 2+3: privacy validation and reconciliation (deterministic + rare LLM adjudication)."""
        t0 = time.perf_counter()
        plan = plan_operations(
            batch.proposals,
            alias_map=batch.alias_map,
            user_texts=batch.user_texts,
            all_records=batch.all_records,
            embedder=self.embedder,
            llm=self.llm,
            now=batch.now,
            source_message_ids=batch.message_ids,
            source_observed_at=batch.observed_at,
            thread_id=batch.thread_id,
            model_name=self.extraction_model or getattr(self.llm, "model", getattr(self.llm, "name", "")),
            adjudication_model=self.reconciliation_model,
        )
        self._lat("reconcile", (time.perf_counter() - t0) * 1000)
        return plan

    def commit(self, batch: ProposalBatch, plan: Plan, now: Optional[datetime] = None) -> WriteReport:
        """Stage 4: guarded transactional mutation, one transaction per operation."""
        with self.user_lock(batch.user_id):
            return self._commit(batch, plan, now)

    def _commit(self, batch: ProposalBatch, plan: Plan, now: Optional[datetime]) -> WriteReport:
        report = WriteReport(rejected=list(plan.rejected), error=plan.error)
        t0 = time.perf_counter()
        for op in plan.ops:
            try:
                if op.op == OperationType.DELETE:
                    ok = self.repo.invalidate_memory(batch.user_id, op.target_id, op.expected_revision,  # type: ignore[arg-type]
                                                     batch.message_ids[-1], batch.observed_at, batch.thread_id)
                    if ok:
                        report.committed.append({"op": "INVALIDATE", "memory_id": op.target_id})
                    else:
                        report.rejected.append({"action": op.reason, "reason": "target_gone"})
                    continue
                rec = self.repo.commit_write(
                    batch.user_id, op.op, op.candidate,  # type: ignore[arg-type]
                    target_memory_id=op.target_id, expected_revision=op.expected_revision,
                    thread_id=batch.thread_id, now=now,
                )
                report.committed.append({"op": op.op.value, "memory_id": rec.memory_id, "revision": rec.revision})
            except WriteRejectedError as exc:
                report.rejected.append({"action": op.reason, "reason": exc.reason})
            except StaleRevisionError:
                report.rejected.append({"action": op.reason, "reason": "stale_revision"})
            except DuplicateKeyError:
                report.rejected.append({"action": op.reason, "reason": "slot_taken_concurrently"})
            except MemoryNotFoundError:
                report.rejected.append({"action": op.reason, "reason": "target_gone"})
        self._lat("commit", (time.perf_counter() - t0) * 1000)
        return report

    def process_messages(self, user_id: str, thread_id: str, message_ids: list[str],
                         now: Optional[datetime] = None) -> WriteReport:
        """Learn from ordinary conversation, within the limits the user has set."""
        t0 = time.perf_counter()
        prefs = load_preferences(self.repo, user_id)
        if prefs.learning == "explicit":
            return WriteReport(skipped_reason="learning_off")
        try:
            batch = self.propose(user_id, thread_id, message_ids, now=now)
        except LLMInvalidOutputError:
            return WriteReport(error="invalid_model_output")
        except LLMError:
            return WriteReport(error="provider_unavailable")
        if batch.skipped_reason:
            return WriteReport(skipped_reason=batch.skipped_reason,
                               error="source_unavailable" if batch.skipped_reason == "source_unavailable" else None)
        batch.all_records = self.repo.list_memories(user_id, include_expired=True, now=batch.now)
        current_by_id = {r.memory_id: r for r in batch.all_records}
        batch.alias_map = {
            alias: current_by_id[rec.memory_id]
            for alias, rec in batch.alias_map.items()
            if rec.memory_id in current_by_id
        }
        plan = self.plan(batch)
        if prefs.save_chats and any(str(r.get("reason", "")).startswith("privacy") for r in plan.rejected):
            for message_id in batch.message_ids:
                self.repo.unsave_message(user_id, message_id)
        if set(prefs.learn_kinds) != set(KINDS):
            allowed = [op for op in plan.ops if op.candidate is None or op.candidate.category in prefs.learn_kinds]
            plan.rejected += [{"action": op.reason, "reason": "kind_off"} for op in plan.ops if op not in allowed]
            plan.ops = allowed
        if prefs.learning == "ask":
            report = WriteReport(rejected=list(plan.rejected), error=plan.error, waiting=self.reviews.add(batch, plan.ops))
        else:
            with self.user_lock(user_id):
                report = self._commit(batch, plan, None)
        ms = (time.perf_counter() - t0) * 1000
        report.timings_ms["total"] = round(ms, 1)
        self._lat("write_pipeline_total", ms)
        return report

    def schedule_extraction(self, user_id: str, thread_id: str, message_id: str,
                            now: Optional[datetime] = None) -> Optional[WriteReport]:
        """Ordinary (non-explicit) extraction. Sync mode returns the report."""
        job_id = self.repo.enqueue_job(user_id, thread_id, message_id)
        if job_id is None:
            return None
        if self.extraction_mode != "background":
            return self._run_job(job_id, now=now)
        self._notify_worker()
        return None

    def _run_job(self, job_id: str, now: Optional[datetime] = None) -> Optional[WriteReport]:
        if not self.repo.set_job_status(job_id, "running", only_if=("pending",)):
            self.stats["jobs_cancelled"] += 1
            return None
        job = self.repo.get_job(job_id)
        assert job is not None
        with acting_for(job["user_id"]), self.llm.usage.capture() if self.llm is not None else nullcontext({}) as usage:
            report = self.process_messages(job["user_id"], job["thread_id"], [job["message_id"]], now=now)
        report.usage = usage
        status = "failed" if report.error else "done"
        updated = self.repo.set_job_status(job_id, status, error=report.error,
                                           only_if=("running",), result=report.as_dict())
        if not updated:
            self.stats["jobs_cancelled"] += 1
        elif report.error:
            self.stats["jobs_failed"] += 1
            log.warning("extraction job %s failed: %s", job_id, report.error)
        else:
            self.stats["jobs_done"] += 1
        return report

    def retry_failed_jobs(self, max_attempts: int = 3) -> int:
        """Re-queue failed jobs (provider outages) up to max_attempts. Deletions that
        happened meanwhile still win: the commit guard runs again on retry."""
        n = 0
        for job in self.repo.jobs_with_status("failed"):
            if job["attempts"] >= max_attempts or job["error"] == "source_unavailable":
                continue
            if not self.repo.set_job_status(job["job_id"], "pending", only_if=("failed",)):
                continue
            n += 1
            if self.extraction_mode == "background" and self._workers:
                self._notify_worker()
            else:
                self._run_job(job["job_id"])
        return n

    def _notify_worker(self) -> None:
        with self._work:
            self._work_ready = True
            self._work.notify_all()

    def _claim_job(self) -> Optional[tuple[str, str]]:
        """Take the next job of someone who has none running."""
        with self._claiming:
            job = self.repo.next_pending_job(self._busy_users)
            if job is not None:
                self._busy_users.add(job[1])
        return job

    def _release(self, user_id: str) -> None:
        with self._claiming:
            self._busy_users.discard(user_id)

    def _start_workers(self) -> None:
        for job in self.repo.jobs_with_status("failed"):
            if job["attempts"] < 3 and job["error"] != "source_unavailable":
                self.repo.set_job_status(job["job_id"], "pending", only_if=("failed",))
        for job in self.repo.jobs_with_status("running"):
            self.repo.set_job_status(job["job_id"], "pending", only_if=("running",))
        self._notify_worker()

        def loop() -> None:
            while not self._stop.is_set():
                with self._work:
                    self._work.wait_for(lambda: self._work_ready or self._stop.is_set())
                    if self._stop.is_set():
                        break
                    self._work_ready = False
                    self._working += 1
                try:
                    while not self._stop.is_set() and (job := self._claim_job()) is not None:
                        job_id, user_id = job
                        self._notify_worker()  # someone else may be waiting too
                        try:
                            self._run_job(job_id)
                        except Exception:
                            log.error("extraction job %s crashed", job_id)
                            if self.repo.set_job_status(job_id, "failed", error="crash",
                                                        only_if=("pending", "running")):
                                self.stats["jobs_failed"] += 1
                        finally:
                            self._release(user_id)
                except sqlite3.Error:
                    log.warning("extraction storage temporarily unavailable")
                    if not self._stop.wait(0.2):
                        self._notify_worker()
                finally:
                    with self._work:
                        self._working -= 1
                        self._work.notify_all()

        self._workers = [threading.Thread(target=loop, name=f"harmony-extractor-{n}", daemon=True) for n in range(1, WORKERS + 1)]
        for worker in self._workers:
            worker.start()

    def flush(self) -> None:
        """Wait for the background workers to drain pending work."""
        if self._workers:
            with self._work:
                self._work.wait_for(lambda: self._stop.is_set() or not (self._working or self._work_ready))

    def shutdown(self) -> None:
        self._stop.set()
        if self._workers:
            self._notify_worker()
        for worker in self._workers:
            worker.join()

    def delete_memories(self, user_id: str, memory_ids: list[str],
                        requested_at: Optional[datetime] = None, *, keep_chats: bool = False,
                        thread_id: Optional[str] = None, every_chat: bool = False) -> list[str]:
        with self.user_lock(user_id):
            self.verdicts.pop(user_id, None)
            return self.repo.forget_memories(user_id, memory_ids, requested_at or utcnow(), keep_chats,
                                             thread_id=thread_id, every_chat=every_chat)

    def delete_every_memory(self, user_id: str) -> int:
        """Forget all memories and all chat text, but keep tasks and settings."""
        with self.user_lock(user_id):
            self.reviews.clear(user_id)
            return len(self.delete_memories(user_id, [m.memory_id for m in self.repo.list_memories(user_id, include_expired=True)],
                                            every_chat=True))

    def forget_working_state(self, user_id: str) -> None:
        """Drop what is held in process memory about this user's memories."""
        self.reviews.clear(user_id)
        self.verdicts.pop(user_id, None)

    def delete_all(self, user_id: str, requested_at: Optional[datetime] = None) -> int:
        with self.user_lock(user_id):
            self.forget_working_state(user_id)
            return self.repo.forget_all(user_id, requested_at or utcnow())
