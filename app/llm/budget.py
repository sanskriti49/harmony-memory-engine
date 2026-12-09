"""Per-run admission control with exact per-reservation cost and token accounting."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from threading import Lock
from typing import Literal

from app.llm.base import LLMUnavailableError

ReservationState = Literal["reserved", "settled", "failed", "unknown_usage"]


@dataclass(frozen=True)
class BudgetReservation:
    """Unique token/cost reservation handle returned by RequestBudget.reserve."""

    reservation_id: str
    estimated_input_tokens: int
    reserved_output_tokens: int
    model: str = ""
    input_rate_per_1m: float = 0.0
    output_rate_per_1m: float = 0.0

    def __getitem__(self, idx: int) -> int:
        if idx == 0:
            return self.estimated_input_tokens
        if idx == 1:
            return self.reserved_output_tokens
        raise IndexError(idx)

    def __len__(self) -> int:
        return 2


@dataclass
class ReservationEntry:
    """Exact lifecycle record for one reserved inference attempt."""

    reservation_id: str
    model: str
    input_rate_per_1m: float
    output_rate_per_1m: float
    estimated_input_tokens: int
    reserved_output_tokens: int
    reserved_cost_usd: float
    state: ReservationState = "reserved"
    error_code: str = ""
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    thinking_tokens: int = 0
    settled_cost_usd: float = 0.0


@dataclass
class RequestBudget:
    max_requests: int
    max_input_tokens: int
    max_output_tokens: int
    min_interval_s: float = 0.0
    max_cost_usd: float | None = None
    input_rate_per_1m: float = 0.0
    output_rate_per_1m: float = 0.0
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    actual_thinking_tokens: int = 0
    reserved_input_tokens: int = 0
    reserved_output_tokens: int = 0
    committed_cost_usd: float = 0.0
    reserved_cost_usd: float = 0.0
    confirmed_billing_usd: float | None = None
    settled_calls: int = 0
    unsettled_calls: int = 0
    unknown_usage_calls: int = 0
    failed_calls: int = 0
    stop_reason: str | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)
    _last_request_at: float = field(default=0.0, repr=False)
    _start_times: list[float] = field(default_factory=list, repr=False)
    _reservations: dict[str, ReservationEntry] = field(default_factory=dict, repr=False)

    def set_active_pricing(self, in_rate_per_1m: float, out_rate_per_1m: float) -> None:
        with self._lock:
            self.input_rate_per_1m = in_rate_per_1m
            self.output_rate_per_1m = out_rate_per_1m

    def clear_candidate_stop(self) -> bool:
        """Clear non-budget provider errors when moving between distinct candidates."""
        hard = {
            "request_budget",
            "input_token_budget",
            "output_token_budget",
            "cost_budget",
            "reported_usage_exceeded_budget",
            "reported_cost_exceeded_budget",
        }
        with self._lock:
            if self.stop_reason in hard:
                return False
            self.stop_reason = None
            return True

    def reserve(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        response_schema: dict | None = None,
        *,
        model: str = "",
        input_rate_per_1m: float | None = None,
        output_rate_per_1m: float | None = None,
    ) -> BudgetReservation:
        # UTF-8 bytes plus framing are a conservative text-token estimate.
        estimated = 32 + sum(16 + len(m["content"].encode("utf-8")) for m in messages)
        if response_schema is not None:
            estimated += len(json.dumps(response_schema, ensure_ascii=False).encode("utf-8"))
        with self._lock:
            r_in = self.input_rate_per_1m if input_rate_per_1m is None else input_rate_per_1m
            r_out = self.output_rate_per_1m if output_rate_per_1m is None else output_rate_per_1m
            est_cost = estimated * r_in / 1_000_000.0 + max_tokens * r_out / 1_000_000.0
            if not self.stop_reason:
                if self.attempts >= self.max_requests:
                    self.stop_reason = "request_budget"
                elif self.input_tokens + estimated > self.max_input_tokens:
                    self.stop_reason = "input_token_budget"
                elif self.output_tokens + max_tokens > self.max_output_tokens:
                    self.stop_reason = "output_token_budget"
                elif (
                    self.max_cost_usd is not None
                    and self.committed_cost_usd + self.reserved_cost_usd + est_cost > self.max_cost_usd + 1e-9
                ):
                    self.stop_reason = "cost_budget"
            if self.stop_reason:
                raise LLMUnavailableError(self.stop_reason)
            if self.min_interval_s > 0:
                while True:
                    wait = self.min_interval_s - (time.monotonic() - self._last_request_at)
                    if wait <= 0:
                        break
                    # Add tiny timer-tick slack on OSes (e.g. Windows 15.6ms timer) so observed_min_gap_s >= min_interval_s.
                    time.sleep(wait + 0.005)
            self._last_request_at = time.monotonic()
            self._start_times.append(self._last_request_at)
            rid = f"res_{self.attempts + 1:04d}_{uuid.uuid4().hex[:8]}"
            entry = ReservationEntry(
                reservation_id=rid,
                model=model,
                input_rate_per_1m=r_in,
                output_rate_per_1m=r_out,
                estimated_input_tokens=estimated,
                reserved_output_tokens=max_tokens,
                reserved_cost_usd=est_cost,
            )
            self._reservations[rid] = entry
            self.attempts += 1
            self.input_tokens += estimated
            self.output_tokens += max_tokens
            self.reserved_input_tokens += estimated
            self.reserved_output_tokens += max_tokens
            self.reserved_cost_usd += est_cost
            self.unsettled_calls += 1
        return BudgetReservation(
            reservation_id=rid,
            estimated_input_tokens=estimated,
            reserved_output_tokens=max_tokens,
            model=model,
            input_rate_per_1m=r_in,
            output_rate_per_1m=r_out,
        )

    def _lookup_entry(self, reservation: BudgetReservation) -> ReservationEntry:
        rid = getattr(reservation, "reservation_id", None)
        if not rid or rid not in self._reservations:
            raise ValueError(f"Unknown reservation handle: {reservation!r}")
        return self._reservations[rid]

    def settle(
        self,
        reservation: BudgetReservation,
        prompt: int,
        completion: int,
        *,
        thinking_tokens: int = 0,
    ) -> None:
        with self._lock:
            entry = self._lookup_entry(reservation)
            if entry.state != "reserved":
                raise ValueError(f"Reservation {entry.reservation_id} already finalized with state={entry.state}")
            est_in = entry.estimated_input_tokens
            est_out = entry.reserved_output_tokens
            settled_cost = (
                prompt * entry.input_rate_per_1m / 1_000_000.0
                + completion * entry.output_rate_per_1m / 1_000_000.0
            )
            self.input_tokens += prompt - est_in
            self.output_tokens += completion - est_out
            self.actual_input_tokens += prompt
            self.actual_output_tokens += completion
            self.actual_thinking_tokens += max(0, thinking_tokens)
            self.reserved_input_tokens = max(0, self.reserved_input_tokens - est_in)
            self.reserved_output_tokens = max(0, self.reserved_output_tokens - est_out)
            self.reserved_cost_usd = max(0.0, self.reserved_cost_usd - entry.reserved_cost_usd)
            self.committed_cost_usd += settled_cost
            entry.state = "settled"
            entry.actual_input_tokens = prompt
            entry.actual_output_tokens = completion
            entry.thinking_tokens = max(0, thinking_tokens)
            entry.settled_cost_usd = settled_cost
            entry.reserved_cost_usd = 0.0
            self.settled_calls += 1
            self.unsettled_calls = max(0, self.unsettled_calls - 1)
            if self.input_tokens > self.max_input_tokens or self.output_tokens > self.max_output_tokens:
                self.stop_reason = self.stop_reason or "reported_usage_exceeded_budget"
            elif (
                self.max_cost_usd is not None
                and self.committed_cost_usd + self.reserved_cost_usd > self.max_cost_usd + 1e-9
            ):
                self.stop_reason = self.stop_reason or "reported_cost_exceeded_budget"

    def mark_unknown_usage(self, reservation: BudgetReservation | None = None) -> None:
        with self._lock:
            self.unknown_usage_calls += 1
            if reservation is not None:
                entry = self._lookup_entry(reservation)
                if entry.state == "reserved":
                    entry.state = "unknown_usage"

    def mark_failed(self, reservation: BudgetReservation, error_code: str = "") -> None:
        """Record a failed/timed-out request while preserving conservative exposure."""
        with self._lock:
            entry = self._lookup_entry(reservation)
            if entry.state == "reserved":
                entry.state = "failed"
                entry.error_code = error_code
                self.failed_calls += 1

    def stop(self, reason: str) -> None:
        with self._lock:
            self.stop_reason = self.stop_reason or reason

    def snapshot(self) -> dict:
        with self._lock:
            gaps = [round(b - a, 3) for a, b in zip(self._start_times, self._start_times[1:])]
            return {
                "max_requests": self.max_requests,
                "max_input_tokens": self.max_input_tokens,
                "max_output_tokens": self.max_output_tokens,
                "max_cost_usd": self.max_cost_usd,
                "min_interval_s": self.min_interval_s,
                "observed_min_gap_s": min(gaps) if gaps else None,
                "attempts": self.attempts,
                "accounted_input_tokens": self.input_tokens,
                "accounted_output_tokens": self.output_tokens,
                "actual_input_tokens": self.actual_input_tokens,
                "actual_output_tokens": self.actual_output_tokens,
                "actual_thinking_tokens": self.actual_thinking_tokens,
                "reserved_input_tokens": self.reserved_input_tokens,
                "reserved_output_tokens": self.reserved_output_tokens,
                "settled_calls": self.settled_calls,
                "unsettled_calls": self.unsettled_calls,
                "unknown_usage_calls": self.unknown_usage_calls,
                "failed_calls": self.failed_calls,
                "committed_cost_usd": round(self.committed_cost_usd, 6),
                "settled_list_price_cost_usd": round(self.committed_cost_usd, 6),
                "reserved_cost_usd": round(self.reserved_cost_usd, 6),
                "unsettled_cost_exposure_usd": round(self.reserved_cost_usd, 6),
                "accounted_cost_usd": round(self.committed_cost_usd + self.reserved_cost_usd, 6),
                "total_accounted_exposure_usd": round(self.committed_cost_usd + self.reserved_cost_usd, 6),
                "actual_cost_usd": round(self.committed_cost_usd, 6),
                "confirmed_billing_usd": self.confirmed_billing_usd,
                "stop_reason": self.stop_reason,
                "reservations": [
                    {
                        "reservation_id": e.reservation_id,
                        "model": e.model,
                        "input_rate_per_1m": e.input_rate_per_1m,
                        "output_rate_per_1m": e.output_rate_per_1m,
                        "estimated_input_tokens": e.estimated_input_tokens,
                        "reserved_output_tokens": e.reserved_output_tokens,
                        "state": e.state,
                        "error_code": e.error_code,
                        "actual_input_tokens": e.actual_input_tokens,
                        "actual_output_tokens": e.actual_output_tokens,
                        "thinking_tokens": e.thinking_tokens,
                        "settled_cost_usd": round(e.settled_cost_usd, 6),
                        "unsettled_cost_usd": round(e.reserved_cost_usd, 6),
                    }
                    for e in self._reservations.values()
                ],
            }
