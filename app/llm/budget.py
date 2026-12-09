"""Per-run admission control for every HTTP attempt, including retries."""

import json
import time
from dataclasses import dataclass, field
from threading import Lock

from app.llm.base import LLMUnavailableError


@dataclass
class RequestBudget:
    max_requests: int
    max_input_tokens: int
    max_output_tokens: int
    min_interval_s: float = 0.0
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    reserved_input_tokens: int = 0
    reserved_output_tokens: int = 0
    settled_calls: int = 0
    unsettled_calls: int = 0
    unknown_usage_calls: int = 0
    stop_reason: str | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)
    _last_request_at: float = field(default=0.0, repr=False)

    def reserve(self, messages: list[dict[str, str]], max_tokens: int,
                response_schema: dict | None = None) -> tuple[int, int]:
        # UTF-8 bytes plus framing are a conservative text-token estimate.
        estimated = 32 + sum(16 + len(m["content"].encode("utf-8")) for m in messages)
        if response_schema is not None:
            estimated += len(json.dumps(response_schema, ensure_ascii=False).encode("utf-8"))
        with self._lock:
            if not self.stop_reason:
                if self.attempts >= self.max_requests:
                    self.stop_reason = "request_budget"
                elif self.input_tokens + estimated > self.max_input_tokens:
                    self.stop_reason = "input_token_budget"
                elif self.output_tokens + max_tokens > self.max_output_tokens:
                    self.stop_reason = "output_token_budget"
            if self.stop_reason:
                raise LLMUnavailableError(self.stop_reason)
            wait = self.min_interval_s - (time.monotonic() - self._last_request_at)
            if wait > 0:
                time.sleep(wait)
            self._last_request_at = time.monotonic()
            self.attempts += 1
            self.input_tokens += estimated
            self.output_tokens += max_tokens
            self.reserved_input_tokens += estimated
            self.reserved_output_tokens += max_tokens
            self.unsettled_calls += 1
        return estimated, max_tokens

    def settle(self, reservation: tuple[int, int], prompt: int, completion: int) -> None:
        with self._lock:
            self.input_tokens += prompt - reservation[0]
            self.output_tokens += completion - reservation[1]
            self.actual_input_tokens += prompt
            self.actual_output_tokens += completion
            self.reserved_input_tokens = max(0, self.reserved_input_tokens - reservation[0])
            self.reserved_output_tokens = max(0, self.reserved_output_tokens - reservation[1])
            self.settled_calls += 1
            self.unsettled_calls = max(0, self.unsettled_calls - 1)
            if self.input_tokens > self.max_input_tokens or self.output_tokens > self.max_output_tokens:
                self.stop_reason = "reported_usage_exceeded_budget"

    def mark_unknown_usage(self) -> None:
        with self._lock:
            self.unknown_usage_calls += 1

    def stop(self, reason: str) -> None:
        with self._lock:
            self.stop_reason = self.stop_reason or reason

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "max_requests": self.max_requests, "max_input_tokens": self.max_input_tokens,
                "max_output_tokens": self.max_output_tokens, "attempts": self.attempts,
                "accounted_input_tokens": self.input_tokens, "accounted_output_tokens": self.output_tokens,
                "actual_input_tokens": self.actual_input_tokens,
                "actual_output_tokens": self.actual_output_tokens,
                "reserved_input_tokens": self.reserved_input_tokens,
                "reserved_output_tokens": self.reserved_output_tokens,
                "settled_calls": self.settled_calls,
                "unsettled_calls": self.unsettled_calls,
                "unknown_usage_calls": self.unknown_usage_calls,
                "stop_reason": self.stop_reason,
            }
