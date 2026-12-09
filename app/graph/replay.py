"""Replay recorded conversations through the real assistant graph.

User messages go through exactly the same graph as live chat (routing, forget
resolution, extraction, privacy, reconciliation, guarded commits). Recorded
assistant messages are appended verbatim instead of being generated, and serve
only as context: they can never establish user facts (grounding check).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, Optional

from app.graph.assistant import Assistant
from app.memory.contracts import RetrievalResult
from app.memory.ingestion import ConversationRecord, get_unprocessed_messages, mark_conversation_processed


def message_time(conv: ConversationRecord, idx: int) -> datetime:
    """Dataset messages carry no timestamps: assume one second per message."""
    return conv.started_at + timedelta(seconds=idx)


class GraphReplayEngine:
    """MemoryEngineProtocol adapter used by evaluation.harness.ReplayHarness."""

    def __init__(self, assistant: Assistant, stop: Callable[[], bool] | None = None) -> None:
        self.assistant = assistant
        self.engine = assistant.engine
        self.turn_results: list = []
        self.stop = stop or (lambda: False)

    def retrieve(self, user_id: str, query: str, k: int = 5, now: Optional[datetime] = None) -> list[RetrievalResult]:
        return self.engine.retrieve(user_id, query, k=k, now=now)

    def process_conversation(self, conv: ConversationRecord) -> None:
        repo = self.engine.repo
        self.engine.ensure_thread(conv.user_id, conv.conversation_id, now=conv.started_at)
        for m in get_unprocessed_messages(repo, conv):
            if self.stop():
                break
            ts = message_time(conv, m.message_index)
            if m.role == "user":
                res = self.assistant.run_turn(conv.user_id, conv.conversation_id, m.content,
                                              observed_at=ts, replay=True, message_id=m.source_message_id)
                self.turn_results.append((conv.conversation_id, m.message_index, res))
            else:
                self.engine.record_message(conv.user_id, conv.conversation_id, "assistant", m.content,
                                           observed_at=ts, message_id=m.source_message_id)
            if not self.stop():
                mark_conversation_processed(repo, conv, last_message_index=m.message_index)
        self.engine.flush()
