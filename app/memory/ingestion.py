"""Reusable JSONL conversation parser and incremental replay utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from app.storage.sqlite_repo import SQLiteMemoryRepository


class ConversationMessage(BaseModel):
    """Single message within a conversation."""

    role: Literal["user", "assistant"]
    content: str
    message_index: int = Field(ge=0)
    source_message_id: str

    @property
    def is_user_authored(self) -> bool:
        return self.role == "user"


class ConversationRecord(BaseModel):
    """Validated conversation record from JSONL."""

    conversation_id: str
    user_id: str
    started_at: datetime
    messages: list[ConversationMessage]


@dataclass
class ParseErrorRecord:
    """Explicit record of a malformed JSONL line."""

    line_number: int
    raw_line: str
    error: str


@dataclass
class ParsedDataset:
    """Result of parsing a JSONL conversation file."""

    conversations: list[ConversationRecord]
    errors: list[ParseErrorRecord]


def parse_conversations_jsonl(
    path: str | Path,
    *,
    strict: bool = False,
) -> ParsedDataset:
    """Parse a JSONL file into chronologically ordered ConversationRecords.

    Preserves conversation boundaries, user/conversation IDs, and stable
    source_message_id values (`{conversation_id}:m{index}`).
    """
    file_path = Path(path)
    conversations: list[tuple[datetime, int, ConversationRecord]] = []
    errors: list[ParseErrorRecord] = []

    with file_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                if not isinstance(payload, dict):
                    raise ValueError("JSONL line must be a JSON object.")
                raw_msgs = payload.get("messages")
                if not isinstance(raw_msgs, list):
                    raise ValueError("'messages' must be a list.")

                conv_id = str(payload["conversation_id"])
                msgs: list[ConversationMessage] = []
                for idx, m in enumerate(raw_msgs):
                    if not isinstance(m, dict):
                        raise ValueError(f"Message at index {idx} must be an object.")
                    msgs.append(
                        ConversationMessage(
                            role=m["role"],
                            content=m["content"],
                            message_index=idx,
                            source_message_id=f"{conv_id}:m{idx}",
                        )
                    )

                record = ConversationRecord(
                    conversation_id=conv_id,
                    user_id=str(payload["user_id"]),
                    started_at=datetime.fromisoformat(str(payload["started_at"])),
                    messages=msgs,
                )
                conversations.append((record.started_at, line_num, record))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, ValidationError) as exc:
                if strict:
                    raise ValueError(f"Line {line_num}: {exc}") from exc
                errors.append(
                    ParseErrorRecord(line_number=line_num, raw_line=stripped, error=str(exc))
                )

    conversations.sort(key=lambda item: (item[0], item[1]))
    return ParsedDataset(
        conversations=[item[2] for item in conversations],
        errors=errors,
    )


def get_unprocessed_messages(
    repo: SQLiteMemoryRepository,
    conversation: ConversationRecord,
) -> list[ConversationMessage]:
    """Return only messages not yet processed according to the repository checkpoint.

    `do_not_store` does NOT short-circuit here: a do-not-store conversation must
    still have its forget/delete requests processed. Write suppression is
    enforced at commit time by the repository's write guard instead.
    """
    checkpoint = repo.get_checkpoint(conversation.user_id, conversation.conversation_id)
    if checkpoint is None:
        return list(conversation.messages)
    last_idx = checkpoint["last_message_index"]
    return [m for m in conversation.messages if m.message_index > last_idx]


def mark_conversation_processed(
    repo: SQLiteMemoryRepository,
    conversation: ConversationRecord,
    *,
    last_message_index: Optional[int] = None,
    do_not_store: bool = False,
) -> None:
    """Update the idempotency checkpoint for a conversation."""
    if last_message_index is None:
        last_message_index = (
            conversation.messages[-1].message_index if conversation.messages else -1
        )
    repo.upsert_checkpoint(
        user_id=conversation.user_id,
        conversation_id=conversation.conversation_id,
        last_message_index=last_message_index,
        do_not_store=do_not_store,
    )
