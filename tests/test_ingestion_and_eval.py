from pathlib import Path

from app.memory.contracts import RetrievalResult
from app.memory.ingestion import (
    ConversationRecord,
    get_unprocessed_messages,
    mark_conversation_processed,
    parse_conversations_jsonl,
)
from app.storage.sqlite_repo import SQLiteMemoryRepository
from evaluation.harness import ReplayHarness


class _NoOpEngine:
    """Minimal test double for verifying ReplayHarness wiring."""

    def __init__(self, repo: SQLiteMemoryRepository) -> None:
        self.repo = repo

    def retrieve(self, user_id: str, query: str, k: int = 5, now=None) -> list[RetrievalResult]:
        return [RetrievalResult(memory=m, score=1.0) for m in self.repo.list_memories(user_id)[:k]]

    def process_conversation(self, conversation: ConversationRecord) -> None:
        mark_conversation_processed(self.repo, conversation)


def test_chronological_parsing_and_malformed_handling(tmp_path: Path) -> None:
    jsonl = tmp_path / "sample.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                '{"conversation_id": "c2", "user_id": "u1", "started_at": "2026-10-05T10:00:00+00:00", "messages": [{"role": "user", "content": "second"}]}',
                "{bad json line",
                '{"conversation_id": "c1", "user_id": "u1", "started_at": "2026-10-01T10:00:00+00:00", "messages": [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}]}',
            ]
        ),
        encoding="utf-8",
    )

    parsed = parse_conversations_jsonl(jsonl)
    assert len(parsed.errors) == 1
    assert parsed.errors[0].line_number == 2
    assert [c.conversation_id for c in parsed.conversations] == ["c1", "c2"]
    assert parsed.conversations[0].messages[0].is_user_authored is True
    assert parsed.conversations[0].messages[1].is_user_authored is False
    assert parsed.conversations[0].messages[0].source_message_id == "c1:m0"


def test_idempotent_checkpoint_replay(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    parsed = parse_conversations_jsonl("evaluation/fixtures/synthetic_conversations.jsonl")
    conv = parsed.conversations[0]

    assert len(get_unprocessed_messages(repo, conv)) == len(conv.messages)
    mark_conversation_processed(repo, conv)
    assert get_unprocessed_messages(repo, conv) == []


def test_replay_harness_runs_chronologically(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "eval.db")
    harness = ReplayHarness(repo, _NoOpEngine(repo))
    report = harness.run("evaluation/fixtures/synthetic_conversations.jsonl")

    assert report.total_conversations == 5
    assert report.parse_errors == 0
    assert [s.conversation_id for s in report.steps] == [
        "syn_01",
        "syn_02",
        "syn_03",
        "syn_04",
        "syn_05",
    ]
