# Phase 1 Handoff — Persistent Storage & Evaluation Foundation

## 1. Implemented Components & File Locations
- **Shared Contracts:** `app/memory/contracts.py`
- **SQLite Repository:** `app/storage/sqlite_repo.py`
- **JSONL Ingestion & Checkpoints:** `app/memory/ingestion.py`
- **Evaluation Metrics:** `evaluation/metrics.py`
- **Chronological Replay Harness:** `evaluation/harness.py`
- **Synthetic Fixtures:** `evaluation/fixtures/synthetic_conversations.jsonl`, `evaluation/fixtures/expected_outcomes.json`
- **Infrastructure Tests:** `tests/test_storage_repo.py`, `tests/test_ingestion_and_eval.py`, `tests/test_smoke.py`

## 2. Database Schema & Repository Interfaces
`SQLiteMemoryRepository` (`app/storage/sqlite_repo.py`) uses `PRAGMA foreign_keys = ON` and `PRAGMA journal_mode = WAL`:
- **`memories`**: `memory_id` (PK), `user_id`, `canonical_key`, `value`, `category`, `sensitivity`, `source_conversation_id`, `source_message_id`, `created_at`, `updated_at`, `expires_at`, `embedding_json`, `revision`, `metadata_json`, with `UNIQUE(user_id, canonical_key)` and indexes on `(user_id)`, `(user_id, canonical_key)`, and `(expires_at)`.
- **`ingestion_checkpoints`**: `user_id`, `conversation_id`, `last_message_index`, `do_not_store`, `updated_at`, `PRIMARY KEY (user_id, conversation_id)`.
- **`tombstones`**: `tombstone_id` (PK), `user_id`, `key_hash` (SHA-256 of normalized `canonical_key`), `source_conversation_id`, `created_at`, `UNIQUE(user_id, key_hash)`.

Key repository methods: `create_memory`, `get_by_id`, `get_by_key`, `list_memories`, `get_revision`, `update_memory`, `delete_memory`, `delete_user_memories`, `purge_expired`, `execute_operation`, `get_checkpoint`, `upsert_checkpoint`, `add_tombstone`, `has_tombstone`.

## 3. Shared Data Contracts
Defined in `app/memory/contracts.py`:
- `OperationType`: `ADD`, `UPDATE`, `MERGE`, `DELETE`, `NO_OP`, `CLARIFY`
- `MemoryRecord`, `MemoryCandidate`, `MemoryOperation`, `RetrievalResult`, `OperationResult`

## 4. Guaranteed Invariants
- **Repository-enforced:** Strict `user_id` isolation on every read/write/delete; optimistic concurrency via monotonic `revision` (`StaleRevisionError` on mismatch); ACID transactions with rollback; unique `(user_id, canonical_key)` (`DuplicateKeyError`); idempotent checkpoints.
- **Future Intelligence/Policy Layers:** Semantic deduplication, conflict resolution, sensitive-information classification, natural-language deletion resolution, and relevance ranking.

## 5. Dataset Observations
- 30 conversations (`c01`–`c30`), 6 users (`u1`–`u6`), chronological `started_at` with timezones.
- Contains explicit/implicit memories, updates (`c19`, `c20`, `c23`, `c26`, `c27`, `c30`), deletions (`c25`, `c29`), session opt-out (`c16`), sensitive topics (`c08`, `c11`, `c12`, `c16`, `c28`), fiction (`c04`, `c24`), hyperbole (`c09`), adversarial prompt (`c17`), and shared-account turn (`c15`).

## 6. Evaluation Harness Usage
Implement `MemoryEngineProtocol` (`retrieve(user_id, query, k)` and `process_conversation(conversation)`), then run:
```python
from app.storage.sqlite_repo import SQLiteMemoryRepository
from evaluation.harness import ReplayHarness

repo = SQLiteMemoryRepository("data/eval.db")
harness = ReplayHarness(repo, engine)
report = harness.run(
    "evaluation/fixtures/synthetic_conversations.jsonl",
    expected_outcomes_path="evaluation/fixtures/expected_outcomes.json",
)
```

## 7. Actual Test Results
Executed `.\.venv\Scripts\python.exe -m pytest -v`: **10 passed in 2.23s** (`test_smoke.py`, `test_storage_repo.py`, `test_ingestion_and_eval.py`).

## 8. Known Limitations & Outstanding Decisions
- **Unresolved:** Legal vs. User policy on storing health/dietary constraints (`c08`) by default; shared-account speaker attribution (`c15`); ambiguity threshold for `"forget that"` clarification.
- **Not yet implemented:** Embeddings, LLM extraction, semantic reconciliation, LangGraph routing, REST endpoints, Streamlit UI.

## 9. Recommended Integration Points for Next Agent
1. Implement `app/llm/` (configurable provider) and `app/memory/` (embedding + semantic retrieval + extraction/reconciliation) targeting `MemoryOperation` and `SQLiteMemoryRepository.execute_operation`.
2. Wire `app/graph/` (LangGraph `StateGraph`) using `SQLiteMemoryRepository` checkpoints/tombstones.
3. Connect `MemoryEngineProtocol` to `ReplayHarness` to benchmark against `conversations.jsonl` and `evaluation/fixtures/`.
