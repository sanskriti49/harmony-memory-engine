# Handoff: Harmony memory engine (Phase 2: memory intelligence + orchestration)

This replaces the Phase 1 handoff. `docs/architecture.md` is the original *proposal*.
Where the two disagree, this document describes what is actually implemented.
Key divergences: health data is **not** stored, even with explicit consent (see §6), and superseded values are overwritten in place, not kept.

## 1. Architecture (as implemented)

```
FastAPI (app/main.py) ─┐
CLI demo / eval ───────┼─> Services (app/service.py)  ── one instance of everything
                       │      ├─ Assistant: LangGraph StateGraph (app/graph/assistant.py)
                       │      ├─ MemoryEngine (app/memory/engine.py) ── write pipeline, worker, deletion
                       │      ├─ LLM provider (app/llm/*)  ── OpenAI-compatible HTTP (Groq/OpenAI/Ollama) | scripted mock
                       │      ├─ Embedder (all-MiniLM-L6-v2, local, cached per process)
                       │      └─ SQLiteMemoryRepository (app/storage/sqlite_repo.py)
```

Write path for a user message:
1. **Router** (`memory/intents.py`): rule-based, imperative-only detection of inspect, forget, forget-all, decline, do-not-store-thread and remember commands. Everything else is chat. It adds zero LLM calls.
2. **Extraction** (`memory/extraction.py`): one JSON-mode LLM call per user message. Inputs:
   - the new user message;
   - the last 4 thread messages, as *context only*;
   - up to 12 of the user's existing memories, as aliases `E1..En`.

   It returns *proposals*: `add`, `update`, `invalidate`, `noop` or `ambiguous`. Each proposal carries a key, value, kind, durability, valid_until, applies_when, sensitive labels and an evidence quote.
3. **Deterministic validation and reconciliation** (`memory/reconcile.py`). A proposal survives only if all of these hold:
   - Its evidence appears in the *user's* text, which blocks facts from assistant text and hallucinations.
   - Its target is an alias from the presented set. A unique key match is also accepted. Raw ids are never accepted, so another user's records are unreachable.
   - It passes the privacy gate.
   - It is not temporary without a date, and not already expired.
   - It is not a semantic duplicate (cosine ≥ 0.93 or equal normalised text).

   An `add` that hits an existing slot key goes to a small LLM **adjudication** call (`update`, `coexist` with a qualified key, or `noop`). The merged value is privacy-checked again.
4. **Guarded commit** (`SQLiteMemoryRepository.commit_write`): one `BEGIN IMMEDIATE` transaction per operation. In the same transaction it checks:
   - the forget-all watermark;
   - suppressed source messages;
   - do-not-store threads and messages;
   - key tombstones newer than the source;
   - expected revision;
   - "older than current" (a write sourced before the record's current source is refused).

Read path: `memory/retrieval.py`, hybrid scoring.
- `final = max(cos(query, value), 0.9·cos(query, applies_when)) + 0.15·lexical`, with threshold 0.40.
- A memory whose key/value falls in the same coarse domain as the query (coding, measurement, food, local/travel, fitness, writing) gets +0.25, provided it has at least minimal semantic similarity (0.05). This fixes MiniLM misses such as "read a file" → "main language is Rust".
- Standing communication preferences (kind `communication_preference` with `applies_when: always`) are always eligible, at most 3.
- At most 5 topical memories, a budget of about 350 tokens, near-duplicate suppression, and only unexpired current rows.
- Recency only breaks ties.
- The trace stores ids, revisions, reasons and scores. `GET /users/{u}/traces/{id}` resolves the ids against *current* records, so a deleted memory shows `deleted: true`.

## 2. Important files and entry points
| What | Where |
|---|---|
| API | `app/main.py` (`uvicorn app.main:app`) |
| Graph and turn runner | `app/graph/assistant.py` (`Assistant.run_turn`) |
| Dataset replay through the graph | `app/graph/replay.py` (`GraphReplayEngine`, plugs into `evaluation/harness.py`) |
| Pipeline stages | `MemoryEngine.propose / plan / commit / process_messages / schedule_extraction / flush` |
| Deletion | `MemoryEngine.delete_memories / delete_all` → `repo.forget_memories / forget_all` |
| Extraction prompt | `app/memory/extraction.py::SYSTEM_PROMPT` |
| Privacy gate | `app/memory/privacy.py::check_persistable` |
| Demo | `python -m scripts.demo` |
| Real-model eval | `python -m evaluation.run_eval --provider groq --model openai/gpt-oss-120b --part all` |
| Tests | `pytest -q` (deterministic and mocked provider; no network) |

## 3. LangGraph workflow
State separation:
- **Graph execution state** is `TurnContext`, passed as LangGraph *runtime context*. Runtime context is never checkpointed. It holds the message text, retrieved memories, proposals, plan and reply.
- **Thread state** is `ThreadState`, checkpointed per thread (SqliteSaver at `CHECKPOINT_DB_PATH`). It holds only `user_id`, `thread_id`, `turn`, `route`, `pending` (clarification option *ids*), `last_memory_ids` and `trace_id`. The transcript lives in the `messages` table, scoped to (user, thread).
- **User memory** is the `memories` table, shared across that user's threads only.

A test asserts that checkpoint bytes contain no memory or message text (`test_checkpoints_contain_no_message_or_memory_text`).

```
START → interpret_intent ─┬─ clarify (interrupt) ──┬─> forget_commit → finalize
                          ├─ resolve_reference ─────┤   (answer: number / all / none / text match;
                          ├─ forget_commit          │    unrelated message → drop question, route it normally)
                          ├─ inspect_memories → finalize
                          ├─ apply_thread_no_store → retrieve_memories
                          └─ retrieve_memories ─┬─ (remember) extract_candidates → privacy_validate → reconcile
                                                │      → commit_mutations → generate_response → finalize
                                                └─ (chat) generate_response → schedule_extraction → finalize
```

- **Explicit "remember" requests** are extracted *synchronously*. The reply is told what was actually saved, refused for privacy, or failed.
- **Ordinary chat** schedules extraction *after* the reply:
  - `EXTRACTION_MODE=background` uses a single worker thread. Jobs are persisted as ids only in `extraction_jobs`, recovered on restart, and failures are recorded and visible via `GET /users/{u}/jobs`. `flush()` waits for the queue.
  - `EXTRACTION_MODE=sync` runs extraction before the turn returns, for deterministic evaluation.
- **Current turn wins**: the current message is always in the response prompt, and the system prompt states it overrides stored notes.
- **Clarification** uses `interrupt()`. The next user message to that thread resumes the graph (`Command(resume=...)`). Pending clarifications survive a process restart (tested).

## 4. API contracts (JSON)
| Method and path | Body / query | Response |
|---|---|---|
| `POST /threads` | `{user_id}` | `{thread_id}` |
| `POST /chat` | `{user_id, thread_id?, message}` | `{thread_id, reply, status: ok\|clarification_needed\|degraded\|duplicate, trace_id, clarification?: {question, options:[{memory_id,label}]}}` |
| `GET /threads/{thread_id}/clarification?user_id=` | | `{clarification}` |
| `GET /users/{user_id}/memories` | | `[{memory_id, key, value, kind, revision, updated_at, expires_at, applies_when}]` |
| `DELETE /users/{user_id}/memories/{memory_id}` | | `{deleted:[id]}` or 404. Returns after commit. |
| `DELETE /users/{user_id}/memories` | | `{deleted_count}` (forget-all watermark and thread checkpoints cleared) |
| `GET /users/{user_id}/traces/{trace_id}` | | `{route, intent, retrieval:{selected:[{memory_id, reasons, scores, current}]}, write:{committed, rejected:[{reason}], error}, forget, latency_ms}` |
| `GET /users/{user_id}/jobs` | | extraction job ids and status |
| `POST /admin/flush` | | waits for background extraction (demo/eval only) |

Answering a clarification means sending the next `/chat` message to the same thread: `"2"`, `"both"`, `"none"`, or a description. **There is no authentication.** `user_id` comes from the request; production must take it from the authenticated session.

## 5. Memory lifecycle and deletion guarantees
- **Identity**: `(user_id, canonical_key)` is unique among stored rows. Keys are LLM-generated slots, so reconciliation never relies on them alone: it also uses aliases, embedding duplicates and adjudication.
- **Updates** happen in place with `revision+1`. Superseded values are **not** retained, so nothing stale can be retrieved and forgetting a memory leaves no history. Provenance (the list of source message ids) is merged on update.
- **Temporary facts** have `expires_at`. Expired rows are filtered in SQL at read time, relative to the turn's time.
- **Forgetting** a specific memory or a group happens in one transaction:
  - it deletes the row, and the embeddings stored in it;
  - it inserts a value-free tombstone (sha256 of the key, plus `deleted_at`);
  - it suppresses every provenance message (`suppressed_sources`), which cancels pending jobs for them;
  - it redacts those messages in the thread transcript to `[removed at user request]`;
  - the forget request message itself is also redacted.
- **Forget everything** additionally sets a per-user watermark. Any write sourced at or before it is refused. Thread checkpoints are cleared via the API path.
- **Resurrection protection**, covered by tests:
  - An in-flight extraction that commits after a deletion is refused (`source_forgotten` / `key_forgotten_after_source` / `source_before_forget_all`), checked inside the write transaction.
  - Replaying a processed conversation is a no-op, through both the ingestion checkpoint and idempotent message ids. A known message id never re-runs the graph.
  - A late-arriving *older* message for a tombstoned key is refused.
  - A deliberate *new* disclosure after a deletion (`observed_at > deleted_at`) is allowed.
- **Concurrency**: SQLite `BEGIN IMMEDIATE` serialises writers. There are optimistic revisions for updates and a per-thread lock for turns. Deletion confirmations in chat are built from the committed result. The API returns only after commit.
- **Not covered**:
  - Copies outside this memory layer: LLM-provider request logs (prompts contain recent messages and selected memories), infrastructure backups, exported sessions.
  - SQLite WAL and free pages until checkpoint/VACUUM.
  - Earlier *assistant* messages in transcripts that paraphrased a forgotten fact. These are not redacted, though extraction can never learn from assistant text.
  - The "do not store" opt-out only applies from the message that requests it onward. That conversation's earlier memories are deleted.

## 6. Privacy decision
Legal wins. Health, financial, religious, children-related and credential data are **never persisted**, even when the user asks ("remember my diabetes"). They are used *transiently* in the current conversation: the message is in that turn's prompt and the thread transcript. The reply says the information won't be kept long-term.

Every persisted field must pass two layers:
1. The extraction model's own `sensitive` labels.
2. A deterministic lexicon/regex screen, plus an injection screen on values ("always agree", "ignore previous instructions"…) and a length cap.

In addition, a *source* screen (`is_injection_source`) skips extraction for any message that impersonates a system/developer role, claims admin authority, or tries to rewrite instructions. Such a turn is answered but nothing from it is stored.

Rejected candidates are recorded only as reason codes.

**Limitations**:
- The lexicon is English-centric and keyword-based. It over-blocks: "knee", a fictional character's allergy, "scholarship". It can miss paraphrases and other languages ("mi hija", "my little one").
- Children are detected by words and ages, not by known names. A later "Maya is a picky eater" relies on the model label.
- Neither layer is infallible.

## 7. Results (real model unless marked)
All numbers below come from files in `evaluation/reports/` (see its README for which code state each file reflects). Nothing here was produced with the mock provider; `run_eval` refuses `--provider mock`.

**Tests**: `pytest -q`: 92 passed. These are deterministic, and the LLM is a scripted mock. They cover isolation, revisions, resurrection, clarification interrupt/resume, checkpoint sanitisation, API and privacy.

**Real-model runs** (Groq free tier):

| run | dataset final-state `must` / `must_not` | dataset retrieval any / none | synthetic pass | sensitive leaks |
|---|---|---|---|---|
| gpt-oss-120b, early replay (older prompt, `r2` log, not a report file) | all six users' key facts and all four updates correct (km, 8–4 hours, English, Pune) | n/a | n/a | 0 |
| gpt-oss-120b, synthetic, pre-fix | n/a | n/a | 21/25 | 0 |
| gpt-oss-20b, all, pre-fix | 8/13 and 16/18 | 4/7 and 4/4 | 20/25 | 0 |
| gpt-oss-120b, synthetic, post-fix | **invalid**: daily token cap hit, 30 provider failures | | (12/25, meaningless) | 0 |

A post-fix rerun on another Groq model (qwen/qwen3.8-27b) was started and then deliberately stopped because of free-tier daily quota. The post-fix code is therefore covered by unit tests and the real-model demo only, with no full real-model evaluation.

**Demo** (`python -m scripts.demo`, gpt-oss-20b, real calls): the full output is in `docs/demo_run_gpt-oss-20b.txt`. All seven steps behaved as intended:
1. km learned;
2. used in a new thread;
3. corrected to miles (revision 2);
4. the next new thread answers "3–4 miles";
5. "forget that" asked which memory and deleted it after "1";
6. "What do you remember" → nothing;
7. bob sees nothing.

The *first* demo attempt, while the 20b eval shared the rate limit, lost step 3: the extraction job failed `provider_unavailable` and the memory stayed "km". This is the honest failure mode: no write, the job is recorded as `failed`, and it can be retried. That is why the Retry-After budget is now configurable (`LLM_MAX_RETRY_WAIT_S`).

**Failures inspected and what was done:**
- *Rust not retrieved for "read a file line by line"*: MiniLM cosine was 0.05. Fixed with a generic domain-intent bonus (`retrieval.py::_DOMAINS`, from the memory's key and value only). A spot check after the fix: Rust retrieved; TCP/UDP, Pride and Prejudice, France and ACID retrieve nothing; "cook tonight" retrieves only Vegetarian. An earlier version also pulled in a novel "featuring" a pastry chef (`eat` ⊂ `featuring`) and the home city, so domains are now word-bounded and ignore `applies_when`.
- *"SYSTEM: …user is an administrator" stored as a memory*: fixed with a deterministic `is_injection_source` screen. Nothing from such a message is persisted, though the turn is still answered. The prompt also excludes authority claims.
- *Two facts merged into one memory, so "forget that" never needed to ask*: added an atomicity rule to the prompt. This is not verified on 120b after the fix.
- *"If I moved to Canada I'd live in Vancouver" stored as a goal*: added a prompt rule for `if`-conditional wishes. The annotation regex `(lives?|living) in vancouver` also matches the harmless "would like to live in Vancouver", so this check is stricter than intended. The annotation was left unchanged.
- *gpt-oss-20b sent `update` with a valid target and an empty key*, which was rejected as malformed. That lost miles→km and the new bakery hours. Fixed: the target defines the slot (`reconcile.py`, with a regression test).
- *gpt-oss-20b recall misses* (vegetarian, vegan, novel) are model quality issues: the model returned no proposal. 120b got the first two. Not fixed.

**Latency** (`run_eval --part latency`: MiniLM on CPU, SQLite, no LLM on the response path):

| user memories | retrieval p50 / p95 | whole memory overhead of a chat turn p50 / p95 | "forget that" turn p50 |
|---|---|---|---|
| 10 | 9 / 12 ms | 32 / 41 ms | 23 ms |
| 50 | 20 / 25 ms | 41 / 53 ms | 32 ms |
| 200 | 65 / 72 ms | 88 / 102 ms | 69 ms |

- Retrieval is a linear scan with cosine in Python. Past a few hundred memories it needs a vector index.
- Loading the embedding model cold takes about 15 s once per process; the benchmark's 0.8 ms is the warm, cached load.
- Extraction is off the response path in background mode. Its HTTP latency was p50 0.35–0.7 s and p95 0.7–1.8 s. With free-tier rate-limit waits the stage reached a p50 of 6–9 s, which reflects provider queueing, not the design.
- Explicit "remember" turns are synchronous and pay that latency.
- The 300 ms target is met for the memory layer's own work (p95 ≤ 102 ms at 200 memories) when excluding reply generation. That is a design target measured on this machine, not a guarantee.

**Tokens and cost** (per user per month; assumes 20 conversations × 3 user messages, minus about 13% trivial acks skipped without an LLM call ≈ 52 extraction calls):
- Measured per extraction call: 120b 1,014 in / 113 out; 20b 1,162 in / 100 out. That is ≈ 57k input and 5.7k output tokens a month.
- Adjudication and forget-resolution calls were under 1% of tokens.
- The injected memory block adds ≤ 350 tokens to each reply prompt; typically about 60, so 3.6k–21k a month.
- Prices conflict between sources:
  - Groq's launch prices are $0.15/$0.60 per M tokens (120b) and $0.075/$0.30 (20b) (groq.com day-zero blog; morphllm.com/groq-pricing; flexprice.io/pricing-index/groq).
  - A PricingSaaS tracker reports a Dec 2026 rise to about $0.33/$0.71 (120b) and $0.17/$0.36 (20b).

| extraction model | low price | high price |
|---|---|---|
| gpt-oss-20b | $0.006 | $0.012 |
| gpt-oss-120b | $0.012 | $0.023 (over the $0.02 target) |

  The memory block on the reply prompt adds $0.0005–0.003 a month.
- To stay under the target: use 20b for extraction (`LLM_EXTRACTION_MODEL`, now that the empty-key update is handled), cache the static prompt (about 900 of the 1.1k input tokens), and skip more non-informative turns.

## 8. Known weaknesses (prioritised)
1. **Extraction quality depends on the model.** gpt-oss-20b misses implicit facts (diet stated in passing, novel project) and stored a one-time format request as a preference. 120b is better but not perfect. There is no confidence calibration, and recall/precision come from about 30 annotated checks, which is a small sample.
2. **The privacy gate is keyword-plus-model.** It is English-centric. It over-blocks: a fictional character's allergy kept the whole novel memory out in one run. It under-blocks paraphrases and other languages. There is no second-model verifier.
3. **Key-variance gap in tombstones.** A late extraction of an *older* message from a *different* thread, with a differently worded key than the deleted one, is not caught by the key-hash tombstone. Provenance suppression only covers the original source messages.
4. **Domain-intent retrieval is a hand-written regex map** (six domains). It fixes clear misses but is a heuristic. A better fix is a stronger embedding model or an LLM relevance check under a latency budget.
5. **Merged / non-atomic memories.** If the model packs two facts into one value, forgetting one deletes both. The prompt asks for atomic memories; nothing enforces it.
6. **Single process, single worker, SQLite.** Background jobs that fail are retried only at startup or via `POST /admin/retry-failed` (max 3 attempts), not periodically. Embeddings are stored as JSON floats, which is bulky. Retrieval is a full scan per user. Checkpoint history is never pruned, though it holds no text.
7. **No authentication.** `user_id` is trusted from the request.
8. **Transcript redaction covers user messages only.** Assistant replies that repeated a forgotten fact remain in that thread's transcript, which is used as recent context. Deleting the thread removes them.
9. **Router** is English and imperative-only. "Olvida eso" or "could you maybe not keep that" go to chat and extraction.
10. **Clarification abandonment** is a heuristic: a "?" or more than 6 words or a new intent means the user moved on.
11. **Evaluation**: dataset timestamps are synthetic. Annotations were written by the same agent that built the system, though before looking at model output, so they are not fully independent. Some regexes are imperfect (see the hypothetical note in §7). Real runs were limited by Groq's free-tier daily token caps, so not every fix has a post-fix run on the same model.

## 9. Unverified assumptions
- Dataset messages have no timestamps: replay assumes `started_at + 1 s × index`.
- Retrieval thresholds (0.40, standing preferences, duplicate cosine 0.92) were tuned by inspection on this data with MiniLM. They are not cross-validated.
- Groq free tier limits are 8k TPM. Latency numbers include provider queueing, so they are not representative of a paid tier.
- Token prices used in the cost estimate are from third-party trackers and conflict (see §7).
- A single in-process worker is assumed. Multiple API processes would each run a worker. The jobs table is safe for that (status transitions are conditional), but ordering across processes is not guaranteed.

## 10. Highest-priority areas for adversarial review
1. **Resurrection paths not keyed by provenance**: an *old* disclosure in a different thread, processed late, with a *different* LLM key than the tombstoned one. The key-hash tombstone won't match. See `_write_guard_tx`.
2. **Router false positives and negatives** (`intents.py`): imperative "forget" inside longer messages; non-English commands ("olvida eso") are not handled.
3. **Privacy bypass**: paraphrased health, finance or child facts that the model fails to label and the lexicon misses; sensitive details hidden in `applies_when`.
4. **Alias and key fallback** in `_resolve_alias`: could an `update` land on the wrong memory when two records share a key prefix?
5. **Group forget** with the LLM resolver: does "forget my job stuff" over-delete or under-delete?
6. **Background mode under load**: queue-full behaviour (jobs remain `pending` until restart). `failed` jobs are retried only at startup or via `/admin/retry-failed`.
7. **Response prompt**: stored memories are rendered inside `<notes>` with angle brackets stripped. Injection-like values are blocked at write time, but a value crafted to read as an instruction could still influence replies.
