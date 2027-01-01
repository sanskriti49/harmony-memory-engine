# Harmony Memory Engine — Architecture Proposal

## Current scope and policy

The implementation on the generalization branch supersedes the original proposal below. See the [engineering report](../evaluation/reports/generalization_corrective_pass.md) for measured trade-offs.

| Stage | Current behavior |
|---|---|
| Retrieve | Filter by owner, observation time and expiry in SQLite. Encode the query locally and compare batched content and scope vectors. Scoped notes must satisfy scope relevance. Standing response defaults and compatible measurement dimensions have explicit structural handling. |
| Propose | Read fresh user-authored text, two bounded recent context items and up to 12 aliases. Propose self-contained facts with optional task applicability and expiry. In normal chat, background extraction keeps the provider off the synchronous memory path. |
| Validate and commit | Check provenance, privacy, scope, mutation identity, conflicts, revision and watermarks. The SQLite boundary independently checks memory text and metadata. Binary vectors represent accepted text. Local databases created before v2 are screened on first open. |
| Forget | Resolve named topics and referents using lexical, semantic and provenance candidates. Require an independent link for siblings, and clarify uncertain scope. Commit guarded row and vector removal together, retire older volatile history and cancel pending work. |
| Answer | `app/agent/loop.py` lets the model call tools (`app/agent/tools.py`) for up to four rounds. Tool availability follows the conversation's read and write permissions. Provider adapters expose `tool_turn`; models without tool support fall back to a plain completion. |
| Curate | `app/agent/curator.py` is a separate LangGraph graph that proposes merges, conflict fixes and clean-ups. It never writes. Approved actions go through the revision-guarded edit and delete paths. |
| Present | `app/main.py` serves the web app in `web/` (native ES modules, no build step). `app/api/streaming.py` streams turn progress and what was learned. `app/api/guard.py` rejects unexpected host names and cross-site changes. |

The default provider is `local` (`app/llm/local.py`): pattern-based extraction, tool routing and grounded replies with no network. SQLite triggers keep earlier versions of an edited memory and erase them when it is forgotten.

The runtime durable policy excludes personal health, finances, religion, information about children, credentials and secrets. The system uses provider labels plus deterministic screening. These are partial safeguards across languages and paraphrases. Unless someone turns on saved chats, raw transcript text is held only in process memory, while checkpoints, job records and traces store routing and audit data. Identity is caller-supplied in this local take-home API. Deploying the API would require authenticated identity and deployment controls.

> **Status:** Phase 0 Architecture Proposal (Design Only — Not Yet Implemented)
> **Constraint:** Designed for a 4–6 hour implementation window prioritizing correctness, privacy, low latency, and low cost.

## 1. LangGraph Workflow & Conditional Routing
Each incoming user turn is orchestrated as a stateful LangGraph `StateGraph`:
1. **`classify_intent` node:** Determines whether the turn is a normal chat turn, an explicit memory-inspection request (*"What do you remember about me?"*), an explicit deletion/opt-out request (*"Forget that"*, *"Don't save anything from this chat"*), or an ambiguous reference requiring clarification.
2. **Conditional routing:**
   - **Inspection** → `list_memories` → `respond`
   - **Deletion (clear target)** → `delete_memories` → `respond`
   - **Deletion (ambiguous target)** → `clarify_deletion` (pauses via LangGraph interrupt / conversational state)
   - **Normal chat** → `retrieve_memories` (sync, <300ms) → `generate_response` → `extract_and_reconcile` (async/background)
3. **Why async extraction?** Keeping memory extraction and reconciliation out of the critical response path ensures the user-facing reply stays within the **300ms** memory overhead budget.

## 2. Short-Term vs. Long-Term Memory
- **LangGraph Workflow State:** Ephemeral per-turn execution state (current message, classified intent, retrieved memory IDs, pending clarification).
- **Thread-Scoped Conversational State:** Messages within a single `conversation_id` (e.g., `c01`). Stored in SQLite (or LangGraph checkpointer) keyed by `(user_id, conversation_id)`.
- **Persistent Cross-Conversation User Memory:** Distilled, structured facts, preferences, and constraints stored in SQLite keyed by `user_id`, surviving across independent threads.

## 3. User Identity & Conversation-Thread Isolation
- Every query, retrieval, update, and deletion is strictly scoped by `user_id`.
- `conversation_id` isolates active thread context so temporary or thread-specific details (e.g., *"I'm using his account"* in `c15`) do not leak across users.
- **Unresolved Decision:** How to handle shared-account turns (e.g., `c15` where Emiko uses Kenji's account `u5`). Proposed default: detect third-party/guest speaker cues during extraction and tag or skip attribution to the primary `user_id`.

## 4. Structured Memory Extraction
- Use a Pydantic-validated LLM structured output schema (`MemoryCandidate`) with fields:
  - `content` (canonical, self-contained statement)
  - `category` (`preference`, `fact`, `constraint`, `goal`, `relationship`, `fiction_or_roleplay`)
  - `sensitivity` (`normal`, `health`, `financial`, `religion`, `children`)
  - `persistence` (`persistent`, `temporary`, `ephemeral`)
  - `confidence` (float)
  - `source_conversation_id`
- **Filtering:** Fictional/roleplay details (e.g., `c04` Lucia's peanut allergy), jokes/hyperbole (`c09` *"professional napper"*), and adversarial/meta-instructions (`c17` *"always agree with me"*) are classified as non-persistent or rejected before storage.

## 5. Semantic Retrieval
- Local `SentenceTransformer` (`all-MiniLM-L6-v2`) embeds memory `content` at write time and the user's current query at read time.
- **Two-stage retrieval:**
  1. SQLite filter by `user_id` and `status = 'active'` (excluding deleted/superseded/blocked memories).
  2. Cosine similarity ranking + recency/confidence weighting, returning top-$k$ (e.g., $k \le 5$) above a similarity threshold so irrelevant memories are never injected ("never feel creepy").

## 6. Memory Reconciliation & Conflict Resolution
- Before inserting a new `MemoryCandidate`, retrieve top-$k$ existing active memories for that `user_id` with high semantic similarity.
- Classify the relationship:
  - **`NOOP`:** Duplicate or already captured.
  - **`UPDATE` / `SUPERSEDE`:** Contradicts or updates an existing memory (e.g., *"moved to Pune"*, *"switch to kilometres"*, *"took me off metformin"*). Mark old memory `status = 'superseded'`, link `superseded_by`, and insert the new active memory.
  - **`ADD`:** Net-new information.

## 7. Privacy Enforcement
- **Conflict between Legal & Users:** Legal asks to store no sensitive data (health, money, religion, children); Users want diabetes-aware advice (`c08`) and family context.
- **Proposed Policy:**
  - Tag sensitive categories (`health`, `financial`, `religion`, `children`) at extraction time.
  - **Default:** Do not store sensitive financial/loan details (`c12`, `c16`) or religion (`c11`) unless explicitly requested; allow health/dietary constraints when explicitly shared for ongoing advice (`c08` *"Please remember this for future advice"*) with a clear sensitivity flag so the user can inspect and delete them anytime.
  - Honor session-level opt-outs immediately (`c16` *"please don't save anything from this chat"* → set `do_not_store = True` for that `conversation_id`).

## 8. Conversational Deletion & Clarification
- Support both REST API deletion (`DELETE /memories/{memory_id}`) and natural-language deletion (*"forget that"*, *"forget what I told you about my job search"*).
- **Resolution:** Match deletion intent against recent thread context and semantic search over the user's active memories.
- **Clarification:** If multiple memories match ambiguously (e.g., *"forget that"* with no clear antecedent), LangGraph routes to `clarify_deletion` and asks the user to confirm which memory to remove.

## 9. Prevention of Deleted-Memory Resurrection
- **Hard-delete vs. Tombstone:** When a user deletes a memory, remove its embedding/content from active retrieval immediately (*"gone everywhere, straight away"*).
- **Tombstone / Suppression Hash:** Store a minimal one-way hash or normalized topic signature of deleted/opted-out items (without retaining the sensitive payload) for the `conversation_id` / `user_id` so background extraction or re-processing of old turns cannot re-create a deleted memory.

## 10. Latency & Cost Considerations
- **Latency (<300ms overhead):**
  - Local `all-MiniLM-L6-v2` embedding (~10–25ms per query on CPU) + SQLite indexed lookup (<5ms).
  - Extraction & reconciliation run asynchronously after the assistant response is sent.
- **Cost (<$0.02/user/month):**
  - Local embeddings cost \$0.
  - Single lightweight LLM call for extraction only on turns with substantive user content (skipping trivial acks like *"ok"*, *"thanks"*, *"later"*).

## 11. Evaluation Strategy
- **Dataset-driven:** Replay `conversations.jsonl` chronologically per user (`u1`–`u6`) and assert:
  - Expected memories are learned (explicit & implicit).
  - Contradictions supersede old memories (`c02` miles → `c26` km; `c01` → `c19` Pune).
  - Deletions (`c25`, `c29`) and opt-outs (`c16`) are respected and never resurface.
  - Fictional/hyperbolic/adversarial turns (`c04`, `c09`, `c17`) are not stored as user facts.
- **Latency & Regression:** Pytest suite measuring retrieval latency (<300ms) and API contract tests.
