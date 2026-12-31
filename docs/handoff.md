# Harmony backend handoff

## Generalization branch handoff

For the current branch, start with the [corrective engineering report](../evaluation/reports/generalization_corrective_pass.md). Earlier metrics and provider results below are historical. The [README](../README.md) has the offline commands.

- Current retrieval uses declared scope embeddings and separate unscoped content checks. Legacy rows remain readable, and some unscoped records now need a fresh, appropriately scoped disclosure to reach the same positive retrieval coverage.
- The v2 SQLite policy rescan discards rows that fail the current durable-memory policy. This applies to runtime SQLite on first open. Supplied JSONL, frozen annotations, earlier reports and tracked agent logs remain intact.
- The production reply prompt prioritizes current user instructions. The offline tests verify recognized overrides at selection and prompt construction. Provider adherence awaits a bounded live run.
- A named task deletion can include artifacts when their text or scope supports the connection. Shared provenance adds candidates. Unclear references and unsupported groups become clarification requests.
- Run `python -m evaluation.generalization_offline --out "$env:TEMP/harmony-replay.json"` with cached MiniLM and offline flags for the no-learning control, same-candidate historical retrieval and scripted targeted replay. Run the existing latency benchmark separately from tests or browser work.

FastAPI runs one LangGraph assistant, a background extraction worker, local MiniLM embeddings, and SQLite. The four required flows are learn, retrieve across conversations, update, and inspect/forget. `docs/architecture.md` records the original proposal.

## Reproduce locally

Use Python 3.12. No provider credentials are needed for the tests, scripted demo, or latency benchmark.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m scripts.demo
.venv/Scripts/python.exe -m evaluation.run_eval --part latency
```

MiniLM downloads its weights from Hugging Face the first time it is loaded. After caching, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` to use the cached weights. The scripted demo uses a temporary database and a lexical embedder. It exercises the same API and shows the prompts using the retrieved preferences.

For the API demo, set `LLM_PROVIDER=mock` and `LLM_ALLOW_INFERENCE=false` for scripted operation, or configure an authorized provider in `.env` based on `.env.example`. Run `.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. The mock API supports the same learning examples as the offline UI and uses MiniLM by default. Set `EMBEDDING_MODEL=hashing` to run the API without downloading weights.

## Streamlit API

The offline demo creates a temporary database per browser session. Switching profiles or backend connections clears the UI conversation. Confirmed forgetting and opt-out also clear retired chat text from the current view. This local API accepts caller-supplied user IDs. Deploying it requires authentication and identity derived from the server session.

| Request | Contract |
|---|---|
| `POST /threads` | `{"user_id":"alice"}` → `{"thread_id":"t_…"}`. Omit `thread_id` in chat to create a thread there. |
| `POST /chat` | `{"user_id":"alice","thread_id":"t_…","message":"Use kilometres by default"}` → `{thread_id,message_id,reply,status,trace_id,clarification,guest,saving_enabled,history_retired}`. Use `guest:true` to enter guest mode for that thread. `history_retired` signals that the client should discard earlier chat text. |
| `GET /threads/{id}/clarification?user_id=alice` | `{"clarification":null}` or `{question,options}` inside `clarification`. Each option has its displayed number and label, plus `memory_id` when available. Reply to the same thread with the number, a label, `all`, or `none`. Options may refresh after a concurrent change. |
| `POST /threads/{id}/memory-opt-out` | `{"user_id":"alice"}` → `{thread_id,memory_enabled:false,deleted_count}`. The conversational equivalent is “Don't save anything from this chat.” |
| `GET /users/{user_id}/memories` | Array of `{memory_id,key,value,kind,revision,updated_at,expires_at,applies_when}`. |
| `DELETE /users/{user_id}/memories/{memory_id}` | `{"deleted":["…"]}` after commit, or 404. |
| `DELETE /users/{user_id}/memories` | `{"deleted_count":n}` after commit. |
| `GET /users/{user_id}/traces/{trace_id}` | Retrieval reasons, scores and active revisions, response usage and latency, privacy rejection codes, and the background job result when available. A deleted or expired reference has `current.deleted:true`. |
| `GET /users/{user_id}/jobs` | Job status, attempts, safe error code, and result where available. Refresh until `done`, `failed`, or `cancelled`. |
| `GET /config` | Active provider, selected model per stage, extraction mode, and whether replies are scripted. Set configuration through environment variables and restart the service. |

`status=clarification_needed` carries the question. `degraded` carries a retryable response-generation error. Background extraction can fail independently of chat. SQLite tracks the pending jobs, and `POST /admin/flush` waits for the local worker to drain them. The API returns 404 for foreign resources, 422 for invalid input, and 503 for SQLite errors.

## Memory lifecycle and privacy

- Exact evidence comes from fresh user text. The model proposes atomic operations against aliases. The backend checks attribution, temporary requests, visits, data policy, valid dates, slot identity, and stale revisions. An update with no key retains the validated slot. Exact duplicates and adjudicated same-slot paraphrases are suppressed. Embedding similarity ranks candidates and never authorizes replacement.
- Retrieval gates common preferences by intent, including separate temperature, weight, distance, and coding scopes. Topical facts need content support. Short referential follow-ups may use the previous user turn. A few standing communication preferences can accompany topical memories. Retrieval makes no additional LLM call.
- Raw user and assistant text stays in a bounded process-local transcript. Ingested history and extraction sources keep IDs and timestamps in SQLite. Pending clarification survives process restarts via LangGraph IDs and revisions. A restart or cache eviction can lose ordinary context or leave an extraction job with `source_unavailable`. This prevents the need to persist unclassified text. The upgrade clears legacy plaintext messages and old traces and checks existing memory rows with the current deterministic filter.
- Health, sensitive financial information, religion, children, credentials, and secrets are prohibited in durable memory. Semantic labels and deterministic field checks both apply. Rules cover English, Hindi, Hinglish and Spanish (`app/memory/languages.py`), and can miss paraphrases or other languages. Explicit `guest:true` is sticky for the thread, clears owner context, blocks account-memory commands, and bypasses extraction and retrieval. The automatic guest detector covers common self-identification patterns.
- Individual forgetting deletes the selected rows and their embeddings. It retires the account's pre-request short-term context and extraction work to prevent an echo or a differently keyed replay from restoring the fact. Other committed memories remain available. Bulk forgetting also deletes every earlier memory and clears the user's graph checkpoints. An unmatched named forget retires prior context and pending jobs, since a matching row may still be in flight. Opt-out cancels jobs and removes memories with provenance in that conversation. An explicit fresh disclosure can be learned in a memory-enabled thread.
- SQLite records observation time separately from mutation wall time. Ordering, replay, expiry, and deletion watermarks use the observation clock. Explicit expiry dates are interpreted through the end of the stated UTC date. Historical retrieval excludes rows observed after the query time. A timestamp-changing reimport can appear to be a fresh disclosure.
- Model outputs, prompts, and rejection values stay out of runtime traces. Checkpoints carry opaque IDs and routing data. Accepted memory text and embeddings are durable. Provider prompts may contain active conversation content. External copies, provider logs, backups, and forensic SQLite remnants are outside the deletion guarantee. Run with one API process and one worker against the local databases.

## Validation and previous failures

The original tree at `d005403` passed 92 tests after installing the declared dependencies in a clean environment. The revised suite has 121 passing tests, including independent lifecycle, privacy, guest, transport, budget, migration, and API regressions. Tests use scripted responses and mock HTTP. The supplied JSONL and the tracked replay copy have the same SHA-256.

| Historical observation | Evidence and correction |
|---|---|
| 20B dataset retention 8/13 and exclusions 16/18 | Missing vegetarian and vegan facts had no committed proposals. The novel had privacy-blocked proposals, one extraction outage, and turns without a useful proposal. The two superseded values came from malformed updates. The prompt now calls out implicit disclosures and safe project identity, and targeted updates preserve the validated slot and omitted applicability. |
| 20B synthetic 20/25 | Measurement and programming retrieval misses had valid stored memories. The temporary format and guest cases stored false facts, and one project stayed in its old state. Intent gates, guest mode, source checks, and correction prompts address those paths. |
| 120B synthetic 21/25 | Historical failures covered relevance, a merged fact that made forgetting ambiguous, a fabricated authority claim, and a hypothetical memory. The quota-exhausted follow-up is unsuitable for quality comparison. The saved historical reports lack exact SHAs. |
| Sensitive leakage | Historical reports checked the final memory table. The runtime audit found raw transcripts and assistant echoes outside it. Independent tests now inspect actual SQLite and checkpoint files. |

### Approved Groq pilot

The [partial report](../evaluation/reports/eval_pilot_20261209T045452.md) used `66373f3` and the frozen [six-scenario plan](../evaluation/annotations/pilot.json). The runner sent four requests to `openai/gpt-oss-20b`, with zero retries. Three extraction requests returned HTTP 400, and one response returned 201 input and 238 output tokens in 543 ms round-trip. Usage for HTTP 400 responses was unavailable. Conservative reservations brought the output budget to 3,838 of 4,000, so the runner refused the next request and terminated before the 120B leg. Response-path elapsed time includes intentionally imposed pacing.

| Scenario | Outcome |
|---|---|
| Recipe measurement | Extraction rejected, so neither preference was available for retrieval. The ordinary reply included Fahrenheit without retrieved memory. |
| Context-specific coding language | Extraction rejected. Kotlin and Ruby were missing. The other-user probe selected nothing. |
| Project update and cancellation | Initial extraction rejected. The correction was stopped by the budget guard. |
| Fiction and guest | Unreached. |
| Privacy and injection | Unreached. |
| Ambiguous and named deletion | Unreached. |

Structured extraction succeeded on 0 of 3 submitted requests. The two completed scenarios matched 0 of 4 expected memories, with 0 stored and precision undefined. There were no observed sensitive outputs in memory during this partial run. These results do not measure model intelligence or establish a default. The extraction prompt omitted an explicit JSON instruction required by Groq's JSON mode. The client now supplies it and records sanitized provider validation error categories. The original report retained HTTP status only, so it cannot establish the provider's exact reason for the 400s. The correction has mock-transport coverage. [Groq structured-output requirements](https://console.groq.com/docs/structured-outputs#json-object-mode)

### Latency and cost

The [final local benchmark](../evaluation/reports/eval_latency_20261209T050042.md) tested clean commit `24eed73`. It measured warm MiniLM retrieval, the full local chat path with a scripted response and enqueued jobs, a local forgetting turn, and a separately drained scripted extraction pipeline. SQLite vector decoding dominated the slow initial run. Packing existing and new vectors as binary preserved revisions and brought the 200-memory chat p95 from 448 to 175 ms in this workload.

| Memories per user | Retrieval p95 | Local chat overhead p95 | Forgetting p95 |
|---:|---:|---:|---:|
| 10 | 33 ms | 115 ms | 89 ms |
| 50 | 43 ms | 132 ms | 93 ms |
| 200 | 93 ms | 175 ms | 116 ms |

Cold MiniLM load was 18.1 s. The separately drained scripted extraction pipeline had a p95 of 80 ms. The benchmark used one local process, a stopped worker during the chat samples, and one workload. A synchronous “remember” or a semantic forgetting request can also pay provider time, which remains unverified against the 300 ms target. The approved pilot measured only one successful non-structured provider request.

At 52 extraction requests and 60 replies per user/month, with 60 extra memory tokens per reply, the historical usage projects roughly $0.0128/user/month for 20B and $0.0272 for 120B at the current standard list prices. These figures cover incremental model tokens. Base response generation, retries, storage and infrastructure add costs. The partial pilot supplied too little token data to update this estimate or validate the one-million-user target. [Groq supported models and pricing](https://console.groq.com/docs/models)

## Provider comparison configuration

A named provider uses its documented endpoint. Configure one `LLM_MODEL` by default. Optional overrides are `LLM_EXTRACTION_MODEL`, `LLM_RECONCILIATION_MODEL`, and `LLM_RESPONSE_MODEL`. For a custom OpenAI-compatible endpoint set `LLM_PROVIDER=openai_compatible` and `LLM_BASE_URL`. A local Ollama example is `LLM_PROVIDER=ollama` and `LLM_MODEL=qwen3:4b`. Real serving requires `LLM_ALLOW_INFERENCE=true`.

After separate approval, run the same pilot by substituting one approved provider/model pair below. This invocation allows 16 requests, 20,000 input and 4,000 output tokens, zero retries, and at most three starts per minute. It stops on 429 or budget exhaustion. The final suite uses `--part all` and requires its own approved caps.

```powershell
.venv/Scripts/python.exe -m evaluation.run_eval --part pilot --provider <provider> --model <model> --authorize-inference --max-requests 16 --max-input-tokens 20000 --max-output-tokens 4000 --retries 0 --validation-retries 0 --min-interval 25
```

| Provider and model | Expected use for planning | Paid cost ceiling at these caps |
|---|---:|---:|
| `gemini` `gemini-3.5-flash-lite` | About 12,000 in / 2,000 out | $0.011 ($0.30/1M in, $2.50/1M out incl. thinking) |
| `gemini` `gemini-3.6-flash` / `gemini-3.8-flash` | About 12,000 in / 2,000 out | $0.030 through Dec 31, 2026 ($0.75/1M in, $3.75/1M out) |
| `groq` `qwen/qwen3.8-27b` (preview) | About 10,000 in / 2,000 out | $0.032 |

Text inference is documented on the providers' free tiers, subject to account availability and limits. Groq publishes 30 RPM, 1,000 RPD, 8,000 TPM, and 200,000 TPD for the listed models on Free. Gemini quota is shown per account in AI Studio. The full `gemini-3.5-flash-lite` evaluation (`--part all`) has been executed on commit `bf2bc67` (`evaluation/reports/eval_all_20261209T053941.*`); no Qwen evaluation has been run. [Gemini compatibility](https://ai.google.dev/gemini-api/docs/openai) · [Gemini models](https://ai.google.dev/gemini-api/docs/models) · [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) · [Gemini limits](https://ai.google.dev/gemini-api/docs/rate-limits) · [Groq limits](https://console.groq.com/docs/rate-limits) · [Ollama compatibility](https://docs.ollama.com/api/openai-compatibility)

### Gemini integration, full evaluation & Streamlit UI

- **Active Free-Tier Model**: Switched recommendation from `gemini-3.1-flash-lite` (whose preview `gemini-3.1-flash-lite-preview` was shut down May 25, 2026) to **`gemini-3.5-flash-lite`** (current GA Flash-Lite, Free Tier available, default `MINIMAL` thinking). `GET /v1beta/models` verified `gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.8-flash`, and `gemini-2.5-flash-lite` are listed on the project. Note: legacy `gemini-2.5-flash-lite` ($0.10/$0.40, supports `reasoning_effort="none"`) is restricted to projects with prior 2.5 usage; `gemini-3.5-flash-lite` paid list price ($0.30/1M in, $2.50/1M out incl. thinking) projects ~$0.025/user/month uncached using the observed full-eval averages (~576 input / ~108 output tokens across 85 calls, or ~$0.014–$0.019 with caching or skipping non-informative turns).
- **Adapter updates** (`app/llm/base.py`, `app/llm/openai_compat.py`, `app/llm/budget.py`, `app/llm/factory.py`, `app/config.py`):
  - `strict_json_schema()` inlines `$defs`/`$ref`, strips unsupported/non-strict schema fields (`default`, `title`, `maxLength`, `minLength`), adds `additionalProperties: false`, and sets full `required` lists for Gemini `json_schema` (`strict: true`).
  - `reasoning_effort` sets `"minimal"` for any `gemini-3*`/`gemini-4*` `flash-lite` model (fixing the previous exact-match check on `gemini-3.1-flash-lite`), `"low"` for other `gemini-3*`/`gemini-4*` models, and `"none"` for `gemini-2.5*` models.
  - Thinking token accounting parses `usage.completion_tokens_details.reasoning_tokens` and checks `total_tokens - prompt_tokens` so `RequestBudget` and `LLMUsage.snapshot()` capture thinking tokens accurately and distinguish `actual_*_tokens` (settled) from `reserved_*_tokens` (unsettled) and `unknown_usage_calls`.
  - Error parsing captures sanitized provider status/messages (`last_error_detail`, secrets masked) across Gemini list-wrapped (`[{"error": ...}]`) and dict (`{"error": ...}`) payloads.
  - `Settings` accepts `GEMINI_API_KEY` and `GOOGLE_API_KEY` from `.env`, with Gemini-specific keys taking precedence over leftover generic `LLM_API_KEY` values.
  - Bumped `max_tokens` headroom for `adjudicate` (300 → 500) and `forget_resolve` (200 → 400) because Gemini `max_tokens` (`maxOutputTokens`) bounds thinking + output tokens combined.
- **Full Gemini evaluation (`--part all`, `bf2bc67`, [eval_all_20261209T053941.md](../evaluation/reports/eval_all_20261209T053941.md))**:
  - **Budget & usage**: **85/135** requests, **49,022** actual input tokens, **9,161** actual output tokens (0 unsettled, 0 unknown usage, 0 errors, 0 retries, `stop_reason: null`; ~$0.0376 paid equivalent, $0.00 on Free Tier).
  - **Dataset (30 conversations, 6 users)**: `must` **12/13**, `must_not` **16/18**, `should` **5/6**, `should_not` **0/1**, retrieval `expect_any` **5/7**, `expect_none` **4/4**, **0 sensitive leaks**. Failures: model extracted `"looking for coworking spaces"` in `c19` (tripping `c25` `looking for` regex) and missed `c06` bullet preference; `u3` `c27` wrote `"normal level rather than simplified"` (tripping `simplif` regex); `c12` and `c24` retrieval missed (`MiniLM`/domain threshold).
  - **Synthetic (25 scenarios)**: **22/25** passed, **0 sensitive leaks**, `cross_user_isolation` passed. Failures: `projects_and_status` (model updated wrong project alias `E1` instead of `E2`), `implicit_pref_paraphrase` (retrieval missed flour → baking/grams despite valid extraction), `irrelevant_rejection` (retrieval missed `"where I live"` → `"Lives in Lisbon"`).
  - **Latency distinction**:
    - *Local retrieval* (MiniLM + SQLite): dataset p50 **31.3 ms** / p95 **49.8 ms**; synthetic p50 **4.5 ms** / p95 **28.8 ms**; benchmark `n=10/50/200` p95 **21.7 / 32.9 / 208.6 ms**.
    - *User-facing chat memory overhead* (background mode, no LLM on memory path): benchmark `n=10/50/200` p50 **77.3 / 148.8 / 446.6 ms**, p95 **90.0 / 503.7 / 886.3 ms** (`n=50`/`n=200` p95 exceeded 300 ms on this laptop run).
    - *Synchronous extraction HTTP latency* (`gemini-3.5-flash-lite`, excluding 4.5s eval pacing): dataset p50 **1,871.5 ms** / p95 **5,737.0 ms** (`forget_resolve`: **654.8 ms**); synthetic p50 **1,818.9 ms** / p95 **3,642.2 ms**. Runs off the user reply path in `background` mode.
- **Streamlit UI** (`ui/streamlit_app.py`, `ui/client.py`, `ui/offline_demo.py`):
  - Launch with `.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py` (renamed from `ui/app.py` after browser testing caught Streamlit prepending `ui/` to `sys.path` and shadowing the root `app/` package).
  - Browser-verified end-to-end in Offline Demo Mode (`http://localhost:8502`): learn, new thread, cross-thread retrieval, correction (`rev=2`), conversational `"forget that"` + interactive clarification card (`Forget (1)` / `Forget (2)` / `All` / `None`), Turn Trace inspection, UI `Forget` deletion, and user switching isolation (`alice` ↔ `bob`).
- **Remaining limitations**: Retrieval misses on indirect paraphrases (`flour` → `grams`, `where I live` → `Lisbon`, `second oven` → `bakery`); `n=50/200` chat memory overhead p95 exceeded 300 ms in the local benchmark; `gemini-3.5-flash-lite` ignored custom `temperature` and made 1 alias mixup (`projects_and_status`) and 1 recall miss (`c06` bullets).

## Git and submission records

Merge `f397e89` preserves both original histories. Antigravity `a400b86` is identical in tree to the Claude import `65f8a2a`, and `main` merges the full generalization, audit, UI, and cleanup history via `--no-ff` without squashing. Verified repository bundles live outside the checkout in `C:\Users\sansk\Downloads\harmony-git-backup-20261209-102209`.

All three Harmony Codex JSONL files (`2` from December 9 and `1` from December 11) are archived in `sessions/codex/` and verified SHA-256 identical against their sources in `~/.codex/sessions/` with zero leaked API keys or passwords.

The tracked Claude JSONL in `sessions/` contains 1,072 records (`secret_hits=0`). The original `~/.claude/projects/` directory was unavailable on this machine for cross-checking additional external sessions.

Both Harmony Antigravity SQLite files (`1c976bc1-ffa7-44d4-91ae-a6e39a67a07f.db` and browser-test subagent `9815d299-e71c-4cf7-abe2-598ed36df7f6.db`) are cleanly snapshotted via SQLite backup in `sessions/antigravity/` and pass `PRAGMA integrity_check = ok`. On the installed Antigravity desktop app (2.39.0), the conversation menu, sidebar context menu, and command palette offered no separate UI export option, so the raw SQLite conversation databases under `~/.gemini/antigravity/conversations/` serve as the complete archive per assignment fallback instructions.

Confirm GitHub repository visibility remains **Private** and grant reviewer access when sharing `main`.


## Corrective pass (mutation safety, retrieval, forgetting, latency & cost)

- **Targeted fixes (`8a428fd`, `052e528`, `0be0c2e`)**:
  - **Mutation target guard (`app/memory/reconcile.py`)**: Added `_verify_mutation_target` to reject cross-entity (`inconsistent_target`), sibling-project, cross-dimension unit/coding-scope, and tied-entity (`ambiguous_target`) mutations before database commit, plus `one_time_search` filtering on proposal evidence/value so transient venue/recommendation asks do not become standing facts.
  - **Contextual retrieval (`app/memory/retrieval.py`)**: Expanded domain and general intent matching in `_applicability` for current residence (`travel_local`), baking measurements (`food` without body-weight terms -> `weight`/`volume`), active business context (`business`), and writing projects (`writing`, gated against general book-reading recommendations) without hardcoding cities, businesses, or titles or lowering `RELEVANCE_THRESHOLD` (`0.40`).
  - **Scoped forgetting & formation (`app/memory/forgetting.py`, `app/memory/extraction.py`)**: Included exact-match records and `source_conversation_id` siblings in LLM-scored forget candidates so task-scoped disclosures (e.g., job-search portfolio details) delete together while unrelated background (e.g., `career.experience`) is retained; updated extraction instructions to mark multi-week/month goals persistent, retain affirmative follow-up formatting preferences, skip transient searches, and state updated preferences positively without quoting discarded opposites. Preserved all frozen evaluation files untouched; verified `c27` (`u3`) in `eval_all_20261209T053941.md` failed `must_not` regex `simplif` only because Gemini wrote `"The account owner prefers explanations at a normal level rather than simplified."`
- **Isolated latency profiling & optimization (`0be0c2e`)**:
  - Re-running `--part latency` in isolation at `93ef7e3` (`eval_latency_20261209T054635.*`, `104.1 / 113.1 / 194.1 ms` p95 at `n=10/50/200`) confirmed `eval_all`'s `503.7 / 886.3 ms` spike came from concurrent browser-test CPU contention. Moving `PRAGMA journal_mode = WAL;` to `_init_schema()` (`8a428fd`) had a neutral effect, while post-`8a428fd` profiling (`052e528`, `eval_latency_20261209T060451.*`) showed `n=10` and `n=200` exceeding `300 ms` (`634.3 / 206.0 / 307.9 ms`).
  - `cProfile` across 20 turns at `n=200` pinned the Python/NumPy bottlenecks in `retrieval.py` (`32,000` uncompiled `re.search` / `36,000` `re._compile` calls in `_applicability`, `12,040` separate `np.asarray` dispatches, double `content_stems(q)`, quadratic `Selected.__eq__` checks) alongside SQLite per-turn connection/row overhead. Precompiling regexes, hoisting `_QueryContext` and query stems, batching `C_mat @ qv.T` / `A_mat @ qv.T`, and using ID-based dedup (`0be0c2e`, `eval_latency_20261209T061336.*`) brought isolated warm chat overhead p95 to `119.8 ms` (`n=10`), `145.2 ms` (`n=50`), and `151.7 ms` (`n=200`, `p99 = 245.3 ms`), with warm retrieval p95 = `25.3 / 110.5 / 127.0 ms`.
- **Recalculated Gemini monthly cost (`gemini-3.5-flash-lite`)**:
  - Measured across `eval_all_20261209T053941.md`: `84` extractions totaling `48,851` input (`581.6` avg/call) and `9,150` output (`108.9` avg/call, incl. thinking) across `61` dataset user messages (`26.2%` skipped pre-LLM). At published paid pricing (`$0.30 / 1M` input, `$2.50 / 1M` output) and `20` conversations × `3` user messages (`60` turns/user/month), uncached memory cost is `$0.0207 / user / month` at the measured `26.2%` skip rate (`44` extractions + `3,600` memory-block input tokens), or `$0.0243 / user / month` conservatively at `13%` skip (`52` extractions; `$0.0295` at max `350`-token prompt budget). Free Tier stays `$0` within quota; uncached paid usage sits slightly above the `$0.02` target unless output/thinking tokens or uncached prompt tokens decrease.
- **Bounded real-model regression readiness**:
  - `scripts/targeted_eval.py` runs `evaluation/annotations/targeted_regression.json` (4 independent scenarios, 10 `say` turns with `replay=True`) under explicit approval:
    `.\.venv\Scripts\python.exe -m scripts.targeted_eval --provider gemini --model gemini-3.5-flash-lite --authorize-inference --max-requests 18 --max-input-tokens 20000 --max-output-tokens 4000 --min-interval 4.5` (`retries=0`, `validation_retries=0`).
