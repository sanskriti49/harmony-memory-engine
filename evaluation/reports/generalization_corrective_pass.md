# Harmony generalization and privacy corrective pass

## Scope and evidence

The take-home requires learning durable user information, retrieving relevant information across conversations, letting users inspect and forget it, and updating it when it changes. The take-home quotes a 300 ms reply overhead budget and a $0.02/user/month cost goal at one million users. It does not specify a percentile, request pattern or cost allocation. This pass uses chat-path p95 as the engineering criterion and reports incremental API cost separately from infrastructure and ordinary chat generation. The selected privacy policy excludes personal health, finances, religion and child information, plus credentials and secrets.

The 30 attached conversations and tracked replay copy share SHA-256 `8c78c04001b7afafa64132c6cd055d80694dbae59f25c58665066bccc503c4bd`. The baseline branch point is `8e6d6d4`. The original checkout was on `main` at `100500c`, a subsequent README-only commit. The branch starts at the exact requested baseline. Supplied conversations, annotation files, benchmark code, historic reports and tracked session records are unchanged.

## Independent audit

**1** legitimate deterministic safeguard, **2** reasonable general heuristic, **3** brittle or broad heuristic, **4** dataset-specific fit, **5** unverified with current evidence.

| Area | Classification | Finding and action |
|---|---:|---|
| Named retrieval domains | 4 | `_DOMAINS` and `_CODING_SCOPE` admitted hand-selected activities and software disciplines. The intent branch assigned eligible records a score of at least 0.48 regardless of semantic relevance. Removed both taxonomies and the branch. |
| Writing, retail and local-travel rules | 4 | The novel recommendation exclusion compensated for a topic/action mismatch. In development probes, MiniLM scored a generic book recommendation at 0.541 against the novel memory and scored a request to edit dialogue at 0.163. Scoped descriptions of the intended writing task scored 0.256 and 0.725 respectively. Replaced the bespoke rule with explicit applicability and an ownership or entity-reference check for unscoped projects and goals. |
| Auxiliary gating | 3 | A lexical prerequisite prevented scope similarity from contributing to paraphrases. Content and scope are now separate admission paths, and an explicit scope must pass its own gate. The development pottery probe scored 0.002 against the preference value and 0.511 against scope plus slot. The unrelated pottery identification probe scored 0.398 against scope plus slot. |
| Measurement and response defaults | 1, 2 | Compatible dimensions retain bounded rules. Reply-local format and direct replacement cues suppress conflicting defaults where detected. The response prompt gives the current message precedence for remaining instructions. The 350-token estimate includes rendered scope text. |
| Privacy rules | 1, 3, 4 | Credential formats, label rejection and hard storage policy are legitimate. Bare `token`, `secret`, `pain`, substring `invest\w*`, bank brands and context-free ages were broad or fixture-shaped. Replaced them with bounded disclosure patterns and format checks. Added contextual French, Spanish and credential patterns. Deterministic checks cannot interpret all languages, metaphors or unfamiliar diagnoses. |
| Durable artifacts | 1, 3 | Raw messages and assistant echoes are already volatile. Graph checkpoints, job results and runtime traces contain IDs, state, timings and reason codes. The repository only checked memory key, value and `applies_when`, leaving nested metadata unchecked. The write boundary now screens category and nested text, and the local v2 migration removes detected unsafe rows from v1. It exempts canonical generated v4 provenance UUIDs to prevent random card-number false alarms. |
| Mutation target and collisions | 1, 3, 4 | The alias/revision guard and optimistic ownership checks stay. The model could influence sibling comparison by echoing a wrong key or by returning an adjudicated update for a colliding project. Compare independently grounded wording across current records, include arbitrary scopes, check dimensions against the proposed value, and verify adjudicated merges against the same target rules. The remaining short token-prefix normalization can conflate similar names. |
| Intent and extraction | 2, 3, 4 | The prior search allowlist used job/housing categories as a proxy for persistence. Replaced with immediate-request and recurring/duration signals. The prompt describes enduring goals, dated temporary facts, affirmative defaults, reversals, separate slots and independently safe clauses. Exact normalized evidence verifies attribution to fresh text. A matching span alone cannot prove every semantic entailment. |
| Selective forgetting | 1, 2, 3 | Exact, lexical, semantic and provenance candidate resolution remain. A group must include an explicit anchor when available. Weak siblings require an independent link in value, slot or scope. Wrong aliases, malformed cardinality or unsupported group members trigger clarification. Exact-key lexical roots and provenance remain candidate signals. |
| Resurrection | 1, 5 | Guarded writes check source owner, source type, flags, watermarks, tombstones and revision in the write transaction. Deleted rows lose their embeddings, pending jobs are cancelled, and stale transcript and same-time replay are retired. Timestamp-changing reimports and a genuinely fresh disclosure can be treated as new. Backup/provider retention and forensic erasure are outside this local guarantee. |
| Evaluation leakage | 5 | No production import from evaluation, fixture lookup, or supplied conversation/user-ID check was found. The evaluation directory imports production code. The scripted demo and offline evaluator contain their own explicit mock data. The historical remedy’s vocabulary and boosts support the narrower overfitting finding above. |
| Provider behavior | 5 | Current extraction, adjudication, forgetting and response prompts ran through scripted transports only. Actual model behavior and paid usage remain unverified. |

## Implementation map

- `app/memory/scope.py` shares scope text, slot phrases and compatible measurement dimensions. `retrieval.retrieve` uses the existing batched NumPy dot products, precomputed query vectors/stems, current user and expiry filters, set deduplication and prompt budget. Explicit scopes use similarity ≥ 0.33 and score ≥ 0.45 with a bounded lexical bonus. Unscoped content retains the 0.40 final threshold and semantic/lexical corroboration. Canonical measurement handling remains a separate structural path.
- `reconcile.plan_operations` and `_verify_mutation_target` apply evidence, scope, competing-entity, merge and format checks before embedding. Distinct same-slot projects can coexist through a qualified slot. Changes with unresolved identity are deferred.
- `privacy.check_persistable`, `lexicon_categories` and `sqlite_repo._persistable` apply independent checks to candidate fields and supported repository create/update/commit paths. The v2 rescan uses the same policy. Alternate operation updates refresh or clear stale vectors. Embeddings are computed from accepted content/scope. Source IDs and derived vectors are trusted internal inputs, and there is no embedding-content classifier. WAL still initializes once.
- `forgetting.resolve` retains conversation siblings in the candidate set and limits the resolver’s authority over them. `extraction.SYSTEM_PROMPT`, `build_messages` and `engine.propose` shorten the extraction prompt and cap prior context at two items × 180 characters. Fresh source and the existing top-12 alias cap remain. `llm.base.structured_call` preserves the invalid-output reason when a repair attempt is unavailable.
- `ui/offline_demo` declares its generic distance unit without an artificial task scope. Retrieval remains local. Dependencies and storage columns are unchanged.

## Offline validation

The baseline ran 134 tests with one LangGraph warning. The development and challenge definitions were committed before production changes at `cce4aec`. Development calibration used MiniLM score probes and real embeddings. The frozen challenge is independently authored and was reserved for the final run. It is not the company's hidden evaluation.

The two corrective retrieval tests retain their original outcome assertions and use MiniLM with declared scopes. The earlier hash-only fixtures could not represent paraphrases with no shared words. The existing forget test now declares the dependent artifact's task scope. The direct test for the removed domain vocabulary was replaced with a measurement boundary test. Legacy rows without scope are measured separately through frozen historical snapshots. The supplied conversations and benchmark logic were untouched.

| Check | Baseline | Corrective pass |
|---|---|---|
| Full offline suite | 134 passed, 1 warning | 171 passed, 1 existing warning. Includes 134 legacy/updated-contract tests, 21 development cases, 12 challenge cases, and 4 new write-boundary cases. |
| Generalization development | 5/21 | 21/21. |
| Frozen challenge | 3/12 in a reporting-only baseline run after the final corrective run | 12/12 in the first final run. No cases were used to tune this implementation. |
| Development benign privacy false positives | 6/6 in development and 4/4 on the challenge | 0/6 in development and 0/4 on the frozen challenge. |
| Development sensitive false negatives | 4/8 in development and 3/4 on the challenge | 0/8 in development and 0/4 on the frozen challenge. Separate exercises found no test marker in SQLite or checkpoints, including a model that disguised a passphrase as a color preference. |
| Guarded writes and scope mutations | Wrong-scoped update and same-slot wrong-project overwrite reproduced | Both counterexamples were contained. A correct scope update and a separate communication preference reversal were accepted. Provenance-shaped UUIDs were preserved and nested sensitive data was rejected on both create and update. |
| Streamlit import / browser | Prior report | Import passed. Chromium offline smoke learned preferences, opened a new thread, used kilometres, updated a city, inspected a trace and forgot all memories. |
| External LLM API calls | Historical 85-call report | Zero |

### Supplied replay and corrective controls

- **Historical-row MiniLM comparison.** Re-seeded the prior-conversation memory snapshots from the saved Gemini report. This deliberately uses the same legacy rows without scope metadata on each revision. Expected positive hits dropped from **6/7 to 4/7**. Both passed **4/4 negative** checks. The two lost hits concerned the user's business and a creative project. Both originally depended on named-domain promotions. A Spanish standing note missed on both. The snapshot export omits structured category and scope, so this reconstruction treated the note as a fact. Legacy unscoped context remains a quality limitation.
- **Scripted targeted replay.** The original targeted annotation checks were unchanged. Both revisions passed the four contextual retrieval positives and the targeted negative. The corrective pass improved hard checks from **12/14 to 13/14** because the linked artifact's scope reaches the forgetting resolver and passes the backend link check. Both runs retained **5/6 required items**. The scripted provider omitted a durable diet proposal from a one-off meal request. The annotated dietary retention check therefore remains unsatisfied. None of these scripted results establish how Gemini will extract scopes or infer enduring preferences.
- **Supplied chronology control.** Both revisions replayed all **30 conversations and 61 user turns**, with **45 scripted extractions**, no errors and no stored memories. Both passed **18/18 exclusions** and **0/13 required retentions** under deliberately empty extraction. This checks routing and replay only. The historical snapshot run above exercises supplied retrieval with stored candidates.
- **Exact new-scope probes.** With cached MiniLM, the development and challenge queries selected all **4/4** annotated contextual memories and no other scoped records across the four positive and three contextual negative probes. This gives scoped precision and recall of **4/4** on these labelled probes. The explicit formatting override worked **1/1** at selection and the different account retrieved **0** notes. Answer adherence beyond the scripted response remains unverified.
- **Mutation and forgetting.** The two wrong-update development probes left their target records intact, and the valid update was accepted. Same-thread and cross-thread deletion, expiry, stale replay, and user isolation passed. Linked artifacts were removed and independent facts remained. A separate misleading group proposal covering an independent project required clarification, retaining both records. The same frozen challenge also reproduced an unrelated deletion on the baseline when the resolver selected a sibling. The corrective run retained the sibling.

The unchanged [Gemini report](eval_all_20261209T053941.md) tested `c754288`, before this work and before the original corrective pass. It records 12/13 retained musts, 16/18 must-not checks, 5/7 positive and 4/4 negative retrieval checks, 22/25 synthetic scenarios, and zero policy-pattern hits in final memory. These are historical measurements. The isolated historical latency report tested `c54db7e`, whose production code matches the corrective baseline. The 119.8/145.2/151.7 ms chat p95, 245.3 ms chat p99 at 200 and 18.25 s cold load agree with its saved JSON.

The raw before/after control results are saved with per-check evidence. [Baseline replay](generalization_replay_baseline.json) · [Corrective replay](generalization_replay_corrective.json)

## Isolated performance

Each cell gives p50 / p95 / p99 in milliseconds. The two revisions were run with cached MiniLM on the same host and benchmark code, without concurrent pytest or browser smoke. The first fresh baseline preceded implementation, and the late baseline ran between the two corrective repeats.

| Revision and run | Memories | Warm retrieval | Chat memory overhead |
|---|---:|---:|---:|
| Baseline 1 | 10 | 20.6 / 26.6 / 28.7 | 81.5 / 87.2 / 97.0 |
| Baseline 1 | 50 | 29.4 / 34.9 / 39.8 | 172.3 / 187.4 / 262.4 |
| Baseline 1 | 200 | 125.5 / 138.1 / 213.8 | 249.2 / 260.9 / 271.2 |
| Baseline 2 | 10 | 43.6 / 48.7 / 53.1 | 155.5 / 165.3 / 189.8 |
| Baseline 2 | 50 | 61.2 / 67.2 / 72.5 | 177.3 / 187.9 / 192.0 |
| Baseline 2 | 200 | 131.7 / 146.5 / 152.4 | 252.6 / 264.2 / 280.9 |
| Corrective 1 | 10 | 47.6 / 73.3 / 88.1 | 154.6 / 171.0 / 184.6 |
| Corrective 1 | 50 | 61.4 / 71.2 / 78.6 | 172.4 / 181.5 / 185.0 |
| Corrective 1 | 200 | 131.8 / 144.0 / 153.2 | 250.3 / 264.0 / 273.5 |
| Corrective 2 | 10 | 43.4 / 47.8 / 50.5 | 154.0 / 179.0 / 189.1 |
| Corrective 2 | 50 | 61.2 / 69.4 / 74.5 | 173.9 / 183.6 / 192.7 |
| Corrective 2 | 200 | 130.9 / 141.0 / 157.9 | 251.5 / 270.3 / 281.4 |

Cached-model cold process initialization took **21.23 / 32.95 s** for the two baseline runs and **32.50 / 31.95 s** for the two corrective runs. Wide variance at 10 memories makes the late baseline the useful local comparison. The worst corrective chat p95 was **270.3 ms**. The corrective background reconcile stage took about **3.6 ms p95** with the new validation and per-batch duplicate index, compared with **0.17–0.18 ms**. The full background pipeline p95 was about **153–154 ms**, with baseline runs spanning **155–229 ms**. These results gave no reason to change connection management.

The first corrective result records a tracked edit in the offline replay runner. Production and benchmark code were committed. The clean second result includes the runner-only commit `c1a2cde`. [Baseline 1](generalization_benchmark_baseline_1.json) · [Baseline 2](generalization_benchmark_baseline_2.json) · [Corrective 1](generalization_benchmark_corrective_1.json) · [Corrective 2](generalization_benchmark_corrective_2.json)

The benchmark uses 100 warm retrieval samples and 40 chat samples per memory count, a scripted response and a paused background worker. These samples measure local synchronous memory overhead and queueing. They leave endpoint/provider latency, synchronous explicit remember, live resolver latency, load at one million users, and first-request model startup unmeasured.

## Paid cost projection

Gemini 3.5 Flash-Lite standard list prices are $0.30 per million input tokens and $2.50 per million output tokens, including thinking. Historical usage was 48,851 input and 9,150 output tokens across 84 extractions, plus one forget resolver at 171 in and 11 out. The dataset had 45 extraction calls on 61 user turns. Its approximately 26% non-call rate mixes command routing, privacy/guest controls and acknowledgements. It does not isolate acknowledgement precision or establish a production skip rate. The acknowledgement predicate matched 8 of the 61 supplied turns. On a separate 12-message spot check, it found 4/6 plain acknowledgements and skipped 0/6 substantive turns. The two misses were unfamiliar-language acknowledgements. The skip rule is unchanged. [Google pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite)

On all 61 original user messages, replaying the old and new extraction prompt construction against the same preceding stored snapshots gave mean message-body lengths of 3,282 and 1,995 characters. The system prompt fell from 2,764 to 1,573 characters. This is a local text-size comparison. Provider formatting, context trimming, output and thinking tokens are unmeasured. Prompt compaction keeps output limits unchanged so legitimate multi-fact turns can still fit.

Monthly incremental cost = `0.30 × (extraction input + memory notes + resolver/adjudication input)/1e6 + 2.50 × (extraction output + resolver/adjudication output)/1e6`. Inputs assume 582 tokens/extraction historically, 436 as an illustrative 25% input saving, 109 output tokens/extraction, 60 replies and one resolver (171/11). The table’s conservative operation mix also includes one adjudication at an assumed 300/80 tokens. Base reply tokens, retries, storage, compute, and any operational overhead at one million users are separate.

| Extractions/month | Notes per reply | Historical-length projection | 25% input-saving projection |
|---:|---:|---:|---:|
| 44 | 60 | $0.02111 | $0.01919 |
| 52 | 60 | $0.02468 | $0.02241 |
| 52 | 350 | $0.02990 | $0.02763 |

The previously quoted $0.0207–$0.0295 follows from extraction plus notes alone. The table adds about $0.00037 for the resolver and adjudication. At 60 replies with 60 note tokens and no token savings, the same assumptions require about 41 extractions or fewer to fit $0.02.

The optimistic scenario falls below $0.02 in the projection. The wider workload still exceeds it. The target remains unverified on paid production usage.

## Next live evaluation, pending authorization

Run the four unchanged targeted scenarios and a separately frozen subset of unfamiliar multi-turn scope conflicts, reversible preferences, near-neighbor negatives, multilingual synthetic disclosures, colliding entities, and linked versus independent forgetting. Keep the current challenge fixed. Freeze the live plan, synthetic values, and expected checks before the first request. Use chronological replay with provider response calls on explicit-override probes so instruction adherence can be scored. Record exact SHA, model and stage usage, capture sanitized reasons, and distinguish omissions, policy blocks, and genuinely invalid provider outputs.

Proposed single-run ceilings are 44 requests, 55,000 input tokens and 12,000 output tokens, including thinking. Pace starts at least 5 seconds apart with no transport or schema retries. Reserve each next request against the remaining budget, stop on rate limit or exhaustion, and report incomplete cases as incomplete. Maximum text list-price cost under those caps is **$0.0465**. Use synthetic data only and compare retention, precision/recall, unwanted persistence, override behavior, mutation safety and deletion against the offline controls.

## Revision and handoff

Branch `codex/harmony-generalization`, baseline `8e6d6d4`, frozen test definitions `cce4aec`, implementation `4b2f47a`. The implementation and offline tooling span 16 files (+945/-402) from the baseline through the runner commit. The offline runner and validation reports are separate commits. No push or merge was performed. Existing session files remain intact. The active Codex rollout continues to append until this chat completes and must be exported in full for submission.
