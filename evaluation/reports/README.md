# Evaluation reports

- [Generalization corrective pass](generalization_corrective_pass.md) includes the independent suites, A/B offline replay controls, isolated latency repeats and paid-cost projection. The provider reports below reflect their original revisions.

Reports are preserved as generated. The first three runs below predate the corrective work and did not record exact Git SHAs.

| file | model | code state | validity |
|---|---|---|---|
| `eval_synthetic_20261208T183526.*` | gpt-oss-120b | before the retrieval-domain / injection-screen / atomicity fixes | valid (1 provider failure) |
| `eval_all_20261208T184221.*` | gpt-oss-20b | same pre-fix code (process started before the fixes) | valid (2 provider failures) |
| `eval_synthetic_20261208T184019.*` | gpt-oss-120b | after the fixes | **invalid as a quality measurement**: Groq's free-tier daily token cap (200K TPD) for gpt-oss-120b was exhausted mid-run, 30 extraction calls failed with `provider_unavailable`, so most scenarios had no memories to check. Kept, not hidden. |

A post-fix run on qwen/qwen3.8-27b was started and stopped before it wrote a report (free-tier daily quota); no partial results exist.

| Corrective run | Revision | Interpretation |
|---|---|---|
| `eval_latency_20261209T044952.*` | `6a8c29d` | Offline baseline for the corrective build, before storage optimization. |
| `eval_latency_20261209T045541.*` | `cc25de4` with staged session contents | Offline after moving policy checks to writes. |
| `eval_pilot_20261209T045452.*` | `8eb60dd` | Approved Groq 20B pilot, incomplete. Three extraction HTTP 400 responses. Output budget stopped the run before 120B. |
| `eval_latency_20261209T050042.*` | `25192f5` | Offline after packing embeddings in SQLite. Full local warm chat overhead p95 was 175 ms at 200 memories. |
| `eval_all_20261209T053941.*` | `c754288` | **Full Gemini `gemini-3.5-flash-lite` evaluation (`--part all`)**: 85/135 calls, 0 errors/retries, 49,022 in / 9,161 out tokens. Dataset `must` 12/13, `must_not` 16/18, retrieval 5/7 & 4/4, synthetic 22/25, 0 sensitive/cross-user leaks. Latency (`90.0 / 503.7 / 886.3 ms` p95 at `n=10/50/200`) suffered CPU contention from concurrent browser verification. |
| `eval_latency_20261209T054635.*` | `eff00fd` | Isolated offline latency baseline (`HF_HUB_OFFLINE=1`, no concurrent workloads): chat overhead p95 = `104.1 / 113.1 / 194.1 ms` at `n=10/50/200`. |
| `eval_latency_20261209T060451.*` | `e40646f` | Isolated offline latency after semantic guards/intents (`5a1ed71`) before retrieval optimization: chat overhead p95 = `634.3 / 206.0 / 307.9 ms` (`>300 ms` at `n=10` and `n=200` due to uncompiled per-row regexes and unbatched vector checks). |
| `eval_latency_20261209T061336.*` | `c54db7e` | Isolated offline latency after precompiling applicability regexes, hoisting query context/stems, and batching NumPy dot products: chat overhead p95 = `119.8 / 145.2 / 151.7 ms` (`n=10/50/200`; `n=200` p99 = `245.3 ms`). |
| `eval_live_generalization_20261209T073520.json` | `3a4492b` | **Halted live Gemini `gemini-3.5-flash-lite` run (`live_generalization_eval`)**: attempt #1 failed with HTTP 503 (`UNAVAILABLE - This model is currently experiencing high demand`). Zero retries, zero fallbacks, `$0.00` actual spend; all 9 scenarios marked incomplete (`0/9`). |
| `eval_live_generalization_20261209T074435.json` | `58926ee` | **Model-selected live Gemini run (`gemini-3.5-flash-lite`)**: probe passed (`1/1` structured, `30` in / `82` out), scenario `multi_project_target_guard` completed (`0/1` pass: `"billing"` invalidated via `"finished"`, `project.personal` emitted `applies_when="always"`), then call #4 halted on HTTP 503 (`UNAVAILABLE`); scenarios 2–9 incomplete (`0/9` total). Actual committed spend `$0.001143` (`793` in / `362` out settled; `3,794` / `1,562` / `$0.005043` cumulative accounted across `4/44` requests). |
| `eval_live_generalization_gemini_3_1_flash_lite_20261209T080736.json` | `fd66b26` | **Authorized run #1 (`gemini-3.1-flash-lite`, `\$0.25/\$1.50`)**: `multi_project_target_guard` completed (`0/1` pass: `"billing"` invalidated via `"finished"`, `project.personal.gardening_tracker` emitted `applies_when="always"` -> `has_aux_embedding=false`), then call #3 timed out (`>30s`). `770` in / `331` out (`\$0.000689` settled); `8/9` incomplete. |
| `eval_live_generalization_gemini_2_5_flash_lite_20261209T080736.json` | `fd66b26` | **Fallback #1 (`gemini-2.5-flash-lite`, `\$0.10/\$0.40`)**: HTTP 404 (`no longer available to new users`), `0/9` completed. |
| `eval_live_generalization_gemini_2_5_flash_20261209T080736.json` | `fd66b26` | **Fallback #2 (`gemini-2.5-flash`, `\$0.30/\$2.50`)**: HTTP 404 (`no longer available to new users`), `0/9` completed. |
| `eval_live_generalization_gemini_3_8_flash_20261209T080736.json` | `fd66b26` | **Fallback #3 (`gemini-3.8-flash`, `\$0.75/\$3.75`)**: HTTP 503 (`UNAVAILABLE`), `0/9` completed. |
| `eval_live_generalization_gemini_3_6_flash_20261209T080736.json` | `fd66b26` | **Fallback #4 (`gemini-3.6-flash`, `\$1.50/\$7.50` conservative)**: `3/3` calls OK (`1,137` in / `768` out = `\$0.007465`), then halted safely on `cost_budget` (`\$0.040735` FIFO-mismatched accounted exposure vs `\$0.0465` cap across `9/44` cumulative requests). **Reconstructed exact-ID accounting across `20261209T080736`**: true settled cost `\$0.008155` (`\$0.000689` on `3.1-flash-lite` + `\$0.007465` on `3.6-flash`), true unsettled exposure `\$0.013943` (`4` failed calls), true total exposure `\$0.022098` (`< \$0.0465`, preserved JSON untouched). |
| `eval_latency_20261209T082750.*` | `7afe8f9` | Isolated offline latency after scope validation, completion-update repair, and exact-ID budget accounting (`HF_HUB_OFFLINE=1`): warm retrieval p95 = `22.7 / 36.4 / 64.3 ms`, warm chat overhead p95 = `103.2 / 95.0 / 134.3 ms` (`p99 = 138.5 ms` at `n=200`; cold MiniLM = `14,851.9 ms`). |
