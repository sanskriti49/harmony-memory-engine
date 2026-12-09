# Evaluation reports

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
| `eval_all_20261209T053941.*` | `c754288` | **Full Gemini `gemini-3.5-flash-lite` evaluation (`--part all`)**: 85/135 calls, 0 errors/retries, 49,022 in / 9,161 out tokens. Dataset `must` 12/13, `must_not` 16/18, retrieval 5/7 & 4/4, synthetic 22/25, 0 sensitive/cross-user leaks. |
