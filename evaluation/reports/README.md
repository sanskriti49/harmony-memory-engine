# Evaluation reports

Every file here is the unedited output of `python -m evaluation.run_eval` against a real provider.
Read them in order; they were produced while fixes were being made.

| file | model | code state | validity |
|---|---|---|---|
| `eval_synthetic_20261208T183526.*` | gpt-oss-120b | before the retrieval-domain / injection-screen / atomicity fixes | valid (1 provider failure) |
| `eval_all_20261208T184221.*` | gpt-oss-20b | same pre-fix code (process started before the fixes) | valid (2 provider failures) |
| `eval_synthetic_20261208T184019.*` | gpt-oss-120b | after the fixes | **invalid as a quality measurement**: Groq's free-tier daily token cap (200K TPD) for gpt-oss-120b was exhausted mid-run, 30 extraction calls failed with `provider_unavailable`, so most scenarios had no memories to check. Kept, not hidden. |

A post-fix run on qwen/qwen3.8-27b was started and stopped before it wrote a report (free-tier daily quota); no partial results exist.
