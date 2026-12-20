# Results

Original-benchmark figures below come from preserved records. Clean baseline figures are replayed from those cached records; no new Groq evaluation was run.

## Recorded Baselines and Candidate

| Dataset | Active baseline | Candidate record | Change |
| --- | ---: | ---: | ---: |
| Search, 30 questions | 28/30 (93.33%) | 28/30 (93.33%) | 0 questions |
| Held-out, 30 questions | 29/30 (96.67%) | 29/30 (96.67%) | 0 questions |

The recorded search candidate figure uses `logs/search_candidate_final.jsonl`, which has 30 rows and 28 correct. The held-out candidate figure uses `logs/heldout_candidate_fixed.jsonl`, which has 30 rows and 29 correct. These logs correspond to the earlier candidate prompt preserved in `logs/round3_harness_candidate.txt`, not the newly regenerated candidate currently in `harness/harness_candidate.txt`. The earlier `search_candidate_fixed.jsonl` is incomplete (one missing prediction), and the earlier raw candidate logs contain zero-correct placeholder/error-shaped records; they are retained as research history and are not used as final accuracy evidence.

The saved `logs/final_experiment_report.json` records zero accepted rounds and no accuracy change. Historical reports are preserved as recorded. The current loop requires 7/7 screening, then at least 29/30 search, then at least 29/30 held-out. These updated gates have not been run against Groq during this change.

## Q16

`experiments/q16_baseline_result.json` records the original harness answering Q16 correctly: expected 260, predicted 260. The candidate has not been evaluated against the live model for Q16. The offline test verifies both prompt files are passed separately to a mocked response returning 260; that is a wiring test, not model-performance evidence.

## Decision

The historical candidate did not improve recorded search or held-out accuracy, so it was not promoted. A new, broader candidate instruction was generated from the response-backed per-item interpretation failure and explicit rate-timing ambiguity in the saved records. This new candidate has not been evaluated. `harness/harness.txt` remains the active prompt; the unevaluated candidate is at `harness/harness_candidate.txt`.

## Clean Experiment

The audited clean datasets contain 28/30 source search questions and 29/30 source held-out questions, with zero overlap. All three incorrectly answered baseline questions were excluded for documented ambiguity or expected-answer concerns, not merely because they were wrong. The cached original-harness replay is 28/28 search and 29/29 held-out. The offline candidate-loop identity mock scores 7/7 screening and 28/28 search, then rejects because it does not strictly exceed the clean-search baseline; held-out candidate evaluation is correctly skipped. No actual candidate prompt evaluation or clean-set model inference was performed, so no clean-subset candidate improvement is claimed.