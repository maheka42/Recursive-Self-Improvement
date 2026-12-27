# Architecture

The repository contains two distinct evaluation tracks: the historical GSM8K harness workflow and the newer MMLU-Pro Math/Physics experiment controller. Their data, parsers, thresholds, and reports must not be conflated.

## Shared model and evaluation layer

- `src/model_config.py` provides the Cloudflare Workers AI client and centralizes credentials, model selection, timeouts, and retry behavior.
- `src/runner.py` loads a JSONL dataset and harness, formats task-specific prompts, parses numeric GSM8K answers or A-J multiple-choice answers, and writes question-level result records.
- API errors, incomplete responses, and invalid answer formats are recorded separately. The experiment controller treats incomplete coverage as inconclusive rather than as an ordinary incorrect answer.

## Historical GSM8K track

- `src/experiment_loop.py` runs the original staged screening, search, and held-out gates.
- `src/clean_dataset.py` derives clean subsets from explicit source question IDs in `data/clean_exclusions.json`.
- `src/clean_experiment.py` replays cached baseline predictions through clean gates as an identity mock. It does not call a model or measure candidate-prompt performance.
- `src/runner_q16.py` evaluates the isolated Q16 example against active and candidate prompts.

The original GSM8K data and historical records remain separate from MMLU-Pro.

## MMLU-Pro Math/Physics track

- `src/download_mmlu_pro.py` resolves a Hugging Face dataset revision to an immutable commit SHA, creates a new snapshot directory, and writes independent search, validation, and final-test splits for Math and Physics.
- `src/validate_mmlu_pro.py` checks schema, category, option/answer bounds, split counts, no-overlap, manifest IDs, and SHA-256 hashes.
- `src/mmlu_pro_experiment.py` runs SIM and no-SIM variants from the same starting harness. Search failures may inform edits; complete validation controls acceptance using `fixed - broke >= RSI_ACCEPTANCE_THRESHOLD`.
- SIM memory is isolated by experiment ID and filtered by dataset and SIM variant. Accepted and rejected edits are stored only after complete validation.
- The controller records the model, threshold, starting harness digest, dataset split hashes, manifest digest, and source revision. Resume refuses changed inputs or settings.
- Final-test evaluation runs only after all variant decisions are complete. Final-test data is never used for edit generation, memory, ranking, or acceptance.

## Testing and CI

The test suite mocks model/provider calls. GitHub Actions runs offline tests on Python 3.10, 3.11, and 3.12. It does not consume live API quota and does not establish benchmark performance.
