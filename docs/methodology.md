# Methodology

This repository contains two related but distinct evaluation tracks: the historical GSM8K harness workflow and the newer MMLU-Pro Math/Physics harness experiment. Their datasets, parsers, logs, and claims must not be mixed.

## Frozen-model RSI

The model weights remain unchanged. Candidate improvements are limited to harness instructions, tools, workflow, and (for SIM runs) experiment memory. A run records its model, starting harness, dataset snapshot, split identities, and experiment/run identifiers.

Search data may be used to diagnose failures and propose candidate edits. Validation compares baseline and candidate on the same fixed questions. Acceptance uses the configurable net-fix rule:

`fixed - broke >= RSI_ACCEPTANCE_THRESHOLD`

where fixed counts wrong-to-right transitions and broke counts right-to-wrong transitions. The default threshold is 6. An incomplete, duplicated, invalid, or API-error validation result is inconclusive and cannot be accepted.

Final-test data is evaluated only after candidate decisions. It must never enter prompt generation, SIM memory, candidate ranking, or acceptance logic. SIM and no-SIM variants start from the same harness and use the same dataset and model settings within a comparison.

## Historical GSM8K workflow

The original fixed GSM8K datasets contain 30 search questions, 30 held-out questions, and a seven-question screening subset. The validator checks record shape, counts, duplicates, and search/held-out overlap.

The clean datasets are reproducible subsets built from explicit source question IDs in `data/clean_exclusions.json`. Incorrectness alone is not a removal criterion. `src/clean_experiment.py` replays cached baseline predictions through the staged gates as an identity mock; it does not call a model or measure candidate-prompt performance.

The historical gate requires a complete 7/7 screening result, then at least 29/30 search and 29/30 held-out. Incomplete output or API errors interrupt the round rather than being treated as ordinary wrong answers. These historical thresholds are separate from the MMLU-Pro validation net-fix threshold.

## MMLU-Pro Math and Physics

The MMLU-Pro track uses the upstream `TIGER-Lab/MMLU-Pro` test split and selects 100 questions per split for each category: Math and Physics. The three disjoint splits are search, validation, and final_test. A seven-question screening subset is selected from the beginning of search. Selection uses a fixed seed (42), stable source IDs, and a manifest with per-split SHA-256 hashes.

The runner uses multiple-choice parsing for MMLU-Pro and retains numeric parsing for GSM8K. Search failures may inform one proposed instruction. Baseline and candidate validation rows are matched by question ID before computing fixed/broke counts. A missing prediction, invalid response, API error, duplicate ID, or unexpected ID makes validation inconclusive.

The SIM variant can retrieve relevant accepted and rejected prior edit records from its experiment-scoped memory. The no-SIM variant receives no such memory. Memory is isolated by experiment, dataset, and variant. Final-test outputs are written after selection and are not fed back into the experiment.

Dataset download and validation do not call the model API. The explicit demo and full experiment commands do call the configured provider and can consume quota.

## Reproducibility and reporting

Retain the dataset JSONL files and their manifest together. Do not overwrite snapshots or experiment artifacts. A run is benchmark evidence only when it completes with full, matching evaluation coverage and the same comparison conditions for baseline and candidate. Offline tests validate software behavior with mocked responses; they are not benchmark measurements.
