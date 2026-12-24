# Methodology

The project uses fixed local datasets: 30 questions in `data/search.jsonl`, 30 distinct questions in `data/heldout.jsonl`, and a 7-question screening subset in `data/search_7.jsonl`. The data validator checks record shape, counts, duplicates, and search/held-out overlap.

The clean datasets are reproducible subsets built from explicit dataset/question IDs in `data/clean_exclusions.json`. Incorrectness by itself is not a removal rule. `src/clean_experiment.py` uses cached baseline predictions as an identity mock so stage order and rejection behavior can be verified without a network call; these replays do not measure a candidate prompt.

For every candidate, the screening stage must produce seven unique, complete, error-free results and score exactly 7/7. Any score below 7/7 rejects the candidate without a search run. A screening API error, missing prediction, duplicate ID, or incomplete result set marks the round `INTERRUPTED`, not rejected.

After screening, the search stage requires 30 complete, unique, error-free results and at least 29 correct (strictly above the 28/30 baseline). Only then does held-out evaluation run; it requires 30 complete, unique, error-free results and at least 29 correct. No average-score substitution or incomplete-run denominator is used. Promotion copies the candidate to the active path only after every gate passes.

Diagnosis is restricted to observed search or screening failures and asks for evidence-backed categories. Revision proposes one instruction based on those diagnoses, rejects empty or duplicate instructions, and writes only the candidate file. Offline tests mock all model responses; they do not consume API quota. API-backed evaluation is a separate, explicit operation.

## MMLU-Pro Math evaluation

MMLU-Pro Math is a separate multiple-choice task and is stored under `data/mmlu_pro_math/`. Its downloader selects 100 search and 100 held-out questions from the upstream `TIGER-Lab/MMLU-Pro` test split, restricted to category `math`, with seed 42. A seven-question screening subset is taken from the beginning of the selected search set. Stable source IDs are recorded in the dataset manifest and checked for duplicates and cross-split overlap.

The runner selects its answer parser from each record's `task_type`. GSM8K remains numeric; MMLU-Pro answers are normalized to option labels A-J and the options are included in the model prompt. MMLU-Pro baselines and experiment artifacts are stored separately under `logs/mmlu_pro_math/`. The experiment entry point reuses the existing screening, search, held-out, and promotion gates, with the screening count configurable. Dataset download/validation do not call the model API; the explicit `baseline` and `experiment` commands do.

The upstream dataset revision is not pinned in this phase. Keep the generated JSONL files and manifest together as the snapshot for an experiment; pinning an upstream revision is a future reproducibility improvement.
