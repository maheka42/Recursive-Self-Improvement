# Methodology

The project uses fixed local datasets: 30 questions in `data/search.jsonl`, 30 distinct questions in `data/heldout.jsonl`, and a 7-question screening subset in `data/search_7.jsonl`. The data validator checks record shape, counts, duplicates, and search/held-out overlap.

The clean datasets are reproducible subsets built from explicit dataset/question IDs in `data/clean_exclusions.json`. Incorrectness by itself is not a removal rule. `src/clean_experiment.py` uses cached baseline predictions as an identity mock so stage order and rejection behavior can be verified without a network call; these replays do not measure a candidate prompt.

For every candidate, the screening stage must produce seven unique, complete, error-free results and score exactly 7/7. Any score below 7/7 rejects the candidate without a search run. A screening API error, missing prediction, duplicate ID, or incomplete result set marks the round `INTERRUPTED`, not rejected.

After screening, the search stage requires 30 complete, unique, error-free results and at least 29 correct (strictly above the 28/30 baseline). Only then does held-out evaluation run; it requires 30 complete, unique, error-free results and at least 29 correct. No average-score substitution or incomplete-run denominator is used. Promotion copies the candidate to the active path only after every gate passes.

Diagnosis is restricted to observed search or screening failures and asks for evidence-backed categories. Revision proposes one instruction based on those diagnoses, rejects empty or duplicate instructions, and writes only the candidate file. Offline tests mock all model responses; they do not consume API quota. API-backed evaluation is a separate, explicit operation.