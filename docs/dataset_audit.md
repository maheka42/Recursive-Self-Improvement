# Dataset Audit

## Historical GSM8K data

The original `data/search.jsonl` and `data/heldout.jsonl` are preserved. Clean datasets are derived by explicit source question IDs listed in `data/clean_exclusions.json`; an incorrect model prediction alone is never an exclusion criterion.

Pre-generation SHA-256 fingerprints were:

- `search.jsonl`: `4f448a2a2d0dbc7608bd50882d09db737ac6e86535d3ced5306b130023861641`
- `heldout.jsonl`: `cb3b9ef905bd038ffe1340c87c21c286477bfb56bd1945f82844a29f1d48d8d2`

| Source | Original | Included clean | Excluded |
| --- | ---: | ---: | ---: |
| Search | 30 | 28 | 2 |
| Held-out | 30 | 29 | 1 |

Exclusions are documented below.

- Search Q7, Joseph's investment: excluded because the prompt omits compounding frequency and deposit timing. The reference solution's 3982 depends on annual batching; another conventional monthly-compound interpretation differs. Baseline: expected 3982, predicted 3865.09. No API error is recorded, but the original baseline response text is absent, so parser behavior cannot be conclusively checked.
- Search Q16, Fern's shoes: excluded because “five pairs ... for two-thirds of the price” may mean a per-pair price or a total-set price. The reference solution selects the per-pair interpretation. Baseline: expected 260, predicted 100. No API error is recorded; original baseline response text is absent.
- Held-out Q25, cows and stalls: excluded because the prompt says ten stalls initially have cows but distributes new cows among twenty stalls. The reference solution divides 40 by ten despite the stated twenty; an existing alternate response divides by twenty and obtains 176 for eight initially populated stalls, rather than the reference 192. No API error is recorded; original baseline response text is absent.

The original saved baseline rows are filtered to form a clean baseline replay; no new model inference is performed. Search is 28/28 and held-out is 29/29 after these exclusions. These are replayed historical answers, not a fresh evaluation. Clean-subset results must not be reported as gains on the original 30-question benchmark.

## MMLU-Pro Math and Physics

MMLU-Pro is a separate multiple-choice track and does not modify the GSM8K files.

Each category has 100 search, 100 validation, and 100 final-test questions selected with seed 42. The splits are disjoint by stable source ID. Each checked-in category has a v2 manifest containing ordered source IDs and SHA-256 hashes for all three JSONL files.

The first Math-only phase left `data/mmlu_pro_math/heldout.jsonl`, which is byte-identical to `validation.jsonl`. It is a legacy duplicate and is not an independent fourth split. The current controller uses `search.jsonl`, `validation.jsonl`, and `final_test.jsonl`.

The checked-in v2 manifests verify the local dataset bytes but mark the original upstream revision as unknown. New downloads resolve and record an immutable Hugging Face commit SHA. See [MMLU-Pro methodology](mmlu_pro_math.md) for commands and validation details.
