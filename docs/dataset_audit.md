# Clean Dataset Audit

The original `data/search.jsonl` and `data/heldout.jsonl` are preserved as supplied. Clean datasets are derived by explicit source question IDs listed in `data/clean_exclusions.json`; an incorrect model prediction alone is never an exclusion criterion.

Pre-generation SHA-256 fingerprints were `search.jsonl`: `4f448a2a2d0dbc7608bd50882d09db737ac6e86535d3ced5306b130023861641`; `heldout.jsonl`: `cb3b9ef905bd038ffe1340c87c21c286477bfb56bd1945f82844a29f1d48d8d2`.

| Source | Original | Included clean | Excluded |
| --- | ---: | ---: | ---: |
| Search | 30 | 28 | 2 |
| Held-out | 30 | 29 | 1 |

## Exclusions

- Search Q7, Joseph's investment: excluded because the prompt omits compounding frequency and deposit timing. The reference solution's 3982 depends on annual batching; another conventional monthly-compound interpretation differs. Baseline: expected 3982, predicted 3865.09. No API error is recorded, but the original baseline response text is absent, so parser behavior cannot be conclusively checked.
- Search Q16, Fern's shoes: excluded because “five pairs ... for two-thirds of the price” may mean a per-pair price or a total-set price. The reference solution selects the per-pair interpretation. Baseline: expected 260, predicted 100. No API error is recorded; original baseline response text is absent.
- Held-out Q25, cows and stalls: excluded because the prompt says ten stalls initially have cows but distributes new cows among twenty stalls. The reference solution divides 40 by ten despite the stated twenty; an existing alternate response divides by twenty and obtains 176 for eight initially populated stalls, rather than the reference 192. No API error is recorded; original baseline response text is absent.

No saved original-baseline failure has an API error recorded. The baseline records do not contain raw response text, so answer-extraction causes cannot be positively assigned for those rows. This audit therefore classifies only evidence-supported ambiguity and expected-answer concerns, not unverified model or parser faults.

The clean screening file contains the first seven included search questions in source order. The clean search/held-out intersection is checked by normalized question text and is empty.

## Baseline Limit

The original saved baseline rows are filtered to form a clean baseline replay; no new model inference is performed. Search is 28/28 and held-out is 29/29 after these exclusions. These are replayed historical answers, not a fresh evaluation. The clean search baseline is already 100%, so a strict improvement is impossible on this subset. Clean-subset results must not be reported as gains on the original 30-question benchmark.

## Separate MMLU-Pro Math dataset

Phase 1 adds a distinct MMLU-Pro Math pipeline. It writes to `data/mmlu_pro_math/` and does not modify the original GSM8K search, held-out, clean, or screening files. The selected MMLU-Pro source IDs, split seed, and counts are recorded in `dataset_manifest.json`. See [mmlu_pro_math.md](mmlu_pro_math.md) for the source and validation rules.
