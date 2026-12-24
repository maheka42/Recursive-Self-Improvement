# MMLU-Pro Math Dataset

Phase 1 adds a separate MMLU-Pro Math evaluation dataset. It does not replace or rewrite GSM8K.

## Source and selection

- Hugging Face dataset: `TIGER-Lab/MMLU-Pro`
- Source split: `test`
- Category: `math`
- Selection seed: `42`
- Search: 100 questions
- Held-out: 100 different questions
- Screening: first 7 rows of the selected search split

The downloader samples 200 unique Math-category questions using a fixed seed and writes the selected source IDs to `data/mmlu_pro_math/dataset_manifest.json`. Stable source IDs are derived from the category and normalized question text. Search and held-out source IDs must not overlap.

The downloader requires the optional Hugging Face `datasets` package. Install it with `python -m pip install datasets`.

## Files

- `data/mmlu_pro_math/search.jsonl`
- `data/mmlu_pro_math/heldout.jsonl`
- `data/mmlu_pro_math/screening.jsonl`
- `data/mmlu_pro_math/dataset_manifest.json`

Each row stores the question, options, correct answer letter, category, task type, source split, and stable source ID.

## Evaluation behavior

MMLU-Pro rows use `task_type: multiple_choice`. The runner formats the options into the user prompt and extracts one option label (A-J). GSM8K remains the default numeric task and retains its existing numeric parser.

Dataset preparation and validation are offline after the dataset is downloaded by Hugging Face. Model evaluation is a separate API-backed operation and is not run by the downloader or validator.

## Reproducibility caveat

The source dataset's `test` split can change if its upstream revision changes. The manifest records selected IDs and the seed; retain the downloaded JSONL files and manifest as the authoritative snapshot used for an experiment. For long-term exact reproduction, pin the Hugging Face dataset revision in a future dataset-refresh change.
