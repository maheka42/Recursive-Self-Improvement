# MMLU-Pro Math and Physics Evaluation

The MMLU-Pro pipeline is a separate multiple-choice evaluation track. It does not replace or rewrite the historical GSM8K datasets.

## Source and selection

- Upstream dataset: `TIGER-Lab/MMLU-Pro`
- Source split: `test`
- Categories: `math` and `physics`
- Selection seed: `42`
- Per category: 100 search, 100 validation, and 100 final-test questions
- Screening: first 7 rows of the selected search split

The downloader samples unique questions independently for each category and split. Stable source IDs are derived from category and normalized question text. Each new category manifest records the ordered IDs, seed, counts, SHA-256 hash for each split, and the immutable Hugging Face commit SHA used for the download. The downloader resolves a requested branch/tag (or the current default) to a commit SHA before loading the dataset. Use `--revision <commit-or-tag>` to request a specific source revision.

The validator checks record shape, category, option bounds, answer bounds, uniqueness, cross-split non-overlap, manifest IDs, and file hashes. The checked-in legacy snapshots have verified local file hashes in `dataset_manifest.v2.json`, but their original upstream revision is unknown; they are not claimed to be fully reproducible from the source repository.

## Files

For each category directory (`data/mmlu_pro_math/` and `data/mmlu_pro_physics/`):

- `search.jsonl`
- `validation.jsonl`
- `final_test.jsonl`
- `screening.jsonl`
- `dataset_manifest.json`

The Math directory also retains an earlier `heldout.jsonl` file from the first Math-only phase. In the current checked-in snapshot it is byte-identical to `validation.jsonl`; it is a legacy duplicate, not a fourth independent split. The current experiment controller reads `validation.jsonl` and `final_test.jsonl`. Do not count the legacy alias as additional evaluation data.

## Evaluation behavior

MMLU-Pro rows use `task_type: multiple_choice`. The runner includes options in the prompt and extracts one answer label (A-J). GSM8K remains the numeric task and retains its numeric parser.

The MMLU-Pro experiment controller evaluates Math and Physics separately. Within each category it compares SIM and no-SIM variants from the same starting harness. Search failures can inform proposed edits; complete validation determines acceptance. Final-test evaluation occurs only after a variant has selected its harness.

## Commands

Dataset download and validation do not call the model API:

```powershell
python -m src.download_mmlu_pro --output-dir data/snapshots/mmlu_pro_YYYY-MM-DD
python -m src.validate_mmlu_pro --math-dir data/snapshots/mmlu_pro_YYYY-MM-DD/mmlu_pro_math --physics-dir data/snapshots/mmlu_pro_YYYY-MM-DD/mmlu_pro_physics
```

The downloader requires the Hugging Face `datasets` package. Model evaluation is separate and uses Cloudflare Workers AI; demo/full commands consume API quota. Run them only after explicit approval.

## Reproducibility caveat

The upstream dataset's test split may change. Keep the downloaded JSONL files and manifest together as the authoritative snapshot. The manifest records selected IDs and file hashes, but the upstream dataset revision is not yet pinned. Pinning that revision is a future reproducibility improvement.
