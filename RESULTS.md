# Results

## Verification

Offline software tests were run from the project environment with all model calls mocked:

- `python -m pytest tests/test_offline.py -q`: 39 passed, 8 subtests passed.
- `python -m pytest -q`: 49 passed, 14 subtests passed.

These are software regression results, not benchmark results.

## Benchmark status

No benchmark or live model run was performed for this implementation work. No benchmark improvement is claimed. Historical partial experiment records remain in `logs/` as research artifacts and are not evidence of a completed, comparable benchmark.

The existing MMLU-Pro manifests predate required SHA-256 metadata. Validate them only after creating a separate v2 manifest with `python -m src.migrate_mmlu_manifest <snapshot-directory>`; the migration leaves dataset files unchanged. See `README.md` for validation and experiment commands.
