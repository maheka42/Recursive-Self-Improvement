## Summary

Describe the change and its scope.

## Verification

- [ ] `python -m pytest tests/test_offline.py -q`
- [ ] `python -m pytest -q`
- [ ] No live model API calls were made

## RSI and data integrity

- [ ] Model weights remain unchanged
- [ ] Search, validation, and final-test remain isolated
- [ ] Existing datasets and historical logs are preserved
- [ ] Any new snapshot has hashes, source IDs, and a documented seed
- [ ] Benchmark claims use complete, valid, comparable results only

## Compatibility or migration notes

Describe CLI, report schema, data layout, and resume changes.
