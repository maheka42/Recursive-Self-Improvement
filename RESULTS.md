# Results and Verification Status

## Software verification

The repository's GitHub Actions workflow runs the complete offline test suite on Python 3.10, 3.11, and 3.12. These tests use mocked model/provider responses and do not consume Cloudflare API quota. Check the [Actions page](https://github.com/maheka42/Recursive-Self-Improvement/actions/workflows/tests.yml) for the result associated with the exact commit being reviewed.

Offline test success demonstrates software behavior under deterministic mocks. It is not a benchmark score and does not establish that live provider calls will succeed.

## Historical GSM8K records

Historical GSM8K baseline and clean-subset replay artifacts remain under `logs/`. The clean-subset replay uses cached baseline predictions; it is not a fresh model evaluation or a candidate improvement. See [the dataset audit](docs/dataset_audit.md) and [the detailed results report](docs/results.md).

## MMLU-Pro Math and Physics

The repository contains separate 100-question search, validation, and final-test splits for Math and Physics. The checked-in v2 manifests record ordered question IDs and verified SHA-256 hashes for all six split files. The original upstream revision for these legacy snapshots is unknown; the manifests explicitly mark them as unpinned.

New dataset downloads resolve and record an immutable Hugging Face commit SHA.

Earlier MMLU-Pro demo outputs are incomplete and contain invalid responses and API errors. They are retained for debugging, not as completed benchmark results. No completed, comparable MMLU-Pro SIM-versus-no-SIM improvement is currently claimed.

## Benchmark reporting rule

A benchmark claim requires complete question-level coverage, identical baseline/candidate datasets and model settings, a recorded starting harness digest, a validated dataset manifest, and a completed experiment report. Partial demos, API errors, offline mocks, cached replays, and dataset counts must not be presented as model-performance results.
