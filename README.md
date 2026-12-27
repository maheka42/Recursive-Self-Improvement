# Recursive Self-Improvement (RSI) Harness

[![Offline tests](https://github.com/maheka42/Recursive-Self-Improvement/actions/workflows/tests.yml/badge.svg?branch=oss-readiness)](https://github.com/maheka42/Recursive-Self-Improvement/actions/workflows/tests.yml)

An experimental, evaluation-gated framework for improving an LLM harness while keeping model weights frozen. The system can propose changes to prompts, tools, workflow, and (in SIM runs) isolated experiment memory. It does not fine-tune or modify model weights.

Search failures may inform proposed edits. Validation alone decides acceptance using the configurable net-fix rule: `fixed - broke >= RSI_ACCEPTANCE_THRESHOLD` (default 6), where fixed is wrong-to-right and broke is right-to-wrong. Final-test data is evaluated only after decisions and is never used to generate, rank, or accept edits.

**Research status:** this repository contains historical GSM8K records and an MMLU-Pro Math/Physics experiment pipeline. The latest MMLU-Pro demo artifacts are incomplete; no completed SIM-vs-no-SIM benchmark improvement is claimed. See [RESULTS.md](RESULTS.md).

## Quick start

Python 3.10 or newer is required.

```powershell
git clone https://github.com/maheka42/Recursive-Self-Improvement.git
cd Recursive-Self-Improvement
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
python -m pytest -q
```

The offline tests do not require provider credentials and must not call a live model API. On macOS/Linux, activate the environment with `source .venv/bin/activate`; copy `.env.example` to `.env` only if `.env` does not already exist.

## Provider configuration

The current live evaluation client uses Cloudflare Workers AI. Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in your local `.env` before an explicitly approved API-backed run. `CLOUDFLARE_MODEL` is configurable and defaults to `@cf/meta/llama-3.1-8b-instruct-fp8-fast`. `RSI_ACCEPTANCE_THRESHOLD` optionally overrides the default net-fix threshold.

Never commit `.env`, tokens, or credentials. Live evaluation consumes provider quota and is intentionally separate from CI.

## Dataset preparation

The MMLU-Pro downloader creates a new immutable snapshot directory. It prepares separate Math and Physics search, validation, and final-test splits, plus seven screening examples from search. It also writes manifests containing source IDs and SHA-256 hashes.

```powershell
python -m src.download_mmlu_pro --output-dir data/snapshots/mmlu_pro_2026-12-27
python -m src.validate_mmlu_pro --math-dir data/snapshots/mmlu_pro_2026-12-27/mmlu_pro_math --physics-dir data/snapshots/mmlu_pro_2026-12-27/mmlu_pro_physics
```

The downloader requires the `datasets` package, which is included in `requirements.txt`. It resolves the selected Hugging Face branch/tag (or current default) to an immutable commit SHA before downloading and records that SHA in each manifest. Pass `--revision <commit-or-tag>` to request a particular upstream revision. Never overwrite an existing snapshot.

The checked-in Math/Physics datasets are older snapshots whose original manifests did not record a source revision or file hashes. Their v2 manifests preserve the original IDs and add verified local file hashes; they explicitly mark the upstream revision as unknown. For any other older snapshot whose manifest lacks hashes, create a separate v2 manifest and validate it:

```powershell
python -m src.migrate_mmlu_manifest data/mmlu_pro_math
python -m src.migrate_mmlu_manifest data/mmlu_pro_physics
python -m src.validate_mmlu_pro --math-manifest data/mmlu_pro_math/dataset_manifest.v2.json --physics-manifest data/mmlu_pro_physics/dataset_manifest.v2.json
```

See [the dataset and evaluation guide](docs/mmlu_pro_math.md) for provenance and split details.

## Offline validation

```powershell
python -m pytest tests/test_offline.py -q
python -m pytest tests/test_mmlu_pro.py -q
python -m pytest -q
```

CI runs the offline test suite on Python 3.10, 3.11, and 3.12. It does not use provider credentials or perform live model calls.

## Historical GSM8K workflow

The original GSM8K harness, fixed datasets, clean-subset audit, and Q16 example are retained. Useful offline commands include:

```powershell
python -m src.validate_data
python -m src.clean_dataset
python -m src.clean_experiment
python -m src.runner_q16
python -m src.runner_q16 --candidate
```

The clean experiment replays cached baseline predictions through gates; it does not evaluate a new candidate prompt. See [docs/dataset_audit.md](docs/dataset_audit.md) and [docs/results.md](docs/results.md).

## MMLU-Pro experiments

The following commands make Cloudflare API requests. Run them only after reviewing the configured model and explicitly approving quota use:

```powershell
python -m src.mmlu_pro_experiment demo --delay 1
python -m src.mmlu_pro_experiment full --delay 6
```

To select a downloaded snapshot, pass its parent directory:

```powershell
python -m src.mmlu_pro_experiment full --delay 6 --dataset-root data/snapshots/mmlu_pro_2026-12-27
```

A full run prints an `experiment_id`. Resume that exact interrupted run with:

```powershell
python -m src.mmlu_pro_experiment full --delay 6 --dataset-root data/snapshots/mmlu_pro_2026-12-27 --resume-experiment <EXPERIMENT_ID>
```

Resume verifies the starting harness and dataset hashes, retains completed per-question rows, and preserves earlier reports. Each run stores configuration, snapshots, state, harness versions, and reports under `logs/mmlu_pro_full_runs/<EXPERIMENT_ID>/`.

## Repository map

- `src/`: evaluation, experiment control, failure analysis, revision, SIM memory, and dataset utilities.
- `data/`: fixed datasets and immutable MMLU-Pro snapshots.
- `harness/`: active, candidate, and original backup prompts.
- `experiments/`: Q16 example and recorded baseline.
- `logs/`: historical runs, diagnostics, and experiment reports.
- `docs/`: architecture, methodology, results, limitations, and dataset audits.
- `tests/`: offline regression tests with mocked model responses.
- `CONTRIBUTING.md`: contribution workflow and research constraints.

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md), browse issues labelled `good first issue` or `help wanted`, and open a pull request with offline test results.

Current starter tasks:
- [Test experiment resume guards](https://github.com/maheka42/Recursive-Self-Improvement/issues/6)
- [Add Physics SIM/no-SIM controller integration tests](https://github.com/maheka42/Recursive-Self-Improvement/issues/7)
- [Build an offline MMLU-Pro report audit command](https://github.com/maheka42/Recursive-Self-Improvement/issues/8)

Model weights must remain frozen; final-test data must remain isolated from optimization and acceptance.
