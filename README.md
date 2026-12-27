# MMLU-Pro Self-Improvement Harness

This project experiments with recursive self-improvement (RSI) of an LLM harness. Model weights stay frozen: improvement proposals change harness instructions, tools, workflow, and (in SIM runs) isolated experiment memory. Search failures may inform proposed edits; validation alone decides acceptance. The default rule is `fixed - broke >= 6`, where fixed is wrong-to-right and broke is right-to-wrong. Final-test data is evaluated only after decisions and is never used to edit or accept a harness.

## Setup

Use Python 3.10 or newer. From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in `.env` before an explicitly approved API-backed run. `CLOUDFLARE_MODEL` is configurable and defaults to `@cf/meta/llama-3.1-8b-instruct-fp8-fast`. `RSI_ACCEPTANCE_THRESHOLD` optionally overrides the default net-fix threshold. Keep `.env` private; it is ignored by Git. Offline tests do not require credentials or call the API.

## Run

Create immutable dataset snapshots. Download commands use a new versioned directory by default; `--output-dir` must name a directory that does not already exist. Existing datasets are never refreshed in place.

```powershell
python -m src.download_mmlu_pro --output-dir data/snapshots/mmlu_pro_2026-12-27
python -m src.validate_mmlu_pro --math-dir data/snapshots/mmlu_pro_2026-12-27/mmlu_pro_math --physics-dir data/snapshots/mmlu_pro_2026-12-27/mmlu_pro_physics
```

For existing snapshots with older manifests, generate a separate v2 manifest and validate against it. Dataset files are read-only during migration:

```powershell
python -m src.migrate_mmlu_manifest data/mmlu_pro_math
python -m src.migrate_mmlu_manifest data/mmlu_pro_physics
python -m src.validate_mmlu_pro --math-manifest data/mmlu_pro_math/dataset_manifest.v2.json --physics-manifest data/mmlu_pro_physics/dataset_manifest.v2.json
```

Run the offline suites without API access:

```powershell
python -m pytest tests/test_offline.py -q
python -m pytest -q
```

Validate the datasets:

```powershell
python -m src.validate_data
```

Build the audited clean subsets and run the offline cached-prediction loop:

```powershell
python -m src.clean_dataset
python -m src.clean_experiment
```

The clean experiment command makes no API calls. It replays saved active-baseline predictions through the staged gates and is not evidence of candidate-harness performance. See [docs/dataset_audit.md](docs/dataset_audit.md).

Run Q16 with the active or candidate harness:

```powershell
python -m src.runner_q16
python -m src.runner_q16 --candidate
```

The following commands make Cloudflare API requests. Run only after explicitly approving quota use and reviewing the configured free-tier limits:

```powershell
python -m src.mmlu_pro_experiment demo --delay 1
python -m src.mmlu_pro_experiment full --delay 6
```

For a versioned dataset snapshot, select its parent directory explicitly:

```powershell
python -m src.mmlu_pro_experiment full --delay 6 --dataset-root data/snapshots/mmlu_pro_2026-12-27
```

The full-run output contains an `experiment_id`. If it is interrupted, resume that same run with:

```powershell
python -m src.mmlu_pro_experiment full --delay 6 --dataset-root data/snapshots/mmlu_pro_2026-12-27 --resume-experiment <EXPERIMENT_ID>
```

Resume verifies the starting harness and dataset hashes, retains completed per-question rows, and preserves earlier reports. Do not start a new run to continue an interrupted one. Each run stores its own configuration, snapshots, state, harness versions, and report under `logs/mmlu_pro_full_runs/<EXPERIMENT_ID>/`.

## Project Layout

- `src/`: evaluation, experiment control, failure analysis, revision, and dataset utilities.
- `data/`: fixed search, held-out, and screening datasets.
- `harness/`: active, candidate, and original backup prompts.
- `experiments/`: Q16 test and recorded baseline result.
- `logs/`: historical runs, diagnostics, failures, and experiment reports.
- `docs/`: architecture, methodology, results, and limitations.
- `tests/`: offline regression tests using mocked model responses.
- `CONTRIBUTING.md`: development, offline-test, and API-use guidance.

See [RESULTS.md](RESULTS.md) for status and the no-API saved-results command.