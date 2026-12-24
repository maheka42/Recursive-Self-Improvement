# MMLU-Pro Self-Improvement Harness

This project tests prompt edits on MMLU-Pro Math and Physics. In one minute: answers are saved after every question, the optimizer studies search failures only, candidates are accepted on validation only when wrong-to-right minus right-to-wrong is at least 6, and final test never reaches the optimizer or SIM memory.

## Setup

Use Python 3.10 or newer. From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GROQ_API_KEY` in `.env` before running API-backed scripts. `GROQ_MODEL` defaults in the example file. Keep `.env` private; it is ignored by Git.

## Run

Build and validate the fixed splits:

```powershell
python -m src.download_mmlu_pro
python -m src.validate_mmlu_pro
```

Run the offline suite without API access:

```powershell
python -m unittest discover -s tests -v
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

Run the demo and full experiment with the configured Groq API:

```powershell
python -m src.mmlu_pro_experiment demo --delay 1
python -m src.mmlu_pro_experiment full --delay 6
```

If the free-tier RPM limit is reached, rerun the same full command after it resets. Saved API-error questions are retried; completed questions are not repeated.

## Project Layout

- `src/`: evaluation, experiment control, failure analysis, revision, and dataset utilities.
- `data/`: fixed search, held-out, and screening datasets.
- `harness/`: active, candidate, and original backup prompts.
- `experiments/`: Q16 test and recorded baseline result.
- `logs/`: historical runs, diagnostics, failures, and experiment reports.
- `docs/`: architecture, methodology, results, and limitations.
- `tests/`: offline regression tests using mocked model responses.

See [RESULTS.md](RESULTS.md) for status and the no-API saved-results command.