# Self-Improving AI Harness

A small evaluation harness for testing prompt changes on fixed search and held-out GSM8K samples. Candidate prompts are screened first, evaluated on both complete datasets, and promoted only when they improve search accuracy without reducing held-out accuracy.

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

Run the experiment loop with the configured Groq API:

```powershell
python -m src.experiment_loop
```

Run the offline suite before any API-backed operation. The experiment loop makes API calls when explicitly launched. The active harness is written only after complete search and held-out results satisfy the acceptance policy.

## Project Layout

- `src/`: evaluation, experiment control, failure analysis, revision, and dataset utilities.
- `data/`: fixed search, held-out, and screening datasets.
- `harness/`: active, candidate, and original backup prompts.
- `experiments/`: Q16 test and recorded baseline result.
- `logs/`: historical runs, diagnostics, failures, and experiment reports.
- `docs/`: architecture, methodology, results, and limitations.
- `tests/`: offline regression tests using mocked model responses.

See [docs/results.md](docs/results.md) for the recorded accuracy and accepted/rejected outcomes.