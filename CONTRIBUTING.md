# Contributing

## Setup

Use Python 3.10 or newer. Create an environment and install the pinned project requirements:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Offline tests need no Cloudflare credentials. Run them before proposing a change:

```powershell
python -m pytest tests/test_offline.py -q
python -m pytest -q
```

## RSI and model policy

The project changes harness prompts, tools, workflows, and optional SIM memory. Model weights are not trained or modified. Keep provider calls behind the shared client in `src/model_config.py`; tests must mock the transport or model client and must never spend API quota.

Search data may guide proposed edits. Validation controls acceptance using `fixed - broke >= RSI_ACCEPTANCE_THRESHOLD` (default 6). Final-test data is for post-decision reporting only and must not enter prompts, memory, or acceptance logic.

## Data and experiment artifacts

Dataset refreshes must create a new output directory. Never overwrite an existing dataset snapshot or experiment log. Include split hashes, ordered source IDs, seeds, model name, harness digest, and experiment/run IDs in reproducible artifacts. Use `src.migrate_mmlu_manifest` to create a separate v2 manifest for old MMLU-Pro snapshots; do not edit the dataset files to migrate metadata.

## Pull requests

Include the exact offline test commands and results. Describe any changed experiment gates, data layout, resume behavior, or compatibility impact. Do not claim benchmark improvement unless baseline and candidate have complete, identical evaluation coverage and the results are from a completed, valid run. Do not include `.env`, API tokens, or unredacted credentials in issues, logs, screenshots, or commits.
