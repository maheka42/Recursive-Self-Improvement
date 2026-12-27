# Recursive Self-Improvement (RSI) Harness

[![Offline tests](https://github.com/maheka42/Recursive-Self-Improvement/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/maheka42/Recursive-Self-Improvement/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An open-source research prototype for **evaluation-gated, harness-level recursive self-improvement**. It explores whether an LLM-based system can improve the prompts and workflow around a model while keeping the underlying model weights frozen.

The project does **not** fine-tune, train, or modify model weights. Its improvement surface is the harness: prompts, tools, workflow, and (in SIM experiments) structured experiment memory.

## How it works

The current MMLU-Pro track evaluates Math and Physics tasks through separate search, validation, and final-test splits.

1. The baseline harness is evaluated on the search split.
2. Search failures can inform proposed prompt/harness edits.
3. Candidates are evaluated on validation data. An edit is accepted only when the configured net-fix rule passes: `fixed - broke >= RSI_ACCEPTANCE_THRESHOLD` (default: 6). Here, `fixed` means wrong-to-right and `broke` means right-to-wrong.
4. SIM experiments store structured records of accepted and rejected edits, scoped to the experiment and variant.
5. Final-test evaluation happens after optimization decisions. Final-test examples must never be used for edit generation, ranking, memory, or acceptance.

The repository also retains a separate historical GSM8K workflow. Do not mix its data or historical records with MMLU-Pro results.

## Research and verification status

This repository contains the MMLU-Pro Math/Physics experiment pipeline, dataset manifests, SIM and no-SIM paths, offline regression tests, and historical GSM8K artifacts.

**A completed MMLU-Pro SIM-versus-no-SIM benchmark improvement is not currently claimed.** Earlier demo artifacts are incomplete and include invalid responses/API errors; they are retained for debugging, not as benchmark evidence. Offline tests verify software behavior under mocks, not model performance.

See:
- [RESULTS.md](RESULTS.md) — what has and has not been demonstrated.
- [docs/architecture.md](docs/architecture.md) — system components and data flow.
- [docs/dataset_audit.md](docs/dataset_audit.md) — dataset provenance and split audit.
- [docs/mmlu_pro_math.md](docs/mmlu_pro_math.md) — MMLU-Pro setup and methodology.

## Get started

Python 3.10 or newer is required.

```bash
git clone https://github.com/maheka42/Recursive-Self-Improvement.git
cd Recursive-Self-Improvement
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and run the offline tests:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The offline test suite does not require provider credentials and must not make live model/API calls.

## Configuration and live runs

The current live evaluation client uses Cloudflare Workers AI. Configure `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in a local `.env` file only if you intend to run an API-backed experiment. `CLOUDFLARE_MODEL` selects the model, and `RSI_ACCEPTANCE_THRESHOLD` can override the default acceptance threshold.

Never commit `.env`, API tokens, or other secrets. Live runs consume provider quota. Do not run them as part of ordinary contribution testing or CI. Get explicit approval from the project maintainer before using shared/project API credentials or quota.

## Current contribution opportunities

New contributors can start with one of these scoped tasks. Please read the linked issue before changing code, and comment on the issue before beginning so work is not duplicated.

| Issue | Contribution | Research context |
| --- | --- | --- |
| [#6 — Test experiment resume guards](https://github.com/maheka42/Recursive-Self-Improvement/issues/6) | Add offline tests proving that resume rejects changed datasets, manifests, model/configuration, thresholds, or starting harness state, while preserving valid completed work. | Reproducibility and controlled evaluation; see [OPRO](https://arxiv.org/abs/2309.03409) for optimization-over-prompts context. |
| [#7 — Physics SIM/no-SIM controller tests](https://github.com/maheka42/Recursive-Self-Improvement/issues/7) | Add mocked integration tests for the Physics controller in both SIM and no-SIM modes, including acceptance, memory isolation, and final-test separation. | Compare against the broader ideas in [Promptbreeder](https://arxiv.org/abs/2309.16797) and [Reflexion](https://arxiv.org/abs/2303.11366); focus on testing this repository's own controller invariants. |
| [#8 — Offline MMLU-Pro report audit](https://github.com/maheka42/Recursive-Self-Improvement/issues/8) | Build a local command that audits saved reports for coverage, duplicate/missing IDs, invalid rows, API errors, split identity, and required provenance—without calling a model. | Evaluation discipline and iterative feedback; see [Self-Refine](https://arxiv.org/abs/2303.17651) for related iterative-refinement context. |

These papers are **background reading**, not claims that this implementation reproduces their methods. Contributors should read the paper relevant to their task and explain in the PR how their change relates to the project's actual design.

More details and acceptance criteria are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Dataset preparation

The MMLU-Pro downloader creates a new immutable snapshot directory with separate Math and Physics search, validation, and final-test splits, plus manifests containing source IDs and SHA-256 hashes.

```bash
python -m src.download_mmlu_pro --output-dir data/snapshots/mmlu_pro_<date>
python -m src.validate_mmlu_pro --math-dir data/snapshots/mmlu_pro_<date>/mmlu_pro_math --physics-dir data/snapshots/mmlu_pro_<date>/mmlu_pro_physics
```

Use a new output directory for each download. Never overwrite an existing snapshot. The downloader resolves the Hugging Face dataset revision to an immutable commit SHA and records it in the manifest. See the dataset guide for details.

## Repository layout

- `src/` — evaluation, experiment control, failure analysis, revision, SIM memory, and dataset utilities.
- `data/` — fixed datasets and immutable MMLU-Pro snapshots.
- `harness/` — active, candidate, and original prompt versions.
- `experiments/` — historical experiment examples and records.
- `logs/` — historical runs, diagnostics, and experiment reports.
- `docs/` — architecture, methodology, results, and dataset audits.
- `tests/` — offline regression tests using mocked model responses.
- `.github/` — CI workflow, issue forms, and pull-request template.

## Contributing

Contributions are welcome. Start with **[CONTRIBUTING.md](CONTRIBUTING.md)** for setup, coding and testing expectations, research constraints, and the pull-request process.

Useful links:
- [Open issues](https://github.com/maheka42/Recursive-Self-Improvement/issues)
- [Good first issues and help wanted](https://github.com/maheka42/Recursive-Self-Improvement/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
- [GitHub Actions / CI](https://github.com/maheka42/Recursive-Self-Improvement/actions)
- [MIT License](LICENSE)

## Research guardrails

- Keep model weights frozen. No fine-tuning or weight updates.
- Keep tests offline and deterministic; mock provider/model calls.
- Do not leak final-test data into prompts, optimizer inputs, SIM memory, candidate selection, or acceptance decisions.
- Do not treat API errors, invalid outputs, incomplete demos, cached replays, or mock tests as benchmark scores.
- Preserve experiment artifacts and dataset snapshots; do not overwrite prior runs.
- Report limitations and incomplete coverage plainly.

## License

This project is licensed under the [MIT License](LICENSE).
