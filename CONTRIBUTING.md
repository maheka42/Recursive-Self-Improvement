# Contributing to Recursive Self-Improvement (RSI)

Thank you for considering a contribution. This guide explains how to set up the project, choose a task, make a focused change, test it, and submit a pull request.

The project is an experimental, **harness-only** self-improvement system. Contributions should improve its correctness, reproducibility, evaluation discipline, or usability without changing the research constraints below.

## 1. Before you start

1. Read the [README](README.md), [RESULTS.md](RESULTS.md), and [architecture overview](docs/architecture.md).
2. Browse the [open issues](https://github.com/maheka42/Recursive-Self-Improvement/issues).
3. Comment on the issue you want to work on and wait for maintainer confirmation before doing substantial work. This avoids duplicate effort.
4. If you want to propose a different change, open an issue first and describe the problem and intended solution.

For a first contribution, choose one of the three scoped tasks in the [starter task list](#4-current-priority-tasks).

## 2. Development setup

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

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Run the tests before editing:

```bash
python -m pytest -q
```

If the baseline suite fails on your machine, include the exact failure output in your issue or PR rather than silently changing unrelated code.

## 3. Branch and pull-request workflow

Use a separate branch for each issue. Do not commit directly to `main`.

```bash
git switch main
git pull origin main
git switch -c tests/issue-6-resume-guards
```

Use a descriptive branch name, for example:
- `tests/issue-6-resume-guards`
- `tests/issue-7-physics-sim-controller`
- `feat/issue-8-offline-report-audit`

Make focused commits with clear messages:

```bash
git add <changed-files>
git commit -m "test: cover MMLU-Pro resume guards"
git push -u origin <your-branch>
```

Then open a pull request against the repository's `main` branch. Link the issue in the PR description using `Closes #<issue-number>` only when the PR fully resolves that issue. Keep unrelated refactors out of a task-specific PR.

A maintainer will review correctness, test coverage, research constraints, and CI. Please respond to review comments with follow-up commits rather than force-pushing over shared work.

## 4. Current priority tasks

### Issue #6 — Test experiment resume guards

[Open issue #6](https://github.com/maheka42/Recursive-Self-Improvement/issues/6)

**Goal:** Verify that an interrupted experiment can resume safely only when its original inputs and configuration still match.

Suggested areas to inspect:
- `src/mmlu_pro_experiment.py`
- experiment state/configuration and manifest handling
- existing MMLU-Pro controller tests

Expected test coverage:
- A valid resume accepts matching experiment identity, model/provider settings, acceptance threshold, starting harness digest, dataset/split hashes, and manifest provenance.
- Resume rejects changed settings or changed dataset/manifest/harness inputs.
- Completed per-question rows are retained and not silently duplicated or overwritten.
- Tests use temporary directories and mocked data; they must not contact a model provider.

**Research context:** Reproducible optimization depends on comparing candidates under controlled, unchanged evaluation conditions. [OPRO: Optimization by PROmpting](https://arxiv.org/abs/2309.03409) is useful background on LLM-driven optimization over prompts. This issue is about validating this repository's experiment-resume guarantees, not implementing OPRO.

### Issue #7 — Add Physics SIM/no-SIM controller integration tests

[Open issue #7](https://github.com/maheka42/Recursive-Self-Improvement/issues/7)

**Goal:** Exercise the MMLU-Pro Physics controller end to end with mocked model responses, for both SIM-enabled and no-SIM variants.

Expected test coverage:
- Both variants use the intended Physics search and validation splits.
- Search failures may inform proposed edits; validation determines acceptance using the configured net-fix rule.
- SIM memory is scoped to the correct experiment, dataset, and variant; no-SIM does not read or write SIM memory.
- Rejected edits and accepted edits are recorded consistently after complete validation.
- Final-test examples are not exposed to the optimizer or SIM memory and are evaluated only after decisions are complete.
- Incomplete coverage or API-error rows do not become ordinary incorrect answers or valid acceptance evidence.

**Research context:** Read [Promptbreeder: Self-Referential Self-Improvement via Prompt Evolution](https://arxiv.org/abs/2309.16797) and [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) for related approaches to iterative prompt evolution and feedback/memory. The contribution should test the current RSI controller's explicit invariants; it should not assume those papers' algorithms are implemented here.

### Issue #8 — Build an offline MMLU-Pro report audit command

[Open issue #8](https://github.com/maheka42/Recursive-Self-Improvement/issues/8)

**Goal:** Provide a command-line audit of saved MMLU-Pro experiment artifacts that can run without provider credentials or network/API calls.

The command should report, at minimum:
- expected versus observed question counts for each split/variant;
- missing and duplicate question IDs;
- invalid answer rows, incomplete rows, and API-error rows as separate categories;
- dataset/split/manifest identity and required provenance fields;
- whether the report has complete coverage and is eligible for benchmark interpretation.

The command should exit non-zero when required artifacts are missing or the report fails its audit. It must not silently convert missing/error rows into wrong answers. Include tests with small temporary JSONL/JSON fixtures and document the command's usage.

**Research context:** [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651) provides background on iterative feedback and refinement. This issue focuses on auditing experiment evidence offline; it does not implement Self-Refine.

## 5. Research references

These papers provide context for contributors exploring prompt optimization, iterative refinement, and feedback/memory:

1. Yang et al., [Large Language Models as Optimizers (OPRO)](https://arxiv.org/abs/2309.03409), 2023.
2. Fernando et al., [Promptbreeder: Self-Referential Self-Improvement via Prompt Evolution](https://arxiv.org/abs/2309.16797), 2023.
3. Madaan et al., [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651), 2023.
4. Shinn et al., [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366), 2023.

These are related background works, not a claim that RSI reproduces their methods or results. Read the relevant paper critically and distinguish its method from the implementation in this repository.

## 6. Non-negotiable project constraints

### Frozen model weights

Do not add fine-tuning, training, gradient updates, or model-weight modification. The research target is the harness: prompts, tools, workflow, and optional structured SIM memory.

### Search, validation, and final-test isolation

- Search failures can be used to propose edits.
- Validation is the acceptance gate: `fixed - broke >= RSI_ACCEPTANCE_THRESHOLD` (default 6).
- Final-test data is for post-decision reporting only. It must not enter prompt construction, optimizer context, candidate ranking, SIM memory, or acceptance logic.

### SIM memory

SIM records should describe actual completed experiment outcomes. Keep memory scoped to experiment, dataset, and variant. Do not treat incomplete runs, API errors, or invalid responses as successful or failed prompt experiments.

### Offline-first testing and API quota

- Unit and integration tests must mock provider/model calls.
- CI must remain offline and must not require secrets.
- Do not add tests that call Cloudflare or another live provider.
- Do not use project/shared API credentials or consume shared quota without explicit maintainer approval.
- Never put credentials in source code, test fixtures, logs, screenshots, or commits.

### Dataset and artifact integrity

- Never overwrite existing dataset snapshots or experiment runs.
- Preserve stable question IDs, split boundaries, manifests, and SHA-256 checks.
- Do not edit final-test examples to make a candidate pass.
- Keep historical outputs and new outputs clearly distinguished.

### Honest reporting

Do not claim benchmark gains from offline mocks, cached replays, partial demos, API-error runs, or incomplete question coverage. Any benchmark comparison must use complete, comparable runs with the same dataset, model settings, and recorded harness/data provenance. See [RESULTS.md](RESULTS.md).

## 7. Pull-request checklist

Before requesting review, confirm:

- [ ] The PR addresses one issue or one clearly scoped change.
- [ ] Tests cover the behavior being changed, including relevant failure cases.
- [ ] `python -m pytest -q` passes locally.
- [ ] No live model/API calls or secrets are required by the tests.
- [ ] Final-test isolation and SIM-memory boundaries remain intact.
- [ ] Dataset snapshots and historical experiment artifacts are not overwritten.
- [ ] Documentation is updated when commands, behavior, or assumptions change.
- [ ] The PR description includes the issue number, a concise explanation, test commands, and test results.

## 8. Questions and help

If a task is unclear, ask in its GitHub issue before making assumptions about experiment behavior. For bugs, include the command, Python version, sanitized error output, and the smallest reproducible example. Never attach `.env` files or unredacted credentials.

All contributions are reviewed under the project's [MIT License](LICENSE). By submitting a contribution, you agree that it may be distributed under that license.
