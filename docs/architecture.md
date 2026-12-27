# Architecture

`src/paths.py` defines the project root and canonical data, harness, experiment, and log directories. Scripts resolve relative paths against that root rather than the shell's working directory.

`src/runner.py` loads a harness and JSONL dataset, obtains a Cloudflare Workers AI completion through `src/model_config.py`, extracts an answer, and writes one result record per question. API exceptions are stored on the matching result row instead of silently disappearing.

`src/experiment_loop.py` evaluates the candidate on `data/search_7.jsonl`. A candidate must score 7/7 before the 30-question search set runs. Search must then exceed 28/30 before held-out evaluation runs; held-out must score at least 29/30 for promotion. Incomplete results and API errors interrupt the round. The promotion function independently requires an accepted score object.

After a rejected round, the loop logs failures from that round's screening or full search results, runs diagnosis, and requests one revised candidate. The active harness remains unchanged unless acceptance succeeds. `harness/harness_original_backup.txt` is preserved as the original prompt snapshot.

`src/runner_q16.py` runs the single Q16 example separately against either the active or candidate prompt and writes distinct result files. Unit tests replace model calls with deterministic responses and verify evaluation, logging, diagnosis, revision, screening, acceptance, and promotion without network access.

`src/clean_dataset.py` derives `search_clean.jsonl`, `heldout_clean.jsonl`, and a seven-item clean screening set from the originals using `data/clean_exclusions.json`. `src/clean_experiment.py` replays saved original-baseline predictions through the clean gates as an identity mock; it does not call the model or evaluate the candidate's actual effect. Its uniquely named records are isolated under `logs/clean_experiments/`.