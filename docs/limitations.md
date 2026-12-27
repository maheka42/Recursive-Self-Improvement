# Limitations

- The MMLU-Pro Math and Physics splits contain 100 questions each for search, validation, and final-test. This is a controlled development sample, not a substitute for reporting results on the full benchmark.
- New downloads resolve and record an immutable Hugging Face dataset commit SHA. The checked-in legacy Math/Physics snapshots have verified local file hashes, but their original upstream revision is unknown; reproducing their exact source selection from Hugging Face is not guaranteed.
- The first Math-only phase left a legacy `heldout.jsonl` file that is byte-identical to `validation.jsonl`. It is documented as an alias and must not be counted as an independent split.
- Historical MMLU-Pro demo runs are incomplete and include invalid responses and API errors. They are retained for debugging and are not complete benchmark results.
- No completed, comparable SIM-versus-no-SIM MMLU-Pro benchmark improvement is currently claimed.
- The historical GSM8K dataset is small and contains documented ambiguous items. Its clean-subset replay uses cached predictions and is not a new candidate evaluation.
- Provider behavior, model versions, rate limits, and network availability can change. API errors make an evaluation incomplete; they must not be silently counted as incorrect answers.
- Offline CI validates code paths using mocked model responses. It does not validate live provider reliability or establish model performance.
- This is experimental research software, not a production-ready autonomous agent or a safety-certified system.
