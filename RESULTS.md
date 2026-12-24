# Results

## Status

- Offline tests: 24 passed.
- Dataset validation: Math and Physics each have 100 search, 100 validation, and 100 final-test rows with no overlap.
- Demo: partial, stopped by Groq free-tier RPM limit (429). No paid API calls were made.
- Full experiment: not run because the free-tier rate limit was reached.

## Demo measured values

The saved demo report is [logs/mmlu_pro_demo_report.json](logs/mmlu_pro_demo_report.json).

- Math baseline search: 90.00% (9 correct out of 10 valid answers).
- Math validation: 0.00% complete because of 429 responses.
- Math final test: 0.00% complete because of 429 responses.
- Physics baseline search: 0.00% complete for the saved valid answers because of 429 responses.
- Physics validation: 0.00% complete because of 429 responses.
- Physics final test: 0.00% complete because of 429 responses.
- Candidate acceptance: no acceptance was measured; fixed=0, broke=0, difference=0.

These values are only partial demo evidence. They are not a full experiment result and do not establish improvement.

## Resume after rate limit

Run this command after the RPM limit resets:

```powershell
Set-Location D:\harness-rsi-sim; python -m src.mmlu_pro_experiment full --delay 6
```

Saved questions with 429 API errors are retried. Completed and invalid-answer questions are kept.

## View saved results without API calls

```powershell
Get-Content D:\harness-rsi-sim\logs\mmlu_pro_demo_report.json
```

For one-minute context: the harness answers 100 fixed questions per split, searches for failures, proposes one small prompt edit, tests it on validation, and accepts it only at a positive net gain of at least 6. Final test is not used by the optimizer.
