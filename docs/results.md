# Results and Evidence Status

This document separates historical records, offline software tests, and live benchmark evidence. They are not interchangeable.

## Offline software verification

The project has an offline regression suite using mocked model/provider responses. The initial GitHub Actions workflow run completed successfully on Python 3.10, 3.11, and 3.12. This demonstrates that the test suite installs and passes on those Python versions at that commit. It does not establish benchmark performance.

## Historical GSM8K records

The preserved historical baseline records show:

| Split | Recorded baseline | Recorded candidate | Difference |
| --- | ---: | ---: | ---: |
| Search, 30 questions | 28/30 (93.33%) | 28/30 (93.33%) | 0 |
| Held-out, 30 questions | 29/30 (96.67%) | 29/30 (96.67%) | 0 |

The candidate records correspond to an earlier candidate prompt, not necessarily the current candidate file. The saved final experiment report records zero accepted rounds and no accuracy change. The clean-subset replay is based on cached baseline predictions and is not fresh model inference.

## MMLU-Pro Math and Physics

The repository contains separate 100-question search, 100-question validation, and 100-question final-test splits for Math and Physics. These are dataset artifacts, not model results.

Historical demo outputs include incomplete evaluations, invalid responses, and API errors. No full run has been completed with complete coverage across both categories and both SIM/no-SIM variants. Therefore, no MMLU-Pro benchmark accuracy or RSI improvement claim is made here.

## Q16 example

The preserved Q16 baseline record answers the example correctly. Candidate behavior was checked in an offline mocked test only; no live candidate performance claim is made.

## Reporting rule

A benchmark claim requires a completed run, complete question-level coverage, matching baseline/candidate conditions, verified dataset manifests, and a final report. Offline test success, cached replay, partial demo results, and dataset counts must never be presented as benchmark improvement.
