# Limitations

- The search and held-out sets contain only 30 questions each, so a one-question change moves accuracy by 3.33 percentage points. These results are not a broad benchmark.
- The existing candidate and baseline logs come from historical API runs. Their records differ in completeness; only complete, consistent files are used for reported final scores.
- One recorded search failure has no captured model response, so its root cause is unknown. The other recorded failure identifies an item-versus-total price interpretation error.
- The candidate's unchanged aggregate scores do not establish that its instruction generalizes. Its Q16 live-model performance has not been measured.
- The configured Cloudflare model, provider behavior, and network availability can change. API errors are recorded and make a run ineligible for promotion.
- The project folder was not a Git repository at inspection time. `.gitignore` excludes `.env`, but a Git index/remote cannot be audited until a repository is initialized. Do not commit credentials.