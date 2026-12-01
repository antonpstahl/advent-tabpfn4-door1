# Expectations, written before the runs

A small pre-registration. Before a batch of runs starts, write down what you expect and why.
After the runs, fill in the outcome next to it. Never edit an old expectation; add a dated note
instead. This keeps the story from being fitted to the numbers afterwards.

| Date | Dataset / task | Runs | Expectation | Why | Outcome |
|---|---|---|---|---|---|
| 2026-12-01 | flights · cancelled | TabPFN-4, uniform, 10k–10M | PR-AUC keeps rising from 1M to 10M by more than the seed and bootstrap noise: no plateau at 1M. | 1.4 % positives: 1M rows hold ~14k cancellations, 10M ~140k, and the signal is weak and spread over days, carriers and airports. Known when written: LightGBM with day-grouped early stopping rose from 0.019 (300k) to 0.025 (3M) on a scratch preparation. | |
| 2026-12-01 | flights · cancelled | TabPFN-4 vs LightGBM and tuned LightGBM | TabPFN-4 has the higher PR-AUC at 10k–100k; from 1M on, the difference lies inside the intervals. | A learned prior helps most when data is scarce; boosting catches up with millions of rows. | |
| 2026-12-01 | flights · arr_delay | TabPFN-4 vs LightGBM | Every model explains little of December (R² < 0.1). TabPFN-4's RMSE is at most LightGBM's at every size, with differences small against the intervals; MAE separates the models more clearly than RMSE. | Delays depend on weather and knock-on effects that schedule features do not contain, and RMSE is dominated by a few extreme delays (99th percentile ~250 min). Known when written: LightGBM RMSE 64.0 vs 66.0 for the constant at 1M (scratch). | |
| 2026-12-01 | backblaze · fails_30d | TabPFN-4, uniform, 10k–10M | PR-AUC at 10M is at least 3× the PR-AUC at 100k. | ~0.13 % positive rows: 100k uniform rows hold ~130 positives from a few dozen failing drives, 10M about 13k from ~700 drives. | |
| 2026-12-01 | backblaze · fails_30d | TabPFN-4, case_control 100k vs uniform 10M | Keeping all positives in 100k rows reaches at least 70 % of the uniform-10M PR-AUC, for under 5 % of the tokens. | Most of the information sits in the rare positives; the negatives are plentiful and alike. | |
| 2026-12-01 | flights, backblaze | TabPFN-4 vs TabPFN-3.5 (both the Plus API variants), 10k / 100k / 1M | Close at 10k; TabPFN-4 ahead at 1M, TabPFN-3.5's size limit. | TabPFN-4 was built for contexts up to 10M rows; at 10k both work well inside what they were trained for. | |
| 2026-12-01 | cost | first TabPFN-4 runs at 1M and at 10M training rows | Measured tokens (change in account usage) within ±10 % of the server's quote, and the 10M run costs the same as the 1M run (~2.38M tokens). | Quotes are flat above 1M rows; on 2026-12-01 two minimum-size requests were billed exactly as quoted (12,000 each). | |
