# Advent of TabPFN-4 · Door 1: needles in a 10-million-row haystack

**Question.** When the event you want to predict is rare (a hard drive about to fail, a flight
about to be cancelled), a 100k-row sample holds only a few examples of it. TabPFN-4 takes up to
10 million rows in a single context. What does that buy compared with smaller samples,
TabPFN-3.5 and gradient boosting, and what does it cost in time and tokens?

<!-- VIDEO: replace this comment with the line below, with the link filled in
**Video (3 min):** https://...
-->

**Short answer.** TabPFN-4 was the best model, or tied with the best, on all three tasks and at
every training size. Its lead was largest with little data. Beyond a few hundred thousand rows,
more rows bought little: on hard drives nothing measurable, on flight cancellations a small but
steady gain that gradient boosting did not get.

## What came out

- **TabPFN-4 is the best model or tied with the best everywhere.** No baseline beats it beyond
  the test-set noise at any size. With 10k training rows it finds failing drives with a PR-AUC
  of 0.093, against 0.074 for CatBoost and 0.032 to 0.035 for LightGBM, tuned or not (a
  constant guess scores 0.001).
- **On hard drives, more rows stop helping at about 300k.** TabPFN-4's PR-AUC climbs from 0.093
  (10k) to 0.143 (300k) and then stays flat up to 10M (0.138); no step from 300k on is beyond
  the noise. The expectation written down before the runs was at least three times the 100k
  score at 10M; it came out at 1.1 times. A likely reason: from 1M to 10M rows the positive rows
  grow tenfold, but the failing drives they come from only double (708 to 1,363), and the rows
  of one drive are near-copies of each other.
- **On flight cancellations, TabPFN-4 keeps gaining a little up to 10M rows, while gradient
  boosting stalls.** TabPFN-4 goes from 0.114 at 1M to 0.118 at 10M. Tuned LightGBM peaks at 1M
  (0.103) and ends at 0.095, 0.022 below TabPFN-4 (95% CI 0.009 to 0.037).
- **Arrival delays are hard for every model.** TabPFN-4 lowers the RMSE from 61.6 minutes (10k)
  to 61.1 (10M), against 64.1 for a constant, and no model explains more than 9% of the
  variance: two hours before departure, most of what will delay a flight has not happened yet.
- **Gradient boosting catches up only with lots of data, tuning or a rebalanced sample.** On
  hard drives, tuned LightGBM and CatBoost draw level with TabPFN-4 at 1M rows (0.139 against
  0.140). Putting every positive row into the sample lifts LightGBM by 0.067 PR-AUC at 100k
  rows and TabPFN-4 by 0.001: TabPFN-4 copes with a 0.1% positive rate in its context as it is.
- **TabPFN-4 against TabPFN-3.5.** At 1M rows, TabPFN-3.5's limit, TabPFN-4 is ahead on both
  classification tasks (+0.021 and +0.013 PR-AUC, beyond the noise), and the server predicted
  in 51 to 55 seconds instead of 30 minutes (TabPFN-4 with 4 estimators, TabPFN-3.5 with 8). At
  10k and 100k the two are within the noise on classification; on arrival delays TabPFN-4 is
  ahead by about 0.15 minutes of RMSE.
- **Cost.** A TabPFN-4 run was billed about 2.4M tokens whether it had 1M, 3M or 10M rows, so
  10M rows cost no more tokens than 1M. They cost time and memory instead: 21 to 25 minutes per run
  instead of about one, nearly all of it the server predicting, and about 5 GB on the machine
  that builds the request. The best value was TabPFN-4 at 300k rows: a drive-failure PR-AUC of
  0.143 in 22 seconds for 334k tokens. The 58 paid runs cost 38,518,622 tokens in total,
  exactly the server's quotes.

The expectations were written down before the runs, with the reasons, in
[results/expectations.md](results/expectations.md), and each has its outcome next to it: of the
ten that were tested, seven were met, one in part and two not.

## Reproduce

```bash
make setup   # install the locked dependencies with uv
make smoke   # offline, synthetic data, about a minute: checks that the pipeline runs
make quick   # real flights (November 2025 trains, December 2025 tests), 10k and 100k rows
make all     # everything: download, prepare, all runs, figures, report
```

`make` alone lists every target. `make smoke` and `make quick` write to `results/checks/` (not
committed) and leave the results below untouched. The `advent` command is not on your PATH:
call it as `uv run advent ...` (`uv run advent --help`).

**Requirements.** macOS or Linux (Windows through WSL), GNU make (3.81 works) and
[uv](https://docs.astral.sh/uv/) (tested with 0.11.24), which installs Python 3.12 if needed
(3.11 to 3.13 work). LightGBM needs OpenMP: `brew install libomp` on macOS, `libgomp1` on
slim Linux images. `make quick` downloads about 60 MB from the BTS server, which is slow
(about 4 minutes). `make data` downloads about 4.5 GB (19 months of flights, two quarters of
Backblaze data) and needs about 35 GB of free disk while it prepares them. The largest runs need
up to about 15 GB of RAM (a TabPFN-4 request with 10M rows is built and uploaded from the
machine); the results here come from an Apple M4 Pro with 24 GB.

### Cost and API key

TabPFN-4 and TabPFN-3.5 run on Prior Labs' servers and spend tokens from your account: every
predict request is billed, uploads and fits are free. Without a key, or without
`ADVENT_ALLOW_API=1`, these runs are skipped (not failed) and everything else runs.

- Create a key at https://platform.priorlabs.ai/account/api-keys, run `cp .env.example .env`,
  and set `PRIOR_LABS_API_KEY` there. `ADVENT_ALLOW_API=1` in `.env` allows spending.
- Buying every paid run again from scratch costs about 38.5M tokens: that is what the 58 runs
  here were billed (flights 22.5M, Backblaze 16.0M), so check the account's monthly limit first
  (`make budget`). A TabPFN-4 run with 1M rows or more costs about 2.4M, and `make quick` about
  0.2M when the API is allowed (recorded in `results/checks/runs.csv`, outside the budget
  below). The configs refuse a run quoted above 2.6M tokens and stop at 39.5M in total
  (`budget:` in `configs/*.yaml`).
- Quotes are free: `make dry-run` (or `uv run advent run --config configs/flights.yaml
  --dry-run`) lists every planned run with the server's current quote. It needs the prepared
  data (`make data`) and the key, but not `ADVENT_ALLOW_API`; without a key the plan says the
  cost is unknown. `make budget` shows the tokens spent and the account's own usage.

How the tokens are protected (details in `src/advent/run.py`):

- `make run` and `make all` never buy a finished API run again. Changing how runs are scored
  (the bootstrap settings) scores their saved predictions again, for free. A run that finished
  under other settings (dataset, model parameters) is skipped, and the reason names the command
  that buys it again (`--force --models ...`; check it with `--dry-run` first).
- Only one `advent run` works on a results folder at a time.
- A prediction the server has accepted is never paid twice. If the wait for it breaks off
  (time-out, network, Ctrl-C, a killed process), its record stays in `results/pending/` and the
  next `advent run` with the key and `ADVENT_ALLOW_API=1` fetches it from the server for free;
  the server keeps it for at least a day after it completes. The record goes only once the
  predictions are saved or the server reports the prediction failed or gone. Such a run has no
  wall-clock predict time (`results/summary.md` lists the server's own time for it). If the
  settings changed meanwhile, the skip reason says so: going back to them fetches it. An API run
  whose request may have gone out but that left nothing to fetch is skipped, with the command
  that buys it again.
- Run the 3M and 10M API runs on their own, without other large jobs, and keep the machine
  awake (`caffeinate -i make run` on macOS): they need the memory, they can take hours, and the
  measured tokens assume that nothing else uses the account meanwhile (`make quick` included).

### Where the results go

- `results/runs.csv`: one row per attempt, plus "started" and "skipped" rows. Every number
  comes from it, and it is the token ledger, so its rows are never edited or deleted.
- `results/figures/`, `results/summary.md` (all tables, paired comparisons, the experimental
  setup) and the results block below: `make plots`, `make report`.
- `results/bootstrap/`: the bootstrap replicates behind the intervals, for paired comparisons.
- `results/predictions/` (not committed): each run's test-set predictions. The calibration and
  error-by-rarity figures need them, so a fresh clone cannot redraw those two; `make plots`
  says which runs lack them.

On this repository `make all` re-runs nothing that is in `results/runs.csv`. To re-run the free
baselines without touching the committed results:

```bash
ADVENT_ALLOW_API=0 ADVENT_RESULTS_DIR=/tmp/advent-rerun make run plots
ADVENT_RESULTS_DIR=/tmp/advent-rerun uv run advent report --no-readme
```

Code: Apache-2.0 (see `LICENSE`).

## Results

<!-- RESULTS:START -->
### backblaze · fails_30d

![Test metric against training rows, one line per model.](results/figures/backblaze/fails_30d/learning_curve.png)

![Positive examples in the training sample, and the metric they buy.](results/figures/backblaze/fails_30d/positives_in_context.png)

**PR-AUC** on the fixed test set, higher is better, uniform random training samples. `mean ± sd` over seeds; `value [low, high]`: a single run with its bootstrap CI over the test set only (seed-to-seed variation not included); **bold**: best in its column, only where it beats every other entry beyond the test-set noise (the paired bootstrap of the difference excludes zero; without saved replicates: its interval, min–max over seeds or that CI, clears every other one); –: no completed run.

| Model | 10k | 30k | 100k | 300k | 1M | 3M | 10M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN-4 | 0.0926 ± 0.0322 | **0.106 ± 0.018** | 0.124 ± 0.009 | 0.143 ± 0.008 | 0.140 [0.099, 0.189] | 0.143 [0.102, 0.197] | 0.138 [0.098, 0.202] |
| TabPFN-3.5 | 0.0677 [0.0396, 0.1260] | – | 0.108 [0.070, 0.163] | – | 0.119 [0.085, 0.165] | – | – |
| LightGBM | 0.0346 ± 0.0097 | 0.0305 ± 0.0144 | 0.0420 ± 0.0181 | 0.0457 ± 0.0035 | 0.0709 ± 0.0121 | 0.0901 [0.0623, 0.1259] | 0.0834 [0.0556, 0.1253] |
| LightGBM (tuned) | 0.0316 ± 0.0132 | 0.0513 ± 0.0091 | 0.0716 ± 0.0222 | 0.114 ± 0.016 | 0.139 ± 0.020 | 0.128 [0.087, 0.183] | 0.128 [0.089, 0.183] |
| CatBoost | 0.0744 ± 0.0149 | 0.0753 ± 0.0072 | 0.0868 ± 0.0040 | 0.103 ± 0.008 | 0.139 [0.095, 0.199] | – | – |
| Constant baseline | 0.000962 ± 0.000000 | 0.000962 ± 0.000000 | 0.000962 ± 0.000000 | 0.000962 ± 0.000000 | 0.000962 ± 0.000000 | 0.000962 [0.000799, 0.001141] | 0.000962 [0.000799, 0.001141] |
| _positives in training_ | 12 | 31 | 115 | 328 | 1,132 | 3,308 | 11,166 |
| _drives with a positive_ | 12 | 30 | 108 | 280 | 708 | 1,134 | 1,363 |

**Cost per run**: median wall-clock fit + predict time; memory the run added at its peak (physical footprint on macOS; API models: the client side only); tokens charged for API models (≈: pre-run estimate, no measurement); n: completed seeds.

| Model | 10k | 30k | 100k | 300k | 1M | 3M | 10M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN-4 | 6.26 s · +0.0091 GB · 33.9k tokens · n=3 | 9.48 s · +0.011 GB · 44.2k tokens · n=3 | 9.77 s · +0.0081 GB · 92.2k tokens · n=3 | 22 s · +0.077 GB · 334k tokens · n=2 | 1.05 min · +0.21 GB · 2.41M tokens · n=1 | 3.5 min · +1.6 GB · 2.41M tokens · n=1 | 21.5 min · +5 GB · 2.41M tokens · n=1 |
| TabPFN-3.5 | 15.4 s · +0.013 GB · 33.9k tokens · n=1 | – | 1.04 min · +0.0013 GB · 92.2k tokens · n=1 | – | 30.2 min · +0.17 GB · 2.41M tokens · n=1 | – | – |
| LightGBM | 242 ms · +0.00049 GB · n=5 | 459 ms · +4.6e-05 GB · n=5 | 1.61 s · +0.00073 GB · n=5 | 1.79 s · +0.049 GB · n=3 | 4.35 s · +0.021 GB · n=2 | 9.6 s · +0.47 GB · n=1 | 18.7 s · +1.4 GB · n=1 |
| LightGBM (tuned) | 987 ms · +0.00098 GB · n=5 | 3.62 s · +0.0002 GB · n=5 | 15.2 s · +0.0032 GB · n=5 | 28.3 s · +0.037 GB · n=3 | 1.03 min · +0.076 GB · n=2 | 2.14 min · +0.44 GB · n=1 | 4.51 min · +1.4 GB · n=1 |
| CatBoost | 2.16 s · +0.039 GB · n=3 | 9.71 s · +0.0041 GB · n=3 | 28.1 s · +0.037 GB · n=3 | 35.3 s · +0.26 GB · n=2 | 45.4 s · +1.1 GB · n=1 | – | – |
| Constant baseline | 0 ms · +0 GB · n=5 | 0 ms · +0 GB · n=5 | 0.1 ms · +0 GB · n=5 | 0.1 ms · +0 GB · n=3 | 0.4 ms · +0 GB · n=2 | 1.2 ms · +0 GB · n=1 | 3.6 ms · +0 GB · n=1 |

**Sampling strategies**: PR-AUC, higher is better. `mean ± sd` over seeds; `value [low, high]`: a single run with its bootstrap CI over the test set only (seed-to-seed variation not included); **bold**: best in its column, only where it beats every other entry beyond the test-set noise (the paired bootstrap of the difference excludes zero; without saved replicates: its interval, min–max over seeds or that CI, clears every other one); –: no completed run.

| Model | Sampling | 100k | 1M | 10M |
| --- | --- | ---: | ---: | ---: |
| TabPFN-4 | uniform random | 0.124 ± 0.009 | 0.140 [0.099, 0.189] | 0.138 [0.098, 0.202] |
| TabPFN-4 | all positives + random negatives | 0.124 ± 0.010 | – | 0.133 [0.094, 0.194] |
| TabPFN-4 | spread over groups | – | – | 0.141 [0.098, 0.198] |
| TabPFN-3.5 | uniform random | 0.108 [0.070, 0.163] | 0.119 [0.085, 0.165] | – |
| LightGBM | uniform random | 0.0420 ± 0.0181 | 0.0709 ± 0.0121 | 0.0834 [0.0556, 0.1253] |
| LightGBM | all positives + random negatives | 0.109 ± 0.015 | 0.132 ± 0.007 | 0.0797 [0.0547, 0.1216] |
| LightGBM | most recent rows | – | 0.0655 ± 0.0033 | 0.0935 [0.0622, 0.1383] |
| LightGBM | spread over groups | – | 0.101 ± 0.007 | 0.0954 [0.0642, 0.1425] |
| LightGBM (tuned) | uniform random | 0.0716 ± 0.0222 | 0.139 ± 0.020 | 0.128 [0.089, 0.183] |
| CatBoost | uniform random | 0.0868 ± 0.0040 | 0.139 [0.095, 0.199] | – |

### flights · arr_delay

![Test metric against training rows, one line per model.](results/figures/flights/arr_delay/learning_curve.png)

**RMSE, minutes** on the fixed test set, lower is better, uniform random training samples. `mean ± sd` over seeds; `value [low, high]`: a single run with its bootstrap CI over the test set only (seed-to-seed variation not included); **bold**: best in its column, only where it beats every other entry beyond the test-set noise (the paired bootstrap of the difference excludes zero; without saved replicates: its interval, min–max over seeds or that CI, clears every other one); –: no completed run.

| Model | 10k | 30k | 100k | 300k | 1M | 3M | 9.83M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN-4 | **61.6 ± 0.1** | **61.5 ± 0.1** | **61.4 ± 0.0** | **61.3 ± 0.0** | 61.2 [56.5, 65.9] | 61.1 [56.4, 65.8] | 61.1 [56.4, 65.7] |
| TabPFN-3.5 | 61.8 [57.0, 66.4] | – | 61.5 [56.8, 66.2] | – | 61.4 [56.7, 65.9] | – | – |
| LightGBM | 62.3 ± 0.3 | 62.3 ± 0.1 | 62.2 ± 0.1 | 62.0 ± 0.1 | 61.8 ± 0.1 | 61.6 [56.9, 66.1] | 61.6 [56.9, 66.0] |
| LightGBM (tuned) | 62.2 ± 0.2 | 61.9 ± 0.1 | 61.8 ± 0.1 | 61.6 ± 0.1 | 61.5 ± 0.0 | 61.3 [56.6, 65.8] | 61.2 [56.5, 65.7] |
| CatBoost | 62.1 ± 0.1 | 62.0 ± 0.1 | 61.7 ± 0.0 | 61.6 ± 0.0 | 61.4 [56.6, 66.0] | – | – |
| Constant baseline | 64.1 ± 0.0 | 64.1 ± 0.0 | 64.1 ± 0.0 | 64.1 ± 0.0 | 64.1 ± 0.0 | 64.1 [58.7, 69.5] | 64.1 [58.7, 69.5] |

**Cost per run**: median wall-clock fit + predict time; memory the run added at its peak (physical footprint on macOS; API models: the client side only); tokens charged for API models (≈: pre-run estimate, no measurement); n: completed seeds.

| Model | 10k | 30k | 100k | 300k | 1M | 3M | 9.83M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN-4 | 6.02 s · +0.0081 GB · 33.1k tokens · n=3 | 7.53 s · +0.0049 GB · 43.2k tokens · n=3 | 13.2 s · +0.0054 GB · 90.8k tokens · n=3 | 22.6 s · +0.0086 GB · 332k tokens · n=2 | 1.14 min · +0.35 GB · 2.4M tokens · n=1 | 3.85 min · +1.3 GB · 2.4M tokens · n=1 | 25.2 min · +5.5 GB · 2.4M tokens · n=1 |
| TabPFN-3.5 | 13.9 s · +0.0006 GB · 33.1k tokens · n=1 | – | 1.03 min · +0.0023 GB · 90.8k tokens · n=1 | – | 30.3 min · +0.4 GB · 2.4M tokens · n=1 | – | – |
| LightGBM | 376 ms · +0.00034 GB · n=5 | 651 ms · +6.1e-05 GB · n=5 | 1.63 s · +0.0039 GB · n=5 | 2.47 s · +0.083 GB · n=3 | 6.51 s · +0.17 GB · n=2 | 16.9 s · +0.48 GB · n=1 | 1.37 min · +1.5 GB · n=1 |
| LightGBM (tuned) | 5.35 s · +0.0031 GB · n=5 | 10.7 s · +0.0012 GB · n=5 | 25 s · +0.0022 GB · n=5 | 38 s · +0.0039 GB · n=3 | 1.46 min · +0.076 GB · n=2 | 5.09 min · +0.47 GB · n=1 | 29.8 min · +1.8 GB · n=1 |
| CatBoost | 4.42 s · +0.042 GB · n=3 | 15.2 s · +0.011 GB · n=3 | 46.9 s · +0.068 GB · n=3 | 1.52 min · +0.36 GB · n=2 | 4.26 min · +1.5 GB · n=1 | – | – |
| Constant baseline | 0 ms · +0 GB · n=5 | 0 ms · +0 GB · n=5 | 0.1 ms · +6.1e-05 GB · n=5 | 0.1 ms · +0 GB · n=3 | 0.25 ms · +0 GB · n=2 | 0.8 ms · +0 GB · n=1 | 1.8 ms · +0 GB · n=1 |

### flights · cancelled

![Test metric against training rows, one line per model.](results/figures/flights/cancelled/learning_curve.png)

![Positive examples in the training sample, and the metric they buy.](results/figures/flights/cancelled/positives_in_context.png)

**PR-AUC** on the fixed test set, higher is better, uniform random training samples. `mean ± sd` over seeds; `value [low, high]`: a single run with its bootstrap CI over the test set only (seed-to-seed variation not included); **bold**: best in its column, only where it beats every other entry beyond the test-set noise (the paired bootstrap of the difference excludes zero; without saved replicates: its interval, min–max over seeds or that CI, clears every other one); –: no completed run.

| Model | 10k | 30k | 100k | 300k | 1M | 3M | 10M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN-4 | 0.0951 ± 0.0107 | **0.101 ± 0.004** | 0.100 ± 0.002 | 0.109 ± 0.005 | **0.114 [0.067, 0.161]** | **0.114 [0.070, 0.157]** | **0.118 [0.072, 0.160]** |
| TabPFN-3.5 | 0.104 [0.053, 0.153] | – | 0.0974 [0.0612, 0.1360] | – | 0.101 [0.061, 0.144] | – | – |
| LightGBM | 0.0662 ± 0.0066 | 0.0654 ± 0.0062 | 0.0726 ± 0.0061 | 0.0816 ± 0.0020 | 0.0908 ± 0.0062 | 0.0927 [0.0548, 0.1312] | 0.100 [0.060, 0.139] |
| LightGBM (tuned) | 0.0803 ± 0.0078 | 0.0908 ± 0.0046 | 0.0962 ± 0.0076 | 0.0985 ± 0.0075 | 0.103 ± 0.004 | 0.0990 [0.0593, 0.1385] | 0.0954 [0.0600, 0.1319] |
| CatBoost | 0.0818 ± 0.0097 | 0.0853 ± 0.0025 | 0.0978 ± 0.0045 | 0.103 ± 0.001 | 0.0933 [0.0514, 0.1365] | – | – |
| Constant baseline | 0.0151 ± 0.0000 | 0.0151 ± 0.0000 | 0.0151 ± 0.0000 | 0.0151 ± 0.0000 | 0.0151 ± 0.0000 | 0.0151 [0.0102, 0.0208] | 0.0151 [0.0102, 0.0208] |
| _positives in training_ | 140 | 419 | 1,382 | 4,201 | 14,096 | 42,125 | 140,364 |
| _days with a positive_ | 100 | 195 | 334 | 453 | 526 | 545 | 547 |

**Cost per run**: median wall-clock fit + predict time; memory the run added at its peak (physical footprint on macOS; API models: the client side only); tokens charged for API models (≈: pre-run estimate, no measurement); n: completed seeds.

| Model | 10k | 30k | 100k | 300k | 1M | 3M | 10M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN-4 | 9.3 s · +0.0041 GB · 33.9k tokens · n=3 | 9.74 s · +0.0027 GB · 44.2k tokens · n=3 | 13.3 s · +0.0034 GB · 92.2k tokens · n=3 | 22.9 s · +0.036 GB · 335k tokens · n=2 | 1.17 min · +0.19 GB · 2.41M tokens · n=1 | 3.85 min · +0.77 GB · 2.41M tokens · n=1 | 21.7 min · +5.6 GB · 2.41M tokens · n=1 |
| TabPFN-3.5 | 1.71 min · +0 GB · 33.9k tokens · n=1 | – | 1.03 min · +0 GB · 92.2k tokens · n=1 | – | 30.4 min · +0.38 GB · 2.41M tokens · n=1 | – | – |
| LightGBM | 294 ms · +3.1e-05 GB · n=5 | 587 ms · +3.1e-05 GB · n=5 | 1.62 s · +3.1e-05 GB · n=5 | 2.4 s · +0.032 GB · n=3 | 5.34 s · +0.16 GB · n=2 | 12.5 s · +0.52 GB · n=1 | 40.2 s · +1.6 GB · n=1 |
| LightGBM (tuned) | 2.43 s · +0.0013 GB · n=5 | 7.04 s · +0.00021 GB · n=5 | 20.1 s · +0.00081 GB · n=5 | 35.6 s · +0.0065 GB · n=3 | 1.2 min · +0.074 GB · n=2 | 3.91 min · +0.47 GB · n=1 | 11 min · +1.6 GB · n=1 |
| CatBoost | 4.5 s · +0.00085 GB · n=3 | 16.4 s · +0.00079 GB · n=3 | 38.5 s · +0.0044 GB · n=3 | 1.54 min · +0.027 GB · n=2 | 4.02 min · +0.27 GB · n=1 | – | – |
| Constant baseline | 0 ms · +0 GB · n=5 | 0 ms · +0 GB · n=5 | 0.1 ms · +0 GB · n=5 | 0.1 ms · +0 GB · n=3 | 0.4 ms · +0 GB · n=2 | 1.1 ms · +0 GB · n=1 | 3.6 ms · +0 GB · n=1 |

**Sampling strategies**: PR-AUC, higher is better. `mean ± sd` over seeds; `value [low, high]`: a single run with its bootstrap CI over the test set only (seed-to-seed variation not included); **bold**: best in its column, only where it beats every other entry beyond the test-set noise (the paired bootstrap of the difference excludes zero; without saved replicates: its interval, min–max over seeds or that CI, clears every other one); –: no completed run.

| Model | Sampling | 300k |
| --- | --- | ---: |
| TabPFN-4 | uniform random | 0.109 ± 0.005 |
| TabPFN-4 | all positives + random negatives | 0.111 ± 0.008 |
| LightGBM | uniform random | 0.0816 ± 0.0020 |
| LightGBM | all positives + random negatives | 0.0950 ± 0.0070 |
| LightGBM (tuned) | uniform random | 0.0985 ± 0.0075 |
| CatBoost | uniform random | 0.103 ± 0.001 |

TabPFN-4 and TabPFN-3.5 ran through the Prior Labs API, which serves their Plus variants. All figures, paired comparisons, secondary metrics, the runs that failed or were skipped, and the experimental setup (hardware, timings, memory, versions, data checks, tokens): [results/summary.md](results/summary.md).
<!-- RESULTS:END -->

## Experimental setup

Sample sizes, seeds, hardware, timings, memory, tokens and how they were measured are generated
from `results/runs.csv` (one row per attempt) into
[results/summary.md](results/summary.md#experimental-setup) by `make report`.

## What is predicted

### Hard drives: will this drive fail within 30 days?

- **Data:** Backblaze's daily records of every drive in its data centers. Training draws on
  23.6M drive-days from 2026-04-08 to 2026-06-30. The test month is August 2026, with all
  2,161 positive rows (157 failing drives) and 100,000 sampled negatives. The negatives are
  weighted back to the true rate, so test metrics hold for the whole month.
- **Rare:** 0.11 % of the training rows are positive. A uniform 10k sample holds about a dozen
  positives, 10M about 11,000.
- **No overlap:** drives are split by serial number, so no test drive is ever in training. The
  training labels end before the test month begins.
- **28 features:** raw SMART counters (reallocated and pending sectors, error counts,
  temperature, …), their change over the past 7 days for the five failure indicators, age,
  capacity, model, manufacturer and data center.
- **More than 10M rows:** the pool holds more rows than TabPFN-4's context, so it is also a
  question which 10M to take: uniform, all positives plus negatives, the most recent, or as many
  drives as possible.

### Flights: two hours before departure

Every flight is predicted **2 hours before its scheduled departure** (`nowcast` in
`configs/flights.yaml`). By then the schedule is known, and so is what has happened at the
origin airport so far.

- **arr_delay** (regression): arrival delay in minutes. Cancelled and diverted flights have no
  arrival delay, so this task leaves them out.
- **cancelled** (classification): 1.4 % of the training pool, 1.5 % of the test month.
- **Data:** the training pool is a uniform sample of 10M of the 10.65M flights from June 2024 to
  November 2025. The test set is 100,000 flights of December 2025, the holiday season.
- **35 features:**
  - 19 come from the published schedule: calendar, days to the nearest US holiday, scheduled
    times, distance, carrier, airports, route, how busy the schedule is, and how many flights
    the route had in the training period.
  - 16 describe the origin airport at prediction time, from the other flights scheduled there
    in the 3 hours before it:
    - departures: how many were due, how many have not left yet (late or cancelled; a
      departure board cannot tell), and how long those have been waiting;
    - the mean and largest delay of the flights that left;
    - the same counts for the flight's own airline;
    - arrivals: how many were due, how many have not arrived, and the mean delay of those that
      did.
- **No look-ahead:** only departures and arrivals recorded before the prediction time count, and
  the cancellation flag is never read. Before it writes any data, the preparation recomputes the
  features of 3,000 flights after rewriting every later outcome at random, and stops if any value
  changes (`leakage_checks` in `meta.json`).
- **Without these 16 features** the schedule features carry almost no signal for December 2025.
  Free LightGBM runs at 1M rows gave a cancellation PR-AUC of 0.022 against 0.015 for a constant,
  and an arrival-delay R² of 0. The weather of the day decides most of it.

## Data

- **Hard drive data:** Backblaze Drive Stats, source: Backblaze,
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data. Backblaze asks users
  to cite it as the source and not to sell the data, so this repository does not redistribute it:
  `make data` downloads the quarterly archives and verifies them against the checksums in
  `configs/checksums/`.
- **Flight data:** US Bureau of Transportation Statistics, Reporting Carrier On-Time Performance
  (1987-present), https://www.transtats.bts.gov/. A work of the US government; downloaded the
  same way.

## Limitations

- **One seed from 1M rows up.** A TabPFN-4 run of that size costs 2.4M tokens, so the runs at
  1M, 3M and 10M ran once (LightGBM at 1M twice). Their intervals cover the test-set noise only,
  not the variation between seeds, which was large at small sizes (TabPFN-4 on hard drives at
  10k: sd 0.032 PR-AUC over three seeds).
- **Few failing drives in the test month.** August 2026 holds 157 failing drives (2,161
  positive rows). Single-run intervals on hard drives span about ±0.05 PR-AUC, so most
  differences between the large runs lie inside the noise. A longer test period would narrow
  them.
- **One test month per dataset.** August 2026 for hard drives, December 2025 (the holiday
  season) for flights. The results say nothing about other periods, or about how fast a model
  goes stale.
- **API timings are not hardware-matched.** TabPFN-4 and TabPFN-3.5 ran on Prior Labs' servers
  as the Plus variants the API serves; the server hardware is not disclosed, and the times
  include upload, queueing and network. The baselines ran on one Apple M4 Pro machine. Read the
  times as what a user waits for, not as the speed of the models.
- **Limited baselines.** Tuned LightGBM tried 12 candidates from a search space fixed in
  advance; a larger search might do better. CatBoost ran up to 1M rows only, TabPFN-3.5 at 10k,
  100k and 1M with one seed each.
- **Sampling strategies.** TabPFN-4 tried them at a few sizes only. The strategy that got the
  TabPFN-4 run at 10M (spread over drives) was picked after free LightGBM runs, so that
  comparison is not independent of them.
- **Weak signal for flights.** Every model explains less than 9% of the arrival-delay variance,
  and the differences between models there are below a minute of RMSE.
- **No failed runs to report.** All 326 runs completed. `results/runs.csv` keeps every attempt,
  including the "started" row written before each paid request.
