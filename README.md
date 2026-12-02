# Advent of TabPFN-4 · Door 1: needles in a 10-million-row haystack

> Work in progress. Results, figures and the video link are added as the runs finish.

**Question.** When the event you want to predict is rare (a hard drive about to fail, a flight
about to be cancelled), a 100k-row sample holds only a few examples of it. TabPFN-4 takes up to
10 million rows in a single context. What does that buy compared with smaller samples,
TabPFN-3.5 and gradient boosting, and what does it cost in time and tokens?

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
- By the server's quotes of 2026-12-01, `make all` costs about 32.8M tokens (flights 21.5M,
  Backblaze 11.2M), a TabPFN-4 run with 1M rows or more about 2.4M, and `make quick` about 0.2M
  when the API is allowed (recorded in `results/checks/runs.csv`, outside the budget below).
  The configs refuse a run quoted above 2.6M tokens and stop at 38M in total (`budget:` in
  `configs/*.yaml`).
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
_No runs yet._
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

Filled in once there are results to be honest about.
