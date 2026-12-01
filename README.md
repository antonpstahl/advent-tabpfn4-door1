# Advent of TabPFN-4 · Door 1: needles in a 10-million-row haystack

> Work in progress. Results, figures and the video link are added as the runs finish.

**Question.** When the event you want to predict is rare (a hard drive about to fail, a flight
about to be cancelled), a 100k-row sample holds only a few examples of it. TabPFN-4 takes up to
10 million rows in a single context. What does that buy compared with smaller samples,
TabPFN-3.5 and gradient boosting, and what does it cost in time and tokens?

## Reproduce

```bash
make smoke   # offline, synthetic data, about a minute: checks that the pipeline runs
make quick   # one month of real flight data, small sample sizes, a few minutes on a laptop
make all     # everything: download, prepare, all runs, figures, report
```

`make smoke` and `make quick` write to `results/checks/` (not committed) and leave the results
below untouched.

Requires [uv](https://docs.astral.sh/uv/); on macOS, LightGBM also needs OpenMP
(`brew install libomp`). TabPFN runs use the Prior Labs API and spend tokens
from your account, so they only start with `PRIOR_LABS_API_KEY` and `ADVENT_ALLOW_API=1` in
`.env` (see `.env.example`); otherwise they are skipped, not failed. Before spending anything,
`advent run --config <config> --dry-run` lists the planned runs with the server's free token
quote for each.

Code: Apache-2.0 (see `LICENSE`).

## Results

<!-- RESULTS:START -->
_No runs yet._
<!-- RESULTS:END -->

## Experimental setup

Sample sizes, seeds, hardware, timings and how they were measured are generated from
`results/runs.csv` (one row per run).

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
