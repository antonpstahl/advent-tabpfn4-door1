"""Training-set sampling strategies.

sample_indices(pool_size, n, seed, strategy, *, y=None, time=None, groups=None, max_pos_frac=0.5)
    -> np.ndarray of sorted, unique int64 positions into the pool (length n).
    Deterministic for fixed arguments and NESTED: for a fixed pool, seed and strategy, the sample
    of size n1 is a subset of the sample of size n2 whenever n1 < n2. This makes learning curves
    compare sizes, not different random draws.
    Raises ValueError if n < 1, n > pool_size, or an array the strategy needs is missing.

Strategies
    uniform       simple random sample.
    case_control  needs binary y: up to ceil(n * max_pos_frac) positives (all of them if fewer
                  exist), the rest random negatives. Shifts the class prior; the runner corrects
                  predicted probabilities with advent.metrics.prior_correction.
    recent        needs time: the n most recent rows (ties broken randomly by seed).
    spread        needs groups: as many distinct groups as possible (one random row per group
                  first, then a second row per group, and so on). Months play no part, so this
                  is not "one sample per drive and month" (PLAN question 5 (d)): the 23.6M-row
                  Backblaze pool has only 850,330 (drive, month) pairs, too few for 1M or 10M
                  rows. Shifts the class prior when group size and outcome are related: on
                  Backblaze failing drives leave the data and have few rows, so they come first
                  (expected positive rate 2.8x uniform at 1M, with 3 rows per drive, and 1.8x at
                  10M, with 35, where it is close to uniform otherwise). The runner corrects it
                  like case_control's.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

STRATEGIES = ("uniform", "case_control", "recent", "spread")


def sample_indices(
    pool_size: int,
    n: int,
    seed: int,
    strategy: str = "uniform",
    *,
    y: np.ndarray | None = None,
    time: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    max_pos_frac: float = 0.5,
) -> np.ndarray:
    """Sorted int64 positions of a nested, seeded sample of n rows from a pool of pool_size.

    Every strategy except case_control ranks the whole pool once and takes the first n rows of
    that ranking, which makes the samples nested. Sort keys are made unique, so the result does
    not depend on the sorting algorithm. Cost: O(pool_size log pool_size).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown sampling strategy {strategy!r}; known: {list(STRATEGIES)}")
    if not 1 <= n <= pool_size:
        raise ValueError(f"n must be between 1 and the pool size {pool_size:,}, got {n:,}")
    rng = np.random.default_rng(seed)
    if strategy == "uniform":
        chosen = rng.permutation(pool_size)[:n]
    elif strategy == "case_control":
        chosen = _case_control(_required(y, "y", strategy, pool_size), n, max_pos_frac, rng)
    elif strategy == "recent":
        chosen = _recent_first(_required(time, "time", strategy, pool_size), rng)[:n]
    else:
        chosen = _spread_out(_required(groups, "groups", strategy, pool_size), rng)[:n]
    return np.sort(chosen).astype(np.int64, copy=False)


def _required(values: np.ndarray | None, name: str, strategy: str, pool_size: int) -> np.ndarray:
    if values is None:
        raise ValueError(f"Sampling strategy {strategy!r} needs `{name}`")
    if len(values) != pool_size:
        raise ValueError(f"`{name}` has {len(values):,} entries, the pool has {pool_size:,}")
    return values


def _codes(values: np.ndarray, name: str, sort: bool = False) -> tuple[np.ndarray, int]:
    """Integer codes 0..k-1 of the distinct values (ordered by value if sort) and k."""
    codes, uniques = pd.factorize(values, sort=sort)
    if (codes < 0).any():
        raise ValueError(f"`{name}` contains missing values")
    return codes, len(uniques)


def _case_control(
    y: np.ndarray, n: int, max_pos_frac: float, rng: np.random.Generator
) -> np.ndarray:
    """Prefixes of seeded permutations of the positives and of the negatives.

    n_pos(n) = min(P, ceil(n * max_pos_frac)) never decreases as n grows, and neither does
    n_neg(n) = n - n_pos(n): ceil(x + f) <= ceil(x) + 1 for f <= 1, so n_pos grows by at most
    one when n grows by one. Hence the samples are nested.
    """
    if not 0 < max_pos_frac <= 1:
        raise ValueError(f"max_pos_frac must be in (0, 1], got {max_pos_frac}")
    y = np.asarray(y)
    is_pos = y == 1
    if not (is_pos | (y == 0)).all():
        raise ValueError("Sampling strategy 'case_control' needs a binary 0/1 target `y`")
    positives = rng.permutation(np.flatnonzero(is_pos))
    negatives = rng.permutation(np.flatnonzero(~is_pos))
    n_pos = min(len(positives), math.ceil(n * max_pos_frac))
    n_neg = n - n_pos
    if n_neg > len(negatives):
        raise ValueError(
            f"case_control: n={n:,} with {n_pos:,} positives needs {n_neg:,} negatives, "
            f"but the pool has only {len(negatives):,}"
        )
    return np.concatenate([positives[:n_pos], negatives[:n_neg]])


def _recent_first(time: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """All positions, most recent first; rows with equal time in seeded random order."""
    rank, n_times = _codes(time, "time", sort=True)  # 0 = oldest; works for any sortable dtype
    tie_break = rng.permutation(len(rank))
    return np.argsort((n_times - 1 - rank) * len(rank) + tie_break)  # keys are unique


def _spread_out(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """All positions ordered by (rank of the row within its group, group), both seeded.

    The first rows are one random row of every group (groups in random order), then a second row
    of every group that has one, and so on.
    """
    codes, n_groups = _codes(groups, "groups")
    n = len(codes)
    # Rows grouped by code (0, 1, ...), in random order inside each group.
    by_group = np.argsort(codes * n + rng.permutation(n))
    sorted_codes = codes[by_group]
    group_start = np.flatnonzero(np.diff(sorted_codes, prepend=-1))  # indexed by code
    rank_in_group = np.arange(n) - group_start[sorted_codes]
    group_order = rng.permutation(n_groups)
    return by_group[np.argsort(rank_in_group * n_groups + group_order[sorted_codes])]
