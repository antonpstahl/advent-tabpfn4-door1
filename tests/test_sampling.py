import datetime
import math

import numpy as np
import pytest

from advent.sampling import STRATEGIES, sample_indices

POOL = 5_000
SIZES = [1, 2, 3, 10, 99, 100, 101, 640, 1_000, 2_500, 4_321, 4_999, 5_000]
SEEDS = [0, 1, 2, 17]


@pytest.fixture(scope="module")
def arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    return {
        "y": (rng.random(POOL) < 0.05).astype(np.int8),
        # 60 distinct days: many ties, so the tie-breaking matters
        "time": np.datetime64("2025-01-01") + rng.integers(0, 60, POOL).astype("timedelta64[D]"),
        # 1 to 11 rows per group, like drives that report on different numbers of days
        "groups": rng.permutation(np.repeat(np.arange(1_000), rng.integers(1, 12, 1_000)))[:POOL],
    }


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_samples_are_sorted_unique_and_nested(strategy, seed, arrays):
    previous = np.array([], dtype=np.int64)
    for n in SIZES:
        idx = sample_indices(POOL, n, seed, strategy, **arrays)
        assert idx.dtype == np.int64
        assert len(idx) == n
        assert np.all(np.diff(idx) > 0)
        assert idx[0] >= 0 and idx[-1] < POOL
        assert np.isin(previous, idx).all(), f"{strategy}: sample of {len(previous)} not in {n}"
        previous = idx


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_deterministic_and_seed_dependent(strategy, arrays):
    first = sample_indices(POOL, 700, 5, strategy, **arrays)
    again = sample_indices(POOL, 700, 5, strategy, **arrays)
    other = sample_indices(POOL, 700, 6, strategy, **arrays)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_full_pool_is_every_row(arrays):
    for strategy in STRATEGIES:
        np.testing.assert_array_equal(
            sample_indices(POOL, POOL, 3, strategy, **arrays), np.arange(POOL)
        )


@pytest.mark.parametrize(
    ("strategy", "missing"), [("case_control", "y"), ("recent", "time"), ("spread", "groups")]
)
def test_strategies_require_their_array(strategy, missing, arrays):
    given = {key: value for key, value in arrays.items() if key != missing}
    with pytest.raises(ValueError, match=missing):
        sample_indices(POOL, 10, 0, strategy, **given)
    with pytest.raises(ValueError, match="entries"):
        sample_indices(POOL, 10, 0, strategy, **{**given, missing: arrays[missing][:-1]})


@pytest.mark.parametrize("n", [0, -1, POOL + 1])
def test_invalid_sizes(n):
    with pytest.raises(ValueError, match="between 1 and"):
        sample_indices(POOL, n, 0)


def test_unknown_strategy():
    with pytest.raises(ValueError, match="Unknown sampling strategy"):
        sample_indices(POOL, 10, 0, "stratified")


@pytest.mark.parametrize("max_pos_frac", [0.05, 0.1, 1 / 3, 0.5, 0.9, 1.0])
def test_case_control_positive_counts_and_nesting_for_every_n(max_pos_frac):
    rng = np.random.default_rng(0)
    y = (rng.random(1_000) < 0.2).astype(np.int8)
    n_positives = int(y.sum())
    previous = np.array([], dtype=np.int64)
    for n in range(1, 801):  # larger n would need more negatives than the pool has (~800)
        idx = sample_indices(len(y), n, 4, "case_control", y=y, max_pos_frac=max_pos_frac)
        assert y[idx].sum() == min(n_positives, math.ceil(n * max_pos_frac))
        assert np.isin(previous, idx).all()
        previous = idx


def test_case_control_takes_all_positives_when_they_are_rare(arrays):
    y = arrays["y"]
    idx = sample_indices(POOL, 2_000, 0, "case_control", y=y, max_pos_frac=0.5)
    assert y[idx].sum() == y.sum()


def test_case_control_errors():
    y = np.r_[np.ones(80), np.zeros(20)].astype(np.int8)
    with pytest.raises(ValueError, match="negatives"):
        sample_indices(100, 100, 0, "case_control", y=y, max_pos_frac=0.5)
    with pytest.raises(ValueError, match="binary"):
        sample_indices(100, 10, 0, "case_control", y=np.linspace(0, 1, 100))
    with pytest.raises(ValueError, match="max_pos_frac"):
        sample_indices(100, 10, 0, "case_control", y=y, max_pos_frac=0.0)


def test_recent_takes_the_latest_rows_and_breaks_ties_by_seed(arrays):
    time = arrays["time"]
    picked = {}
    for seed in (0, 1):
        idx = sample_indices(POOL, 1_000, seed, "recent", time=time)
        rest = np.setdiff1d(np.arange(POOL), idx)
        assert time[idx].min() >= time[rest].max()
        picked[seed] = idx
    # 1,000 rows end inside a day, so the two seeds pick different rows of that day
    assert not np.array_equal(picked[0], picked[1])


def test_recent_accepts_python_dates_and_rejects_missing_times(arrays):
    dates = np.array([d.item() for d in arrays["time"]], dtype=object)
    assert isinstance(dates[0], datetime.date)
    np.testing.assert_array_equal(
        sample_indices(POOL, 300, 0, "recent", time=dates),
        sample_indices(POOL, 300, 0, "recent", time=arrays["time"]),
    )
    time = arrays["time"].copy()
    time[10] = np.datetime64("NaT", "D")
    with pytest.raises(ValueError, match="missing"):
        sample_indices(POOL, 300, 0, "recent", time=time)


def test_spread_covers_groups_evenly(arrays):
    groups = arrays["groups"]
    sizes = np.bincount(groups)
    n_groups = int((sizes > 0).sum())
    for n in (50, n_groups, n_groups + 1, 2_000, 4_000):
        counts = np.bincount(groups[sample_indices(POOL, n, 9, "spread", groups=groups)])
        counts = np.pad(counts, (0, len(sizes) - len(counts)))
        if n <= n_groups:
            assert counts.max() == 1 and counts.sum() == n
        # Every group has min(size, level) or min(size, level + 1) rows for one level.
        level = int(np.sort(counts[sizes > counts])[0]) if (sizes > counts).any() else sizes.max()
        assert np.all(counts >= np.minimum(sizes, level))
        assert np.all(counts <= np.minimum(sizes, level + 1))


def test_spread_accepts_string_groups_and_rejects_missing():
    groups = np.array([f"serial-{i % 37}" for i in range(500)], dtype=object)
    idx = sample_indices(500, 37, 0, "spread", groups=groups)
    assert len(set(groups[idx])) == 37
    groups[3] = None
    with pytest.raises(ValueError, match="missing"):
        sample_indices(500, 37, 0, "spread", groups=groups)
