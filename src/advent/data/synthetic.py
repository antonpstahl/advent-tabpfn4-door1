"""Synthetic dataset in the prepared layout, for offline tests and `make smoke`.

Implements the source contract of advent.data.get_source.

Config (`dataset` section), see configs/smoke.yaml; the values shown are the defaults:
    source: synthetic
    n_train_pool: 200000
    n_test: 20000
    n_groups: 5000            # entities (like drives); rows of a group are correlated
    positive_rate: 0.01       # rare positives, like drive failures
    n_numeric: 8
    n_categorical: 2
    seed: 0

Generative model. Every group has a latent risk and a fixed category c0 (like a drive model).
Rows have standard-normal numeric features x0.. (x0 partly reveals the group's risk, x1 is 10%
missing) and per-row categories c1.. (3% missing, code -1). The log-odds of y_cls combine linear
feature effects, one interaction, category effects, the group risk and an upward time trend; the
intercept is calibrated so that the train pool has `positive_rate` positives. y_reg is a noisy
function of the same signal and undefined (NaN) for positive rows, like the arrival delay of a
cancelled flight.

Targets: y_cls (classification), y_reg (regression).
time_col = "t" (dates); group_col = "g"; cluster_col = "g". The test set uses groups that do not
appear in the train pool and later dates, mirroring the real datasets. Rows are ordered by date,
then group, so ROW_IDs are deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import ConfigError
from .common import LeakageError
from ..schema import (
    CATEGORIES_FILE,
    META_FILE,
    ROW_ID,
    TEST_FILE,
    TEST_WEIGHT,
    TRAIN_POOL_FILE,
    DatasetMeta,
)

PREP_VERSION = 1  # bump when prepare writes different data for the same params
DEFAULTS: dict[str, Any] = {
    "n_train_pool": 200_000,
    "n_test": 20_000,
    "n_groups": 5_000,
    "positive_rate": 0.01,
    "n_numeric": 8,
    "n_categorical": 2,
    "seed": 0,
}
TIME_COL = "t"
GROUP_COL = "g"
TARGETS = {"y_cls": "classification", "y_reg": "regression"}
START = np.datetime64("2025-01-01", "D")
TRAIN_DAYS = 180  # the train pool covers START .. START + 179 days
TEST_DAYS = 30  # the test set covers the 30 days after that
GROUP_LEVELS = 12  # categories of c0, a fixed property of each group
ROW_LEVELS = 5  # categories of c1, c2, ...


def download(params: dict, raw_dir: Path) -> list[Path]:
    """Nothing to download: the data is generated."""
    return []


def prepare(params: dict, raw_dir: Path, out_dir: Path, name: str) -> DatasetMeta:
    """Generate the dataset into out_dir and return its DatasetMeta (written last)."""
    settings = _settings(params)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / META_FILE).unlink(missing_ok=True)  # an interrupted rebuild must not look prepared

    rng = np.random.default_rng(settings["seed"])
    n_train, n_test, n_groups = (settings[k] for k in ("n_train_pool", "n_test", "n_groups"))
    n_test_groups = min(n_groups - 1, max(1, round(n_groups * n_test / (n_train + n_test))))
    split = n_groups - n_test_groups  # groups [0, split) are train-only, the rest test-only
    world = _world(rng, settings)
    train, train_signal = _rows(rng, world, n_train, (0, split), (0, TRAIN_DAYS))
    test, test_signal = _rows(
        rng, world, n_test, (split, n_groups), (TRAIN_DAYS, TRAIN_DAYS + TEST_DAYS)
    )

    intercept = _intercept(train_signal, settings["positive_rate"])
    _add_targets(rng, train, train_signal, intercept, first_row_id=0)
    _add_targets(rng, test, test_signal, intercept, first_row_id=n_train)
    test[TEST_WEIGHT] = np.ones(n_test, dtype=np.float32)

    categorical = [f"c{j}" for j in range(settings["n_categorical"])]
    features = [f"x{j}" for j in range(settings["n_numeric"])] + categorical
    checks = {
        "groups_disjoint": not np.intersect1d(train[GROUP_COL], test[GROUP_COL]).size,
        "test_after_train": bool(test[TIME_COL].min() > train[TIME_COL].max()),
        "no_targets_or_ids_in_features": not {*TARGETS, TIME_COL, GROUP_COL, ROW_ID} & {*features},
    }
    failed = [check for check, passed in checks.items() if not passed]
    if failed:
        raise LeakageError(f"synthetic: leakage checks failed: {failed}")

    columns = [ROW_ID, TIME_COL, GROUP_COL, *features, *TARGETS]
    _write(train, columns, out_dir / TRAIN_POOL_FILE)
    _write(test, [*columns, TEST_WEIGHT], out_dir / TEST_FILE)
    labels = {col: [f"{col}_{k}" for k in range(_levels(j))] for j, col in enumerate(categorical)}
    (out_dir / CATEGORIES_FILE).write_text(json.dumps(labels, indent=2) + "\n")

    meta = DatasetMeta(
        name=name,
        source="synthetic",
        features=features,
        categorical=categorical,
        targets=dict(TARGETS),
        time_col=TIME_COL,
        group_col=GROUP_COL,
        cluster_col=GROUP_COL,
        train_pool_rows=n_train,
        test_rows=n_test,
        train_period=_period(train[TIME_COL]),
        test_period=_period(test[TIME_COL]),
        positive_rate={
            "y_cls": {
                "train_pool": float(train["y_cls"].mean()),
                "test_weighted": float(np.average(test["y_cls"], weights=test[TEST_WEIGHT])),
            }
        },
        leakage_checks=checks,
        params=params,
        prep_version=PREP_VERSION,
        notes=[
            f"Synthetic data (advent.data.synthetic, seed {settings['seed']}) for tests and "
            "`make smoke`; not a real dataset."
        ],
    )
    meta.save(out_dir / META_FILE)
    return meta


def _settings(params: dict) -> dict[str, Any]:
    """Defaults merged with params; unknown keys and impossible values are config errors."""
    unknown = sorted(set(params) - set(DEFAULTS) - {"source"})
    if unknown:
        raise ConfigError(f"synthetic: unknown parameters {unknown}; known: {sorted(DEFAULTS)}")
    settings = {**DEFAULTS, **{k: v for k, v in params.items() if k != "source"}}
    valid = {
        "n_train_pool": settings["n_train_pool"] >= 1,
        "n_test": settings["n_test"] >= 1,
        "n_groups": settings["n_groups"] >= 2,
        "positive_rate": 0 < settings["positive_rate"] < 1,
        "n_numeric": settings["n_numeric"] >= 1,
        "n_categorical": settings["n_categorical"] >= 0,
    }
    invalid = [key for key, ok in valid.items() if not ok]
    if invalid:
        raise ConfigError(f"synthetic: invalid values for {invalid}")
    return settings


def _levels(j: int) -> int:
    """Number of categories of column c<j>."""
    return GROUP_LEVELS if j == 0 else ROW_LEVELS


def _world(rng: np.random.Generator, settings: dict[str, Any]) -> dict[str, Any]:
    """Group latents and effect sizes, shared by the train pool and the test set."""
    n_groups = settings["n_groups"]
    zipf = 1.0 / np.arange(1, GROUP_LEVELS + 1)  # a few common levels, a long tail
    return {
        "risk": rng.normal(0.0, 1.0, n_groups),
        "level": rng.choice(GROUP_LEVELS, n_groups, p=zipf / zipf.sum()).astype(np.int32),
        "weights": rng.normal(0.0, 0.5, settings["n_numeric"]),
        "effects": [
            rng.normal(0.0, 0.6 if j == 0 else 0.4, _levels(j))
            for j in range(settings["n_categorical"])
        ],
    }


def _rows(
    rng: np.random.Generator,
    world: dict[str, Any],
    n: int,
    groups: tuple[int, int],
    days: tuple[int, int],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Columns of n rows (sorted by date, then group) and their signal (log-odds - intercept)."""
    group = rng.integers(*groups, n).astype(np.int32)
    day = rng.integers(*days, n)
    order = np.lexsort((group, day))
    group, day = group[order], day[order]
    risk = world["risk"][group]

    x = rng.standard_normal((len(world["weights"]), n), dtype=np.float32)  # one row per feature
    x[0] = 0.6 * risk + 0.8 * x[0]
    if len(x) > 1:
        x[1, rng.random(n) < 0.1] = np.nan
    n_categorical = len(world["effects"])
    codes = [world["level"][group]] if n_categorical else []
    codes += [
        np.where(rng.random(n) < 0.03, -1, rng.integers(0, ROW_LEVELS, n)).astype(np.int32)
        for _ in range(n_categorical - 1)
    ]

    observed = np.nan_to_num(x)  # missing values carry no signal
    signal = world["weights"] @ observed + 0.8 * risk + 0.6 * day / TRAIN_DAYS
    if len(x) > 1:
        signal += 0.5 * observed[0] * observed[1]
    for effects, code in zip(world["effects"], codes, strict=True):
        signal += np.where(code >= 0, effects[code], 0.0)

    columns = {TIME_COL: START + day, GROUP_COL: group}
    columns.update({f"x{j}": values for j, values in enumerate(x)})
    columns.update({f"c{j}": code for j, code in enumerate(codes)})
    return columns, signal


def _intercept(signal: np.ndarray, rate: float) -> float:
    """Intercept b with mean(sigmoid(b + signal)) == rate, found by bisection."""
    low, high = -40.0, 40.0
    for _ in range(50):
        mid = (low + high) / 2
        if np.mean(1.0 / (1.0 + np.exp(-(mid + signal)))) > rate:
            high = mid
        else:
            low = mid
    return (low + high) / 2


def _add_targets(
    rng: np.random.Generator,
    columns: dict[str, np.ndarray],
    signal: np.ndarray,
    intercept: float,
    first_row_id: int,
) -> None:
    """Draw y_cls and y_reg (NaN where y_cls is 1) and number the rows."""
    n = len(signal)
    positive = rng.random(n) < 1.0 / (1.0 + np.exp(-(intercept + signal)))
    y_reg = 10.0 + 4.0 * signal + rng.normal(0.0, 3.0, n)
    y_reg[positive] = np.nan
    columns["y_cls"] = positive.astype(np.int8)
    columns["y_reg"] = y_reg.astype(np.float32)
    columns[ROW_ID] = np.arange(first_row_id, first_row_id + n, dtype=np.int64)


def _write(columns: dict[str, np.ndarray], names: list[str], path: Path) -> None:
    """Parquet with NaN stored as null (as DuckDB writes missing values) and dates as date32."""
    table = pa.table({name: pa.array(columns[name], from_pandas=True) for name in names})
    pq.write_table(table, path)


def _period(dates: np.ndarray) -> list[str]:
    """[first, last] ISO dates."""
    return [str(dates.min()), str(dates.max())]
