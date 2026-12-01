"""advent.data.synthetic: layout, dtypes, leakage-free splits, determinism."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advent.config import ConfigError
from advent.data import synthetic
from advent.schema import (
    CATEGORIES_FILE,
    META_FILE,
    ROW_ID,
    TEST_FILE,
    TEST_WEIGHT,
    TRAIN_POOL_FILE,
    DatasetMeta,
)

PARAMS = {
    "source": "synthetic",
    "n_train_pool": 20_000,
    "n_test": 4_000,
    "n_groups": 500,
    "positive_rate": 0.02,
    "n_numeric": 5,
    "n_categorical": 3,
    "seed": 3,
}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, DatasetMeta]:
    out = tmp_path_factory.mktemp("synthetic")
    return out, synthetic.prepare(PARAMS, out, out, "toy")


def read(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(out / TRAIN_POOL_FILE), pd.read_parquet(out / TEST_FILE)


def test_layout_and_meta(prepared: tuple[Path, DatasetMeta]) -> None:
    out, meta = prepared
    assert {p.name for p in out.iterdir()} == {
        TRAIN_POOL_FILE,
        TEST_FILE,
        META_FILE,
        CATEGORIES_FILE,
    }
    assert DatasetMeta.load(out / META_FILE) == meta
    assert meta.name == "toy" and meta.source == "synthetic"
    assert meta.params == PARAMS
    assert meta.features == ["x0", "x1", "x2", "x3", "x4", "c0", "c1", "c2"]
    assert meta.categorical == ["c0", "c1", "c2"]
    assert meta.targets == {"y_cls": "classification", "y_reg": "regression"}
    assert (meta.time_col, meta.group_col, meta.cluster_col) == ("t", "g", "g")
    assert (meta.train_pool_rows, meta.test_rows) == (20_000, 4_000)
    assert meta.leakage_checks and all(meta.leakage_checks.values())
    assert meta.train_period[1] < meta.test_period[0]


def test_dtypes_and_codes(prepared: tuple[Path, DatasetMeta]) -> None:
    out, meta = prepared
    train, test = read(out)
    categories = json.loads((out / CATEGORIES_FILE).read_text())
    for frame in (train, test):
        assert frame[ROW_ID].dtype == np.int64
        assert all(frame[c].dtype == np.float32 for c in meta.features if c.startswith("x"))
        assert all(frame[c].dtype == np.int32 for c in meta.categorical)
        assert frame["y_cls"].dtype == np.int8 and set(frame["y_cls"].unique()) == {0, 1}
        assert frame["y_reg"].dtype == np.float32
        for column in meta.categorical:
            assert frame[column].between(-1, len(categories[column]) - 1).all()
    assert test[TEST_WEIGHT].dtype == np.float32 and (test[TEST_WEIGHT] == 1).all()
    assert pd.concat([train[ROW_ID], test[ROW_ID]]).is_unique
    assert train["x1"].isna().any() and (train["c1"] == -1).any()  # missing values exist


def test_splits_do_not_leak(prepared: tuple[Path, DatasetMeta]) -> None:
    out, _ = prepared
    train, test = read(out)
    assert not set(train["g"]) & set(test["g"])
    assert pd.to_datetime(test["t"]).min() > pd.to_datetime(train["t"]).max()


def test_rare_positives_and_regression_target(prepared: tuple[Path, DatasetMeta]) -> None:
    out, meta = prepared
    train, _ = read(out)
    rate = train["y_cls"].mean()
    assert 0.012 < rate < 0.03  # calibrated to positive_rate 0.02
    assert meta.positive_rate["y_cls"]["train_pool"] == pytest.approx(rate)
    assert train["y_reg"].isna().to_numpy().tolist() == (train["y_cls"] == 1).tolist()


def test_rows_are_ordered_by_date_then_group(prepared: tuple[Path, DatasetMeta]) -> None:
    out, _ = prepared
    train, _ = read(out)
    keys = list(zip(pd.to_datetime(train["t"]), train["g"], strict=True))
    assert keys == sorted(keys)
    assert (train[ROW_ID].to_numpy() == np.arange(len(train))).all()


def test_deterministic_for_a_seed(tmp_path: Path, prepared: tuple[Path, DatasetMeta]) -> None:
    out, _ = prepared
    synthetic.prepare(PARAMS, tmp_path, tmp_path, "toy")
    for name in (TRAIN_POOL_FILE, TEST_FILE, CATEGORIES_FILE):
        assert (tmp_path / name).read_bytes() == (out / name).read_bytes()
    other = tmp_path / "other"
    synthetic.prepare({**PARAMS, "seed": 4}, other, other, "toy")
    assert not read(other)[0].equals(read(out)[0])


def test_rejects_bad_parameters(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown parameters"):
        synthetic.prepare({**PARAMS, "n_rows": 5}, tmp_path, tmp_path, "toy")
    with pytest.raises(ConfigError, match="positive_rate"):
        synthetic.prepare({**PARAMS, "positive_rate": 0}, tmp_path, tmp_path, "toy")


def test_defaults_and_no_categoricals(tmp_path: Path) -> None:
    meta = synthetic.prepare(
        {"source": "synthetic", "n_train_pool": 500, "n_test": 100, "n_categorical": 0},
        tmp_path,
        tmp_path,
        "toy",
    )
    assert meta.categorical == [] and len(meta.features) == synthetic.DEFAULTS["n_numeric"]
    assert synthetic.download({}, tmp_path) == []
