import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from advent import models, models_tabpfn
from advent.metrics import compute_metrics
from advent.models import BaseModel, available_models, get_model

CATS = ["small_cat", "big_cat"]
FAST_LGB = {"num_threads": 2, "early_stopping_round": 20}
PARAMS = {  # small budgets keep the tests fast
    "prior": {},
    "lightgbm": FAST_LGB,
    "lightgbm_tuned": {**FAST_LGB, "n_trials": 3},
    "hgb": {"learning_rate": 0.1, "max_iter": 100, "n_iter_no_change": 10},
}
TASKS = ("classification", "regression")
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None


def make_data(n: int, seed: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Float32 numerics with NaN, int32 category codes with -1 = missing, both target types."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"x{i}": rng.normal(size=n).astype(np.float32) for i in range(4)})
    X.loc[rng.random(n) < 0.1, "x1"] = np.nan
    X["small_cat"] = rng.integers(-1, 12, n).astype(np.int32)
    X["big_cat"] = rng.integers(0, 600, n).astype(np.int32)  # too many codes for native hgb
    effect = np.where(X["small_cat"].to_numpy() % 3 == 0, 2.0, -1.0)  # not monotone in the code
    signal = 1.5 * X["x0"].to_numpy() + effect
    y_cls = (rng.random(n) < 1 / (1 + np.exp(-(signal - 1.0)))).astype(np.int8)
    y_reg = (2 * signal + rng.normal(size=n)).astype(np.float32)
    return X, {"classification": y_cls, "regression": y_reg}


@pytest.fixture(scope="module")
def data():
    X, y = make_data(2_500, seed=0)
    X_test, y_test = make_data(1_000, seed=1)
    return X, y, X_test, y_test


def fit(name, task_type, data, seed=0, **extra) -> BaseModel:
    X, y, _, _ = data
    return get_model(name, task_type, {**PARAMS[name], **extra}, seed).fit(X, y[task_type], CATS)


@pytest.mark.parametrize("task_type", TASKS)
@pytest.mark.parametrize("name", list(PARAMS))
def test_fit_predict(name, task_type, data):
    X, y, X_test, y_test = data
    model = get_model(name, task_type, PARAMS[name], seed=0)
    assert model.name == name and model.backend == "local"
    assert model.fit(X, y[task_type], CATS) is model
    pred = model.predict(X_test)
    assert pred.dtype == np.float64 and pred.shape == (len(X_test),)
    assert np.isfinite(pred).all()
    if task_type == "classification":
        assert ((pred >= 0) & (pred <= 1)).all()
    scores = compute_metrics(task_type, y_test[task_type], pred)
    if name == "prior":
        np.testing.assert_allclose(pred, np.mean(y[task_type], dtype=np.float64))
    elif task_type == "classification":
        assert scores["roc_auc"] > 0.8
    else:
        assert scores["r2"] > 0.8
    assert model.version().split()[0] in {"advent", "lightgbm", "scikit-learn"}
    assert model.last_usage_tokens() is None
    json.dumps(model.info())  # logged as JSON in runs.csv


@pytest.mark.parametrize("name", ["lightgbm", "lightgbm_tuned", "hgb"])
def test_seed_determines_predictions(name, data):
    X_test = data[2]
    first = fit(name, "classification", data, seed=1).predict(X_test)
    np.testing.assert_array_equal(first, fit(name, "classification", data, seed=1).predict(X_test))
    assert not np.array_equal(first, fit(name, "classification", data, seed=2).predict(X_test))


def test_lightgbm_gets_the_categorical_columns(data):
    model = fit("lightgbm", "classification", data)
    assert model.info()["categorical_feature"] == CATS
    infos = model._booster.dump_model()["feature_infos"]
    assert infos["x0"]["values"] == []  # numeric
    # categorical: the codes seen in training, plus -1, LightGBM's marker for missing values
    assert set(infos["small_cat"]["values"]) == set(range(-1, 12))


def test_hgb_uses_native_categories_only_below_255_codes(data):
    model = fit("hgb", "classification", data)
    assert model.info()["categorical_features"] == ["small_cat"]
    assert model._estimator.is_categorical_.tolist() == [False] * 4 + [True, False]


@pytest.mark.parametrize("name", ["lightgbm", "hgb"])
def test_negative_codes_are_missing_like_unseen_codes(name, data):
    model = fit(name, "classification", data)
    X_test = data[2]
    missing, other_missing, unseen = (
        model.predict(X_test.assign(small_cat=np.int32(code))) for code in (-1, -7, 200)
    )
    assert np.isfinite(missing).all()
    np.testing.assert_array_equal(missing, other_missing)
    np.testing.assert_array_equal(missing, unseen)


def test_threads_grow_with_the_training_sample(monkeypatch, data):
    monkeypatch.setattr(models, "_physical_cores", lambda: 8)
    sizes = (1, 99_999, 100_000, 350_000, 10_000_000)
    assert [models._threads(n) for n in sizes] == [1, 1, 1, 3, 8]
    X, y, _, _ = data  # 2,500 rows: one thread
    lightgbm = get_model("lightgbm", "classification", {"early_stopping_round": 20})
    assert lightgbm.fit(X, y["classification"], CATS).info()["num_threads"] == 1
    assert fit("hgb", "classification", data).info()["threads"] == 1


def test_lightgbm_predict_checks_the_columns(data):
    model = fit("lightgbm", "regression", data)
    with pytest.raises(ValueError, match="same feature columns"):
        model.predict(data[2][data[2].columns[::-1]])


def test_lightgbm_tuned_records_the_search(data):
    model = fit("lightgbm_tuned", "regression", data, seed=3, n_trials=4, num_leaves=31)
    info = model.info()
    trials = info["trials"]
    assert len(trials) == 4
    assert "num_leaves" not in info["search_space"]  # fixed parameters are not searched
    assert info["num_leaves"] == 31
    assert trials[0]["learning_rate"] == 0.05  # candidate 0: the lightgbm defaults
    assert all(trial.keys() == trials[0].keys() for trial in trials)
    best = trials[info["best_trial"]]
    assert best["holdout_loss"] == min(trial["holdout_loss"] for trial in trials)
    assert info["num_iterations"] == best["best_iteration"]
    assert info["learning_rate"] == best["learning_rate"]
    assert "early_stopping_round" not in info


def test_registry():
    local = ["prior", "lightgbm", "lightgbm_tuned", "hgb", "catboost"]
    assert available_models() == local + list(models_tabpfn.MODELS)
    assert all(name.startswith("tabpfn") for name in models_tabpfn.MODELS)
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("xgboost", "classification")
    with pytest.raises(ValueError, match="task type"):
        get_model("lightgbm", "ranking")


def test_tabpfn_names_are_delegated(monkeypatch):
    calls = []

    def fake_make_tabpfn(name, task_type, params=None, seed=0):
        calls.append((name, task_type, params, seed))
        return "adapter"

    monkeypatch.setattr(models_tabpfn, "make_tabpfn", fake_make_tabpfn)
    assert get_model("tabpfn4", "regression", {"n_estimators": 1}, 7) == "adapter"
    assert calls == [("tabpfn4", "regression", {"n_estimators": 1}, 7)]


def test_tabpfn_raises_not_implemented_while_the_api_is_off(monkeypatch):
    monkeypatch.delenv(models_tabpfn.ALLOW_ENV, raising=False)  # never spend tokens in tests
    with pytest.raises(NotImplementedError):
        get_model("tabpfn4", "classification")


@pytest.mark.skipif(HAS_CATBOOST, reason="catboost is installed")
def test_catboost_missing_gives_a_clear_error():
    with pytest.raises(ImportError, match="uv sync --extra catboost"):
        get_model("catboost", "classification")


@pytest.mark.skipif(not HAS_CATBOOST, reason="optional extra catboost is not installed")
@pytest.mark.parametrize("task_type", TASKS)
def test_catboost_fit_predict(task_type, data):
    X, y, X_test, _ = data
    model = get_model("catboost", task_type, {"iterations": 50}, seed=0).fit(X, y[task_type], CATS)
    pred = model.predict(X_test)
    assert pred.dtype == np.float64 and np.isfinite(pred).all()
    json.dumps(model.info())


def test_split_holds_out_whole_groups_stratified_by_positive_groups():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 400, 20_000)  # like days or drives: many rows each
    positive_groups = rng.random(400) < 0.1
    y = (positive_groups[groups] & (rng.random(20_000) < 0.3)).astype(np.int8)
    fit_rows, valid_rows = models._split(y, 0.1, seed=3, stratify=True, groups=groups)

    assert len(fit_rows) + len(valid_rows) == len(y)
    assert not set(groups[fit_rows]) & set(groups[valid_rows])  # no group on both sides
    held_out = np.unique(groups[valid_rows])
    with_positive = np.unique(groups[y == 1])
    assert len(held_out) == round(0.1 * len(with_positive)) + round(
        0.1 * (len(np.unique(groups)) - len(with_positive))
    )
    again = models._split(y, 0.1, seed=3, stratify=True, groups=groups)
    np.testing.assert_array_equal(again[1], valid_rows)


def test_split_without_groups_is_the_stratified_row_split():
    y = np.r_[np.zeros(950), np.ones(50)].astype(np.int8)
    fit_rows, valid_rows = models._split(y, 0.1, seed=0, stratify=True)
    assert (y[valid_rows] == 1).sum() == 5 and (y[valid_rows] == 0).sum() == 95
    assert len(np.intersect1d(fit_rows, valid_rows)) == 0


def test_split_holds_out_at_least_one_group_and_needs_two():
    y = np.zeros(30, dtype=np.int8)
    _, valid_rows = models._split(y, 0.1, seed=0, stratify=False, groups=np.arange(30) // 10)
    assert len(valid_rows) == 10  # round(0.1 * 3) = 0 groups would leave nothing to stop on
    with pytest.raises(ValueError, match="at least 2 groups"):
        models._split(y, 0.1, seed=0, stratify=False, groups=np.zeros(30))


@pytest.mark.parametrize("name", ["lightgbm", "lightgbm_tuned", "hgb"])
def test_validation_holds_out_whole_groups(name, data):
    X, y, _, _ = data
    groups = np.arange(len(X)) // 25  # 100 groups of 25 rows
    model = get_model(name, "classification", PARAMS[name], seed=0)
    info = model.fit(X, y["classification"], CATS, groups=groups).info()
    assert info.get("valid_split", info.get("holdout_split")) == "groups"
    held_out = info.get("n_valid", info.get("n_holdout"))
    assert held_out % 25 == 0  # whole groups only
    assert info["capped"] is False


def test_capped_records_that_early_stopping_never_stopped(data):
    X, y, _, _ = data
    capped = get_model("lightgbm", "regression", {**FAST_LGB, "num_iterations": 5})
    assert capped.fit(X, y["regression"], CATS).info()["capped"] is True
    hgb = get_model("hgb", "regression", {**PARAMS["hgb"], "max_iter": 3})
    assert hgb.fit(X, y["regression"], CATS).info()["capped"] is True
