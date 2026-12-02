"""Model registry with one interface for every model.

Input X: DataFrame with exactly the dataset's feature columns (DatasetMeta.features, in order);
numeric float32, categorical int32 codes with -1 = missing. y: int8 0/1 (classification) or
float32 (regression). Binary classification only. groups: optional cluster id per row
(DatasetMeta.cluster_col, e.g. a flight day or a drive); correlated rows share one.

class BaseModel
    name: str; backend: "local" | "api"
    __init__(task_type, params=None, seed=0)
    fit(X, y, cat_cols, groups=None) -> self
    predict(X) -> np.ndarray float64: P(y=1) for classification, values for regression
    version() -> str                  e.g. "lightgbm 4.5.0"
    last_usage_tokens() -> int | None tokens an API reported for the last fit+predict (None:
                                      local model or not reported)
    info() -> dict                    parameters actually used (after tuning), for logging;
                                      boosting models add "capped": True if early stopping had
                                      not stopped them when their rounds ran out

Local models
    prior           constant: training prevalence / training mean (lower bound)
    lightgbm        sensible defaults + early stopping on an internal 10% validation split
    lightgbm_tuned  fixed random-search budget on a holdout of the training sample, then refit
    hgb             sklearn HistGradientBoosting (native categoricals only for <= 255 codes)
    catboost        CatBoost: ordered target statistics for the categorical columns
    Validation and tuning holdouts take whole groups when groups are given: rows of one day or
    one drive are near-copies, so a random row split would reward memorising the day or the
    drive and keep boosting long after the test period stopped profiting.
    Threads grow with the training sample (one per ROWS_PER_THREAD rows, at most the physical
    cores): on small samples, more threads only add synchronisation and inflate the timings.

get_model(name, task_type, params=None, seed=0) -> BaseModel
    Names starting with "tabpfn" are delegated to advent.models_tabpfn.make_tabpfn.
available_models() -> list[str]
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import __version__, models_tabpfn
from .schema import TASK_TYPES

VALID_FRACTION = 0.1  # internal early-stopping split of the training sample
TUNING_HOLDOUT = 0.2  # lightgbm_tuned: holdout that ranks the random-search candidates
N_TRIALS = 12  # lightgbm_tuned: default search budget, including the default parameters
HGB_MAX_CODE = 254  # sklearn's HistGradientBoosting takes at most 255 categories per feature
ROWS_PER_THREAD = 100_000  # training rows per thread, see _threads


class BaseModel(ABC):
    """Common interface; subclasses implement fit, predict, version and info."""

    name: str = "base"
    backend: str = "local"

    def __init__(self, task_type: str, params: dict[str, Any] | None = None, seed: int = 0):
        if task_type not in TASK_TYPES:
            raise ValueError(f"Unknown task type {task_type!r}; known: {list(TASK_TYPES)}")
        self.task_type = task_type
        self.params = dict(params or {})
        self.seed = seed

    @property
    def is_classification(self) -> bool:
        return self.task_type == "classification"

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> BaseModel: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def version(self) -> str: ...

    def last_usage_tokens(self) -> int | None:
        return None

    @abstractmethod
    def info(self) -> dict[str, Any]: ...


class PriorModel(BaseModel):
    """Predicts the training prevalence (classification) or mean (regression) for every row."""

    name = "prior"

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> PriorModel:
        self._value = float(np.mean(y, dtype=np.float64))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self._value)

    def version(self) -> str:
        return f"advent {__version__}"

    def info(self) -> dict[str, Any]:
        return {"value": self._value}


class LightGBMModel(BaseModel):
    """LightGBM with fixed defaults (see _lightgbm_defaults; params override them).

    Trains on about 90% of the sample and stops early on the rest: 10% of the rows, or of the
    groups if given (seeded, stratified for classification, see _split); predictions use the
    best iteration.
    """

    name = "lightgbm"

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> LightGBMModel:
        y = np.asarray(y)
        self._features, self._cat_cols = list(X.columns), list(cat_cols)
        params = {**_lightgbm_defaults(self.task_type, len(X), self.seed), **self.params}
        fit_rows, valid_rows = _split(y, VALID_FRACTION, self.seed, self.is_classification, groups)
        train = _lightgbm_dataset(X, y, self._cat_cols, fit_rows)
        valid = _lightgbm_dataset(X, y, self._cat_cols, valid_rows, reference=train)
        self._booster = lgb.train(params, train, valid_sets=[valid], valid_names=["valid"])
        self._info = {
            **params,
            "categorical_feature": self._cat_cols,
            "best_iteration": self._booster.best_iteration,
            "capped": _capped(self._booster, params),
            "n_fit": len(fit_rows),
            "n_valid": len(valid_rows),
            "valid_split": "rows" if groups is None else "groups",
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self._features:
            raise ValueError("predict needs the same feature columns, in the same order, as fit")
        matrix = _matrix(X, self._cat_cols)
        return self._booster.predict(matrix, num_iteration=self._booster.best_iteration)

    def version(self) -> str:
        return f"lightgbm {lgb.__version__}"

    def info(self) -> dict[str, Any]:
        return self._info


class TunedLightGBMModel(LightGBMModel):
    """LightGBM after a random search with a budget fixed in advance (PLAN.md 9.1, baselines).

    Candidate 0 is the lightgbm defaults, the other n_trials - 1 are drawn from _search_space.
    Each trains on about 80% of the sample with early stopping on the remaining 20% of the rows,
    or of the groups if given (seeded, stratified for classification); the candidate with the
    lowest holdout loss (`metric`) wins and is refit on the whole sample for its best number of
    iterations.
    params: n_trials (default N_TRIALS); any other key fixes that LightGBM parameter for every
    candidate and removes it from the search.
    """

    name = "lightgbm_tuned"

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> TunedLightGBMModel:
        y = np.asarray(y)
        self._features, self._cat_cols = list(X.columns), list(cat_cols)
        fixed = dict(self.params)
        n_trials = int(fixed.pop("n_trials", N_TRIALS))
        if n_trials < 1:
            raise ValueError(f"n_trials must be positive, got {n_trials}")
        # feature_pre_filter=False lets one Dataset serve candidates with different
        # min_data_in_leaf.
        base = {
            **_lightgbm_defaults(self.task_type, len(X), self.seed),
            "feature_pre_filter": False,
            **fixed,
        }
        space = {k: v for k, v in _search_space(len(X)).items() if k not in fixed}
        rng = np.random.default_rng(self.seed)
        candidates = [{k: base[k] for k in space}]
        candidates += [_draw(space, rng) for _ in range(n_trials - 1)]

        fit_rows, holdout_rows = _split(
            y, TUNING_HOLDOUT, self.seed, self.is_classification, groups
        )
        train = _lightgbm_dataset(X, y, self._cat_cols, fit_rows)
        holdout = _lightgbm_dataset(X, y, self._cat_cols, holdout_rows, reference=train)
        trials = []
        for candidate in candidates:
            params = {**base, **candidate}
            booster = lgb.train(params, train, valid_sets=[holdout], valid_names=["holdout"])
            trials.append(
                {
                    **candidate,
                    "holdout_loss": booster.best_score["holdout"][params["metric"]],
                    "best_iteration": booster.best_iteration,
                    "capped": _capped(booster, params),
                }
            )
        del train, holdout, booster
        best = min(range(n_trials), key=lambda i: trials[i]["holdout_loss"])

        params = {**base, **candidates[best]}
        params["num_iterations"] = trials[best]["best_iteration"]
        params.pop("early_stopping_round", None)  # no validation data in the refit
        self._booster = lgb.train(params, _lightgbm_dataset(X, y, self._cat_cols))
        self._info = {
            **params,
            "categorical_feature": self._cat_cols,
            "best_trial": best,
            "capped": trials[best]["capped"],
            "trials": trials,
            "search_space": space,
            "n_holdout": len(holdout_rows),
            "holdout_split": "rows" if groups is None else "groups",
        }
        return self


class HGBModel(BaseModel):
    """sklearn HistGradientBoosting with defaults close to lightgbm's (params override them).

    Categorical columns whose codes stay below 255 in the training sample are native
    categoricals, the others are used as numbers. Negative codes become NaN (missing); codes
    unseen in training are treated as missing too. Early stopping on 10% of the rows, or of the
    groups if given (the same split as lightgbm's).
    """

    name = "hgb"

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> HGBModel:
        y = np.asarray(y)
        self._cat_cols = list(cat_cols)
        self._threads = _threads(len(X))  # OpenMP threads, for fit and predict
        native = [c for c in self._cat_cols if X[c].max() <= HGB_MAX_CODE]
        params = {
            "learning_rate": 0.05,
            "max_iter": 3000,
            "max_leaf_nodes": 63,
            "min_samples_leaf": max(20, len(X) // 10_000),
            "early_stopping": True,  # on X_val below
            "n_iter_no_change": 100,
            "categorical_features": native or None,
            "random_state": self.seed,
            **self.params,
        }
        estimator_class = (
            HistGradientBoostingClassifier
            if self.is_classification
            else HistGradientBoostingRegressor
        )
        fit_rows, valid_rows = _split(y, VALID_FRACTION, self.seed, self.is_classification, groups)
        X = self._missing_as_nan(X)
        with threadpool_limits(self._threads, user_api="openmp"):
            self._estimator = estimator_class(**params).fit(
                X.iloc[fit_rows],
                y[fit_rows],
                X_val=X.iloc[valid_rows],
                y_val=y[valid_rows],
            )
        n_iter = int(self._estimator.n_iter_)
        self._info = {
            **params,
            "n_iter": n_iter,
            "capped": n_iter >= params["max_iter"],
            "n_fit": len(fit_rows),
            "n_valid": len(valid_rows),
            "valid_split": "rows" if groups is None else "groups",
            "threads": self._threads,
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = self._missing_as_nan(X)
        with threadpool_limits(self._threads, user_api="openmp"):
            if self.is_classification:
                return self._estimator.predict_proba(X)[:, 1].astype(np.float64)
            return self._estimator.predict(X).astype(np.float64)

    def version(self) -> str:
        return f"scikit-learn {sklearn.__version__}"

    def info(self) -> dict[str, Any]:
        return self._info

    def _missing_as_nan(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(**{c: X[c].where(X[c] >= 0) for c in self._cat_cols})


class CatBoostModel(BaseModel):
    """CatBoost with early stopping on 10% of the rows, or of the groups."""

    name = "catboost"

    def __init__(self, task_type: str, params: dict[str, Any] | None = None, seed: int = 0):
        super().__init__(task_type, params, seed)
        try:
            import catboost
        except ImportError as err:  # a dependency since 2026-12-02; an old environment lacks it
            message = "Model 'catboost' needs the catboost package: run make setup"
            raise ImportError(message) from err
        self._catboost = catboost

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> CatBoostModel:
        y = np.asarray(y)
        self._cat_cols = list(cat_cols)
        params = {
            "loss_function": "Logloss" if self.is_classification else "RMSE",
            "iterations": 3000,
            "learning_rate": 0.05,
            "depth": 8,
            "early_stopping_rounds": 100,
            "use_best_model": True,
            "random_seed": self.seed,
            "thread_count": _threads(len(X)),
            "verbose": False,
            "allow_writing_files": False,
            **self.params,
        }
        cb = self._catboost
        estimator_class = cb.CatBoostClassifier if self.is_classification else cb.CatBoostRegressor
        fit_rows, valid_rows = _split(y, VALID_FRACTION, self.seed, self.is_classification, groups)
        self._estimator = estimator_class(**params).fit(
            self._pool(X.iloc[fit_rows], y[fit_rows]),
            eval_set=self._pool(X.iloc[valid_rows], y[valid_rows]),
        )
        self._info = {**params, "best_iteration": self._estimator.get_best_iteration()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.is_classification:
            return self._estimator.predict_proba(self._pool(X))[:, 1].astype(np.float64)
        return self._estimator.predict(self._pool(X)).astype(np.float64)

    def version(self) -> str:
        return f"catboost {self._catboost.__version__}"

    def info(self) -> dict[str, Any]:
        return self._info

    def _pool(self, X: pd.DataFrame, y: np.ndarray | None = None) -> Any:
        return self._catboost.Pool(X, label=y, cat_features=self._cat_cols)


MODELS: dict[str, type[BaseModel]] = {
    model.name: model
    for model in (PriorModel, LightGBMModel, TunedLightGBMModel, HGBModel, CatBoostModel)
}


def available_models() -> list[str]:
    """Every model name: the local models, then the TabPFN models of advent.models_tabpfn."""
    return [*MODELS, *models_tabpfn.MODELS]


def get_model(
    name: str, task_type: str, params: dict[str, Any] | None = None, seed: int = 0
) -> BaseModel:
    """Build a model by name; raises ValueError for unknown local names."""
    if name.startswith("tabpfn"):
        return models_tabpfn.make_tabpfn(name, task_type, params, seed)
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; known: {available_models()}")
    return MODELS[name](task_type, params, seed)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def _physical_cores() -> int:
    return psutil.cpu_count(logical=False) or os.cpu_count() or 1


def _threads(n_rows: int) -> int:
    """Threads for a training sample: one per ROWS_PER_THREAD rows, 1 to the physical cores.

    Measured on an M4 Pro (14 cores) with identical predictions for every thread count: all 14
    threads made LightGBM fits 10x slower at 10k rows and 3x slower at 100k than 1-4 threads,
    and were never faster than 8-10 threads up to 3M rows.
    """
    return max(1, min(_physical_cores(), n_rows // ROWS_PER_THREAD))


def _split(
    y: np.ndarray,
    fraction: float,
    seed: int,
    stratify: bool,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded split of the row positions into (fit, validation).

    The units are the rows, or the groups if given, so that the rows of one group never sit on
    both sides. Validation takes round(fraction * k) of the k units of each stratum: with
    stratify, units with a positive row and units without one are drawn separately (for rows:
    the two classes). At least one unit is held out; fewer than two units raise ValueError.
    """
    if groups is None:
        unit, n_units = np.arange(len(y)), len(y)
    else:
        unit, uniques = pd.factorize(groups)
        n_units = len(uniques)
        if (unit < 0).any():
            raise ValueError("groups must not contain missing values")
    if n_units < 2:
        kind = "rows" if groups is None else "groups"
        raise ValueError(f"A validation split needs at least 2 {kind}, got {n_units}")
    if stratify:
        positive = np.zeros(n_units, dtype=bool)
        positive[unit[y == 1]] = True
        strata = [np.flatnonzero(~positive), np.flatnonzero(positive)]
    else:
        strata = [np.arange(n_units)]
    rng = np.random.default_rng(seed)
    chosen = np.concatenate([rng.permutation(s)[: round(fraction * len(s))] for s in strata])
    if chosen.size == 0:  # too few units for the fraction
        chosen = rng.permutation(max(strata, key=len))[:1]
    held_out = np.zeros(n_units, dtype=bool)
    held_out[chosen] = True
    is_valid = held_out[unit]
    return np.flatnonzero(~is_valid), np.flatnonzero(is_valid)


def _capped(booster: lgb.Booster, params: dict[str, Any]) -> bool:
    """Whether the best iteration is the last one allowed: the validation loss was still
    improving when num_iterations ran out, so more rounds might have helped."""
    return booster.best_iteration >= params["num_iterations"]


def _matrix(X: pd.DataFrame, cat_cols: list[str], rows: np.ndarray | None = None) -> np.ndarray:
    """Column-major float32 copy of X (or of some rows), negative category codes as NaN.

    LightGBM reads this layout without copying it again, whereas a mixed float32/int32 frame
    would be upcast to float64. Category codes are exact in float32 (below 2**24), and NaN is
    LightGBM's missing value for categorical features too.
    """
    out = np.empty((len(X) if rows is None else len(rows), X.shape[1]), np.float32, order="F")
    for j, column in enumerate(X.columns):
        values = X[column].to_numpy()
        if rows is not None:
            values = values[rows]
        out[:, j] = values
        if column in cat_cols:
            out[values < 0, j] = np.nan
    return out


def _lightgbm_dataset(
    X: pd.DataFrame,
    y: np.ndarray,
    cat_cols: list[str],
    rows: np.ndarray | None = None,
    reference: lgb.Dataset | None = None,
) -> lgb.Dataset:
    """LightGBM Dataset of some rows; it drops its copy of the features once constructed."""
    return lgb.Dataset(
        _matrix(X, cat_cols, rows),
        label=y if rows is None else y[rows],
        feature_name=list(X.columns),
        categorical_feature=cat_cols,
        reference=reference,
        free_raw_data=True,
    )


def _lightgbm_defaults(task_type: str, n_rows: int, seed: int) -> dict[str, Any]:
    """Defaults for 10k to 10M rows; every parameter of _search_space is set explicitly.

    min_data_in_leaf grows with n (20 up to 100k rows, 1,000 at 10M), and so do the threads
    (_threads). deterministic + force_col_wise make results reproducible for a given seed and
    machine.
    """
    classification = task_type == "classification"
    return {
        "objective": "binary" if classification else "regression",
        "metric": "binary_logloss" if classification else "l2",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": max(20, n_rows // 10_000),
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 0.0,
        "cat_smooth": 10.0,
        "num_iterations": 3000,
        "early_stopping_round": 100,
        "num_threads": _threads(n_rows),
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }


def _search_space(n_rows: int) -> dict[str, tuple[str, float, float]]:
    """lightgbm_tuned search space: parameter -> (distribution, low, high)."""
    return {
        "learning_rate": ("log", 0.02, 0.1),
        "num_leaves": ("log_int", 15, 255),
        "min_data_in_leaf": ("log_int", 10, max(100, n_rows // 1000)),
        "feature_fraction": ("uniform", 0.5, 1.0),
        "bagging_fraction": ("uniform", 0.5, 1.0),
        "lambda_l2": ("log", 1e-3, 10.0),
        "cat_smooth": ("log", 1.0, 100.0),
    }


def _draw(
    space: dict[str, tuple[str, float, float]], rng: np.random.Generator
) -> dict[str, float | int]:
    """One random candidate: uniform, log-uniform, or log-uniform rounded to an integer."""
    candidate: dict[str, float | int] = {}
    for name, (distribution, low, high) in space.items():
        if distribution == "uniform":
            value = rng.uniform(low, high)
        else:
            value = np.exp(rng.uniform(np.log(low), np.log(high)))
        candidate[name] = round(value) if distribution == "log_int" else float(value)
    return candidate
