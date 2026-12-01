"""TabPFN-4 and TabPFN-3.5 through the Prior Labs API (tabpfn-client).

API models spend tokens from the account's budget, so they only run when that is explicitly
allowed with ADVENT_ALLOW_API=1 (in the environment or .env). Otherwise make_tabpfn raises
APIDisabledError, a NotImplementedError, and the runner records the run as skipped.

Authentication: PRIOR_LABS_API_KEY (or TABPFN_TOKEN) from the environment or .env.
The model version is always explicit: model_path "v4_default" for TabPFN-4 and "v3.5_default"
for TabPFN-3.5 (on the hosted API that alias is TabPFN-3.5-Plus). Defaults follow Prior Labs:
4 estimators for TabPFN-4, 8 for TabPFN-3.5.

Billing (docs.priorlabs.ai/api/metering, checked 2026-12-01): uploads and fits are free and
every predict request is charged. predict and predict_proba are separate requests, so
classification calls predict_proba exactly once. The API does not report the charge per
request, so the actual tokens of a run are measured as the change of the account's monthly
usage around fit + predict. That is exact as long as nothing else uses the account meanwhile.
When fit fails, no predict request was sent and the measured change (usually 0) is reported.
When predict fails or is interrupted, the request may still be charged later (an interrupted
prediction stays pending on the server), so no measurement is reported and the runner counts
the pre-run estimate instead.

Parameters: only config.TABPFN_PARAMS, the ones advent.budget prices.
"""

from __future__ import annotations

import os
from functools import lru_cache
from importlib.metadata import version as package_version
from typing import Any

import numpy as np
import pandas as pd

from .config import TABPFN_PARAMS

ALLOW_ENV = "ADVENT_ALLOW_API"
KEY_ENVS = ("PRIOR_LABS_API_KEY", "TABPFN_TOKEN")
MODELS: dict[str, dict[str, Any]] = {
    "tabpfn4": {"model_version": "v4", "n_estimators": 4},
    "tabpfn35": {"model_version": "v3.5", "n_estimators": 8},
}


class APIDisabledError(NotImplementedError):
    """Raised when an API model is requested but spending tokens is not allowed."""


def api_allowed() -> bool:
    return os.environ.get(ALLOW_ENV, "").strip().lower() in {"1", "true", "yes"}


def api_token() -> str | None:
    for name in KEY_ENVS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


@lru_cache(maxsize=1)
def connect() -> str:
    """Authenticate tabpfn-client once per process; returns the token (never printed)."""
    token = api_token()
    if token is None:
        raise RuntimeError(f"No API key: set {KEY_ENVS[0]} in .env (see .env.example)")
    from tabpfn_client import set_access_token

    set_access_token(token)
    return token


def model_spec(name: str, params: dict[str, Any] | None = None) -> tuple[str, int]:
    """(model_version, n_estimators) for a configured TabPFN model."""
    if name not in MODELS:
        raise KeyError(f"Unknown TabPFN model {name!r}; known: {sorted(MODELS)}")
    unpriced = sorted(set(params or {}) - set(TABPFN_PARAMS))
    if unpriced:
        raise ValueError(f"{name}: params {unpriced} are not supported (allowed: {TABPFN_PARAMS})")
    spec = {**MODELS[name], **(params or {})}
    return str(spec["model_version"]), int(spec["n_estimators"])


def account_usage() -> dict[str, int]:
    """Token usage and limits of the account (daily and monthly)."""
    from tabpfn_client.client import ServiceClient

    usage = ServiceClient.get_api_usage(connect())
    keys = ("daily_tokens_used", "daily_token_limit", "monthly_tokens_used", "monthly_token_limit")
    return {key: int(usage[key]) for key in keys if usage.get(key) is not None}


def remaining_tokens() -> int | None:
    """Tokens the account can still spend now (the smaller of the daily and monthly rest)."""
    usage = account_usage()
    rests = [
        usage[f"{period}_token_limit"] - usage[f"{period}_tokens_used"]
        for period in ("daily", "monthly")
        if f"{period}_token_limit" in usage and f"{period}_tokens_used" in usage
    ]
    return min(rests) if rests else None


def model_limits(model_version: str) -> Any:
    """Server limits for a model version (rows, cells, row-pairs budget per request)."""
    from tabpfn_client.client import ServiceClient

    connect()
    settings = ServiceClient.get_settings()
    if settings is None:
        raise RuntimeError("Could not read the API settings (network or key problem)")
    for key, limits in settings.model_limits.items():
        if getattr(key, "value", str(key)) == model_version:
            return limits
    raise KeyError(f"The API reports no limits for model version {model_version!r}")


def _monthly_used() -> int | None:
    try:
        return account_usage().get("monthly_tokens_used")
    except Exception:  # usage is bookkeeping; a failed lookup must not fail the run
        return None


class TabPFNAPIModel:
    """TabPFN through the API, with the interface of advent.models.BaseModel."""

    backend = "api"

    def __init__(
        self, name: str, task_type: str, params: dict[str, Any] | None = None, seed: int = 0
    ):
        self.name = name
        self.task_type = task_type
        self.seed = seed
        self.model_version, self.n_estimators = model_spec(name, params)
        self._estimator: Any = None
        self._usage_before: int | None = None
        self._tokens: int | None = None
        self._cat_cols: list[str] = []

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Categorical codes of -1 mean missing; TabPFN takes NaN for that."""
        if not self._cat_cols:
            return X
        X = X.copy()
        for col in self._cat_cols:
            X[col] = X[col].astype("float32").where(X[col] >= 0)
        return X

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> TabPFNAPIModel:
        """Upload and fit (free). groups is accepted for the interface; TabPFN does not use it."""
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor

        connect()
        self._cat_cols = list(cat_cols)
        estimator_cls = TabPFNClassifier if self.task_type == "classification" else TabPFNRegressor
        self._estimator = estimator_cls(
            model_path=f"{self.model_version}_default",
            n_estimators=self.n_estimators,
            random_state=self.seed,
            categorical_features_indices=[X.columns.get_loc(c) for c in cat_cols] or None,
        )
        self._tokens = None
        self._usage_before = _monthly_used()
        try:
            self._estimator.fit(self._prepare(X), np.asarray(y))
        except BaseException:
            self._tokens = self._usage_change()  # no predict request was sent: usually 0
            raise
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._estimator is None:
            raise RuntimeError("fit() must be called before predict()")
        X = self._prepare(X)
        if self.task_type == "classification":
            proba = self._estimator.predict_proba(X)
            positive = list(self._estimator.classes_).index(1)
            pred = proba[:, positive]
        else:
            pred = self._estimator.predict(X)
        self._tokens = self._usage_change()
        return np.asarray(pred, dtype=np.float64)

    def version(self) -> str:
        return (
            f"tabpfn-client {package_version('tabpfn-client')}, {self.model_version}_default, "
            f"{self.n_estimators} estimators"
        )

    def last_usage_tokens(self) -> int | None:
        """Measured tokens of the last fit + predict; None if unknown (see the module docstring)."""
        return self._tokens

    def _usage_change(self) -> int | None:
        after = _monthly_used()
        if after is None or self._usage_before is None:
            return None
        return after - self._usage_before

    def info(self) -> dict[str, Any]:
        meta = dict(getattr(self._estimator, "_last_meta", None) or {})
        return {
            "model_path": f"{self.model_version}_default",
            "n_estimators": self.n_estimators,
            "random_state": self.seed,
            "categorical_features": len(self._cat_cols),
            "billing_model_version": meta.get("billing_model_version"),
            "execution_mode": meta.get("execution_mode"),
            "cache_outcome": meta.get("cache_outcome"),
        }


def make_tabpfn(
    name: str, task_type: str, params: dict[str, Any] | None = None, seed: int = 0
) -> TabPFNAPIModel:
    """Build an API-backed TabPFN model, if spending tokens is allowed."""
    if (params or {}).get("backend", "api") != "api":
        raise NotImplementedError(f"{name}: only the API backend is implemented")
    if not api_allowed():
        raise APIDisabledError(
            f"{name}: API runs spend Prior Labs tokens and are off; set {ALLOW_ENV}=1 to allow"
        )
    return TabPFNAPIModel(name, task_type, params, seed)
