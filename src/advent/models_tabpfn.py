"""TabPFN-4 and TabPFN-3.5 through the Prior Labs API (tabpfn-client).

API models spend tokens from the account's budget, so they only run when that is explicitly
allowed with ADVENT_ALLOW_API=1 (in the environment or .env). Otherwise make_tabpfn raises
APIDisabledError, a NotImplementedError, and the runner records the run as skipped.

Authentication: PRIOR_LABS_API_KEY (or TABPFN_TOKEN) from the environment or .env.
The model version is always explicit: model_path "v4_default" for TabPFN-4 and "v3.5_default"
for TabPFN-3.5 (on the hosted API that alias is TabPFN-3.5-Plus). Defaults follow Prior Labs:
4 estimators for TabPFN-4, 8 for TabPFN-3.5. A configured name that starts with one of them and
an underscore (tabpfn4_1est) is a variant of it, with its own runs and its own params.

Billing (docs.priorlabs.ai/api/metering, checked 2026-12-01): uploads and fits are free and
every predict request is charged. predict and predict_proba are separate requests, so
classification calls predict_proba exactly once. The API does not report the charge per
request, so the actual tokens of a run are measured as the change of the account's monthly
usage around fit + predict. The lookup after predict happens in last_usage_tokens, which the
runner calls only after it has saved the predictions, so a slow or interrupted lookup never
costs a paid result. The measurement is exact as long as nothing else uses the account
meanwhile. When fit fails, no predict request was sent and the measured change (usually 0) is
reported. When predict fails or is interrupted, the request may still be charged, so no
measurement is reported and the runner counts the pre-run estimate instead.

A paid prediction is not given up while the server still has it:
- A large prediction runs on the server as a background job that the client polls. Within
  WATCH_INTERVAL_S of the server accepting it, the model passes the client's record of it
  (tabpfn-client save_model(), which holds the prediction's id) to `on_pending` (the runner
  writes it to results/pending/) and prints the id. A process that is killed leaves the record
  behind, and the next `advent run` fetches the result with resume(): no new predict request,
  so no tokens, as long as the server keeps the result (at least a day after it completes).
  A prediction answered in one request (no background job) has no record to keep: if that
  request breaks off, the runner can only refuse to buy it again on its own. So a model trained
  on ASYNC_FROM_ROWS rows or more always predicts as a background job (api_mode "async"; the
  same single, single-billed request), which the server accepts with its id at once, instead of
  holding one long request open first; below that the client's AUTO mode decides.
- Only the server's own word gives a kept prediction up: server_ended(err) is true only for the
  client's errors for a prediction the server reported failed or gone (SERVER_ENDED). A missing
  key, the network or a local failure after the fetch keeps the record for the next call, and
  still_pending() answers True whenever it cannot tell (e.g. resume() failed before it could
  load the record).
- When the wait breaks off while the prediction is still pending (the poll timeout, polls that
  failed 4 times in a row), predict waits again, up to REWAITS times, before it gives up.
- The client polls for up to POLL_TIMEOUT_S per wait unless TABPFN_CLIENT_ASYNC_POLL_TIMEOUT is
  set: the server's default (2 h) is close to what a 10M-row prediction may take with queueing.
- TABPFN_CLIENT_FORCE_REUPLOAD defaults to 1: every run uploads its own data (uploads are free),
  so its time includes the upload; with deduplication, a run sending rows the server already
  holds would skip it.

Parameters: only config.TABPFN_PARAMS, the ones advent.budget prices.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from collections.abc import Callable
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
POLL_TIMEOUT_ENV = "TABPFN_CLIENT_ASYNC_POLL_TIMEOUT"
POLL_TIMEOUT_S = 21_600  # 6 h per wait for a background job (fits and predictions)
REUPLOAD_ENV = "TABPFN_CLIENT_FORCE_REUPLOAD"
ASYNC_FROM_ROWS = 1_000_000  # training rows from which predictions always run as a job
REWAITS = 3  # further waits for a prediction that is still pending after a wait broke off
REWAIT_PAUSE_S = 30.0  # pause before waiting again after failed polls, times the attempt
# How often predict checks whether the server has accepted the request (a cheap local call): a
# process killed within this window after the server accepted a prediction leaves no record of it.
WATCH_INTERVAL_S = 0.25
# tabpfn-client errors after which the server has no result left to fetch: it reported the
# prediction failed (RefitRequiredError is a PredictFailedError) or does not have it (any more)
SERVER_ENDED = ("PredictFailedError", "RefitRequiredError", "PredictionGoneError")


class APIDisabledError(NotImplementedError):
    """Raised when an API model is requested but spending tokens is not allowed."""


def server_ended(err: BaseException) -> bool:
    """Whether an error says that the server has no result left to fetch for a prediction.

    True only for the client's errors named in SERVER_ENDED, subclasses included (matched by
    class name, so that no tabpfn-client import is needed). Anything else (no key, the network,
    a timeout, a local failure after the fetch) leaves the prediction to a later fetch.
    """
    return any(cls.__name__ in SERVER_ENDED for cls in type(err).__mro__)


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
    _configure_client()
    from tabpfn_client import set_access_token

    set_access_token(token)
    return token


def _configure_client() -> None:
    """The client options of the module docstring, unless the environment sets them."""
    os.environ.setdefault(POLL_TIMEOUT_ENV, str(POLL_TIMEOUT_S))
    os.environ.setdefault(REUPLOAD_ENV, "1")
    options = sys.modules.get("tabpfn_client.options")  # read once; re-read if loaded already
    if options is not None and hasattr(options, "reload_opts"):
        options.reload_opts()


def base_model(name: str) -> str:
    """The MODELS entry a configured name stands for: itself, or the base of a variant."""
    if name in MODELS:
        return name
    for base in sorted(MODELS, key=len, reverse=True):
        if name.startswith(f"{base}_"):
            return base
    raise KeyError(f"Unknown TabPFN model {name!r}; known: {sorted(MODELS)} and <name>_<variant>")


def model_spec(name: str, params: dict[str, Any] | None = None) -> tuple[str, int]:
    """(model_version, n_estimators) for a configured TabPFN model."""
    base = base_model(name)
    unpriced = sorted(set(params or {}) - set(TABPFN_PARAMS))
    if unpriced:
        raise ValueError(f"{name}: params {unpriced} are not supported (allowed: {TABPFN_PARAMS})")
    spec = {**MODELS[base], **(params or {})}
    return str(spec["model_version"]), int(spec["n_estimators"])


def request_spec(name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a configured model sends to the API, with every default filled in.

    advent.run fingerprints this instead of the literal params, so writing a default out
    (`n_estimators: 4` for tabpfn4) changes nothing about a run.
    """
    model_version, n_estimators = model_spec(name, params)
    backend = (params or {}).get("backend", "api")
    return {"model_version": model_version, "n_estimators": n_estimators, "backend": backend}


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


def pending_id(record: dict[str, Any] | None) -> str | None:
    """The id of the prediction a save_model() record holds, or None."""
    pending = (record or {}).get("pending_prediction") or {}
    value = pending.get("fitted_test_set_id") if isinstance(pending, dict) else None
    return None if value is None else str(value)


def _say(text: str) -> None:
    """A progress line; never fails, even when the terminal is gone."""
    with contextlib.suppress(OSError, ValueError):
        print(text, flush=True)


class _PendingWatcher:
    """Passes a model's pending prediction to `report` once the server has accepted it.

    A daemon thread asks `record()` every WATCH_INTERVAL_S seconds while the block runs; check()
    asks once more, e.g. after the wait broke off.
    """

    def __init__(
        self,
        record: Callable[[], dict[str, Any] | None],
        report: Callable[[dict[str, Any]], None],
    ) -> None:
        self._record, self._report = record, report
        self._seen: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="PendingWatcher", daemon=True)

    def __enter__(self) -> _PendingWatcher:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        while not self._stop.wait(WATCH_INTERVAL_S):
            self.check()

    def check(self) -> None:
        record = self._record()
        identity = pending_id(record)
        if record is not None and identity is not None and identity != self._seen:
            self._seen = identity
            self._report(record)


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
        # Called with the client's record of a prediction the server has accepted (see the
        # module docstring); the runner sets it before fit.
        self.on_pending: Callable[[dict[str, Any]], None] | None = None
        self._estimator: Any = None
        self._usage_before: int | None = None
        self._state = "new"  # fitted | fit_failed | predicting | predicted | predict_failed
        self._tokens: int | None = None
        self._measured = False
        self._cat_cols: list[str] = []
        self._prediction_id: str | None = None
        self._rewaits = 0
        self._resumed = False
        self._resume_usage: int | None = None

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Categorical codes of -1 mean missing; TabPFN takes NaN for that."""
        if not self._cat_cols:
            return X
        X = X.copy()
        for col in self._cat_cols:
            X[col] = X[col].astype("float32").where(X[col] >= 0)
        return X

    def _estimator_class(self) -> Any:
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor

        return TabPFNClassifier if self.task_type == "classification" else TabPFNRegressor

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> TabPFNAPIModel:
        """Upload and fit (free). groups is accepted for the interface; TabPFN does not use it."""
        connect()
        self._cat_cols = list(cat_cols)
        job = {"api_mode": "async"} if len(X) >= ASYNC_FROM_ROWS else {}  # module docstring
        self._estimator = self._estimator_class()(
            model_path=f"{self.model_version}_default",
            n_estimators=self.n_estimators,
            random_state=self.seed,
            categorical_features_indices=[X.columns.get_loc(c) for c in cat_cols] or None,
            **job,
        )
        self._tokens, self._measured = None, False
        self._usage_before = _monthly_used()
        try:
            self._estimator.fit(self._prepare(X), np.asarray(y))
        except BaseException:
            self._state = "fit_failed"  # no predict request was sent: usually 0 tokens
            raise
        self._state = "fitted"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """One predict request (predict_proba for classification); see the module docstring."""
        if self._estimator is None:
            raise RuntimeError("fit() must be called before predict()")
        X = self._prepare(X)
        request = (
            self._estimator.predict_proba
            if self.task_type == "classification"
            else self._estimator.predict
        )
        self._state = "predict_failed"  # until the output is in hand
        watcher = _PendingWatcher(self._pending_record, self._report_pending)
        try:
            with watcher:
                output = request(X)
        except BaseException as err:
            watcher.check()  # keep the record of a prediction the wait broke off from
            if not isinstance(err, Exception) or self._pending_record() is None:
                raise  # an interrupt, or nothing left to wait for
            output = self._await(REWAITS, err)
        self._state = "predicted"
        return self._values(output)

    def resume(self, record: dict[str, Any]) -> np.ndarray:
        """The predictions of the prediction a save_model() record holds, without a new
        predict request (free while the server keeps the result: at least a day)."""
        # first: info() names the prediction even when connecting or loading fails
        self._prediction_id = pending_id(record)
        self._resumed, self._state = True, "predict_failed"
        connect()
        self._estimator = self._estimator_class().load_model(record)
        before = _monthly_used()
        output = self._await(1 + REWAITS, None)
        after = _monthly_used()
        if before is not None and after is not None:
            self._resume_usage = after - before  # expected 0: evidence that resuming is free
        self._state = "predicted"
        return self._values(output)

    def _await(self, tries: int, error: Exception | None) -> Any:
        """wait_for_predict() up to `tries` times while the prediction is still pending.

        Raises the last error once the tries are used up or the client no longer holds the
        prediction (the server reported it failed, or no longer has it).
        """
        for attempt in range(1, tries + 1):
            if error is not None:
                if self._pending_record() is None:
                    raise error
                self._rewaits += 1
                _say(
                    f"[api] waiting again for prediction {self._prediction_id} "
                    f"({attempt}/{tries}) after {type(error).__name__}: {error}"
                )
                if not isinstance(error, TimeoutError):  # failed polls: let the server recover
                    time.sleep(REWAIT_PAUSE_S * attempt)
            try:
                return self._estimator.wait_for_predict()
            except Exception as err:  # an interrupt propagates: the record is already kept
                error = err
        assert error is not None
        raise error

    def _values(self, output: Any) -> np.ndarray:
        if self.task_type == "classification":
            positive = list(self._estimator.classes_).index(1)
            output = np.asarray(output)[:, positive]
        return np.asarray(output, dtype=np.float64)

    def still_pending(self) -> bool:
        """Whether the client may still hold a prediction to wait for (after a failed wait or
        fetch). True whenever it cannot tell, e.g. when resume() failed before it loaded the
        record (no key, the network): a paid prediction is never given up on a guess."""
        if self._estimator is None:
            return True
        try:
            record = self._estimator.save_model()
        except Exception:
            return True
        return pending_id(record) is not None

    def _pending_record(self) -> dict[str, Any] | None:
        """The client's save_model() record while it holds a pending prediction, else None."""
        try:
            record = self._estimator.save_model()
        except Exception:
            return None
        return record if pending_id(record) is not None else None

    def _report_pending(self, record: dict[str, Any]) -> None:
        self._prediction_id = pending_id(record)
        _say(
            f"[api] the server accepted prediction {self._prediction_id}; if this process "
            "stops, the next `advent run` fetches it without paying again"
        )
        if self.on_pending is not None:
            try:
                self.on_pending(record)
            except Exception as err:  # keeping the record is a safeguard, not the run itself
                _say(f"advent: warning: could not keep the record of the prediction: {err}")

    def version(self) -> str:
        return (
            f"tabpfn-client {package_version('tabpfn-client')}, {self.model_version}_default, "
            f"{self.n_estimators} estimators"
        )

    def last_usage_tokens(self) -> int | None:
        """Measured tokens of the last fit + predict; None if unknown (see the module docstring).

        Looked up once, when first asked: the runner asks after it saved the predictions.
        """
        if self._state not in ("fit_failed", "predicted") or self._resumed:
            return None
        if not self._measured:
            self._tokens, self._measured = self._usage_change(), True
        return self._tokens

    def _usage_change(self) -> int | None:
        after = _monthly_used()
        if after is None or self._usage_before is None:
            return None
        return after - self._usage_before

    def info(self) -> dict[str, Any]:
        meta = dict(getattr(self._estimator, "_last_meta", None) or {})
        info = {
            "model_path": f"{self.model_version}_default",
            "n_estimators": self.n_estimators,
            "random_state": self.seed,
            "categorical_features": len(self._cat_cols),
            "billing_model_version": meta.get("billing_model_version"),
            "execution_mode": meta.get("execution_mode"),
            "cache_outcome": meta.get("cache_outcome"),
            "fit_id": _attempt(lambda: str(self._estimator.model_id_)),
            "prediction_id": self._prediction_id,
            "rewaits": self._rewaits,
            # seconds the server spent: queue wait, transform, fit and predict (tabpfn-client
            # get_timings); fit_seconds/predict_seconds also hold upload, network and polling
            "server_timings": _attempt(lambda: self._estimator.get_timings()),
        }
        if self._resumed:
            info |= {"resumed": True, "usage_change_while_resuming": self._resume_usage}
        return info


def _attempt(getter: Callable[[], Any]) -> Any:
    try:
        return getter()
    except Exception:
        return None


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
