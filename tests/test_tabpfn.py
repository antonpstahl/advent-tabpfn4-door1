"""The token-spending path against a fake tabpfn_client: what is requested, measured and quoted.

Nothing here reaches the network: tabpfn_client and tabpfn_client.client are replaced in
sys.modules by fakes that count requests and keep a usage counter like the server's.
"""

import json
import os
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from tabpfn_client.api_models import ModelLimit
from tabpfn_client.errors import (
    FittedModelNotFoundError,
    PredictFailedError,
    PredictionGoneError,
    RefitRequiredError,
)
from tabpfn_client.estimator import _rows_per_call

from advent import budget, ledger, models_tabpfn, run

LIMIT = ModelLimit(
    train_set_max_rows=10_000_000,
    train_set_max_cells=10**10,
    train_set_max_upload_cells=10**10,
    test_set_max_rows=1_000_000,
    max_classes=160,
    max_cols=2_048,
    predict_row_pairs_budget=10**13,
    test_set_max_rows_w_full_regression_output=100_000,
    test_set_max_cells=50_000_000,
)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A fake Prior Labs API: every predict request adds `charge` to the monthly usage."""
    state = SimpleNamespace(
        monthly=1_000,
        daily=1_000,
        charge=12_000,
        requests=[],  # (method, rows) of every estimator call
        estimators=[],  # constructor keyword arguments
        quotes=[],  # (n_train, n_test, model_version, n_estimators)
        usage_reads=0,  # get_api_usage calls
        fail_fit=None,
        fail_predict=None,  # raised before the server accepts the prediction: nothing billed
        fail_waiting=None,  # raised while waiting for an accepted (billed) prediction
        wait_failures=[],  # raised by the next wait_for_predict calls, in order
        drop_on_failure=False,  # the server reports the prediction failed: nothing to wait for
        limits={"v4": LIMIT, "v3.5": LIMIT},
    )

    class Estimator:
        classes_ = np.array([1, 0])  # the positive class is column 0

        def __init__(self, **kwargs: Any) -> None:
            state.estimators.append(kwargs)
            self.kwargs = kwargs
            self._pending: dict[str, Any] | None = None
            self._rows = 0

        def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Estimator":
            state.requests.append(("fit", len(X)))
            if state.fail_fit is not None:
                raise state.fail_fit
            self.model_id_ = "fit-1"
            return self

        def _bill(self, method: str, X: pd.DataFrame) -> None:
            state.requests.append((method, len(X)))
            if state.fail_predict is not None:
                raise state.fail_predict
            state.monthly += state.charge
            state.daily += state.charge
            self._rows = len(X)
            if state.fail_waiting is not None:  # a background job whose wait breaks off
                output = "probas" if method == "predict_proba" else "preds"
                self._pending = {"fitted_test_set_id": "pred-1", "output_type": output}
                raise state.fail_waiting

        def _output(self, kind: str) -> np.ndarray:
            if kind == "probas":
                rows = np.full(self._rows, 0.2), np.full(self._rows, 0.8)
                return np.column_stack(rows)
            return np.full(self._rows, 7.0)

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            self._bill("predict_proba", X)
            return self._output("probas")

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            self._bill("predict", X)
            return self._output("preds")

        def wait_for_predict(self) -> np.ndarray:
            state.requests.append(("wait_for_predict", self._rows))
            if state.wait_failures:
                error = state.wait_failures.pop(0)
                if state.drop_on_failure:
                    self._pending = None
                raise error
            kind = self._pending["output_type"]
            self._pending = None
            return self._output(kind)

        def save_model(self) -> dict[str, Any]:
            return {
                "model_id": self.model_id_,
                "params": self.kwargs,
                "n_rows": self._rows,
                "pending_prediction": self._pending,
            }

        @classmethod
        def load_model(cls, record: dict[str, Any]) -> "Estimator":
            state.requests.append(("load_model", 0))
            estimator = cls(**record["params"])
            estimator.model_id_ = record["model_id"]
            estimator._rows = record["n_rows"]
            estimator._pending = record["pending_prediction"]
            return estimator

        def get_timings(self) -> dict[str, Any]:
            return {"fit": {"queue_wait_s": 1.0}, "predict": {"predict_s": 2.0}}

    class ServiceClient:
        @classmethod
        def get_api_usage(cls, token: str) -> dict[str, int]:
            state.usage_reads += 1
            return {
                "daily_tokens_used": state.daily,
                "daily_token_limit": 40_000_000,
                "monthly_tokens_used": state.monthly,
                "monthly_token_limit": 40_000_000,
            }

        @classmethod
        def get_settings(cls) -> SimpleNamespace:
            return SimpleNamespace(model_limits=state.limits)

    def estimate_cost(X_train, X_test, *, model_version, n_estimators):
        state.quotes.append((X_train.shape[0], X_test.shape[0], model_version, n_estimators))
        return SimpleNamespace(estimated_cost=X_test.shape[0])  # one token per test row

    client = types.ModuleType("tabpfn_client")
    client.TabPFNClassifier = client.TabPFNRegressor = Estimator
    client.set_access_token = lambda token: None
    client.estimate_cost = estimate_cost
    service = types.ModuleType("tabpfn_client.client")
    service.ServiceClient = ServiceClient
    monkeypatch.setitem(sys.modules, "tabpfn_client", client)
    monkeypatch.setitem(sys.modules, "tabpfn_client.client", service)
    monkeypatch.setenv("PRIOR_LABS_API_KEY", "fake-key-for-tests")
    monkeypatch.setenv(models_tabpfn.ALLOW_ENV, "1")
    for name in (models_tabpfn.POLL_TIMEOUT_ENV, models_tabpfn.REUPLOAD_ENV):
        monkeypatch.delenv(name, raising=False)  # connect() sets them; restored afterwards
    monkeypatch.setattr(models_tabpfn, "REWAIT_PAUSE_S", 0.0)
    models_tabpfn.connect.cache_clear()
    yield state
    models_tabpfn.connect.cache_clear()


def frame(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {"x": np.arange(n, dtype=np.float32), "c": np.arange(n, dtype=np.int32) % 3 - 1}
    )


def fitted(task_type: str, **params: Any) -> models_tabpfn.TabPFNAPIModel:
    model = models_tabpfn.make_tabpfn("tabpfn4", task_type, params, seed=3)
    return model.fit(frame(50), np.arange(50) % 2, ["c"])


def test_classification_sends_one_predict_proba_request_and_measures_its_tokens(server):
    model = fitted("classification")
    pred = model.predict(frame(20))
    assert [method for method, _ in server.requests] == ["fit", "predict_proba"]  # never predict
    np.testing.assert_array_equal(pred, np.full(20, 0.2))  # the column of class 1
    assert model.last_usage_tokens() == 12_000  # the change of the monthly usage
    assert server.estimators == [
        {
            "model_path": "v4_default",
            "n_estimators": 4,
            "random_state": 3,
            "categorical_features_indices": [1],
        }
    ]


def test_regression_sends_one_predict_request(server):
    model = fitted("regression", n_estimators=1)
    assert model.predict(frame(20)).tolist() == [7.0] * 20
    assert [method for method, _ in server.requests] == ["fit", "predict"]
    assert server.estimators[0]["n_estimators"] == 1


def test_a_failed_fit_reports_its_measured_tokens_and_a_failed_predict_none(server):
    server.fail_fit = ConnectionError("upload timed out")
    model = models_tabpfn.make_tabpfn("tabpfn4", "classification", {}, seed=0)
    with pytest.raises(ConnectionError):
        model.fit(frame(50), np.arange(50) % 2, ["c"])
    assert model.last_usage_tokens() == 0  # no predict request was sent: nothing charged

    server.fail_fit, server.fail_predict = None, TimeoutError("still pending on the server")
    model = fitted("classification")
    with pytest.raises(TimeoutError):
        model.predict(frame(20))
    assert model.last_usage_tokens() is None  # may be charged later: the runner counts the quote


def test_unpriced_parameters_are_refused_before_any_request(server):
    with pytest.raises(ValueError, match="thinking_mode"):
        models_tabpfn.make_tabpfn("tabpfn4", "classification", {"thinking_mode": True})
    assert budget.estimate_tokens("tabpfn4", "classification", 10, 10, 2, {"fit_mode": "x"}) is None
    assert not server.requests and not server.quotes


@pytest.mark.parametrize(
    ("n_train", "n_cols", "row_pairs"),
    [(10_000, 28, 10**13), (10_000_000, 28, 10**13), (10_000_000, 28, 10**12), (1_000, 4_000, 1)],
)
def test_requests_are_split_like_tabpfn_client(server, n_train, n_cols, row_pairs):
    limit = LIMIT.model_copy(update={"predict_row_pairs_budget": row_pairs})
    server.limits["v4"] = limit
    expected = max(1, _rows_per_call(limit, n_cols, None, n_train, None))
    assert budget.rows_per_request("v4", n_train, n_cols) == expected


def test_every_request_is_quoted_fresh_for_every_run(server):
    server.limits["v4"] = LIMIT.model_copy(update={"predict_row_pairs_budget": 10**12})
    tokens = budget.quote_run("tabpfn4", 10_000_000, 250_000, 28)  # 100k rows per request
    assert tokens == 2 * 100_000 + 50_000
    assert server.quotes == [(10_000_000, 100_000, "v4", 4), (10_000_000, 50_000, "v4", 4)]
    budget.quote_run("tabpfn4", 10_000_000, 250_000, 28)
    assert len(server.quotes) == 4  # no cached quote: prices may change between runs


def test_check_budget_refuses_what_the_account_cannot_pay_or_cannot_tell(server, monkeypatch):
    server.monthly = 39_990_000  # 10k left this month; the daily rest is larger
    assert models_tabpfn.remaining_tokens() == 10_000
    assert budget.check_budget(9_000, None, {}) == (True, "within budget")
    allowed, reason = budget.check_budget(12_000, None, {})
    assert not allowed and reason == "estimated 12,000 tokens > 10,000 left on the account"

    def unreadable() -> int:
        raise ConnectionError("usage endpoint down")

    monkeypatch.setattr(models_tabpfn, "remaining_tokens", unreadable)
    allowed, reason = budget.check_budget(12_000, None, {})
    assert not allowed and reason.startswith("could not read the account's remaining tokens")


def test_tokens_are_looked_up_only_after_the_predictions_are_in_hand(server):
    model = fitted("classification")
    reads = server.usage_reads  # one before the fit
    model.predict(frame(20))
    assert server.usage_reads == reads  # nothing between the paid result and its saving
    assert model.last_usage_tokens() == 12_000
    assert server.usage_reads == reads + 1
    assert model.last_usage_tokens() == 12_000 and server.usage_reads == reads + 1  # once


def test_a_broken_off_wait_waits_again_without_a_new_request(server):
    kept: list[dict[str, Any]] = []
    model = fitted("classification")
    model.on_pending = kept.append
    server.fail_waiting = TimeoutError("poll timeout")  # the job runs on after the wait broke off
    server.wait_failures = [RuntimeError("Polling failed 4 times in a row")]
    pred = model.predict(frame(20))
    np.testing.assert_array_equal(pred, np.full(20, 0.2))
    methods = [method for method, _ in server.requests]
    assert methods == ["fit", "predict_proba", "wait_for_predict", "wait_for_predict"]
    assert server.monthly == 1_000 + 12_000  # billed once
    assert [record["pending_prediction"]["fitted_test_set_id"] for record in kept] == ["pred-1"]
    info = model.info()
    assert info["prediction_id"] == "pred-1" and info["rewaits"] == 2
    assert info["fit_id"] == "fit-1" and info["server_timings"]["predict"]["predict_s"] == 2.0
    assert model.last_usage_tokens() == 12_000


def test_an_interrupted_wait_keeps_the_record_of_the_paid_prediction(server):
    kept: list[dict[str, Any]] = []
    model = fitted("regression")
    model.on_pending = kept.append
    server.fail_waiting = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        model.predict(frame(20))
    assert len(kept) == 1 and kept[0]["pending_prediction"]["output_type"] == "preds"
    assert "wait_for_predict" not in [method for method, _ in server.requests]  # no waiting on
    assert model.last_usage_tokens() is None  # may be charged: the runner counts the quote


def test_a_prediction_the_server_failed_is_not_waited_for_again(server):
    model = fitted("classification")
    model.on_pending = lambda record: None
    server.fail_waiting = TimeoutError("poll timeout")
    server.wait_failures = [RuntimeError("the prediction failed")] * 5
    server.drop_on_failure = True  # the client no longer holds it
    with pytest.raises(RuntimeError, match="failed"):
        model.predict(frame(20))
    assert [m for m, _ in server.requests].count("wait_for_predict") == 1
    assert not model.still_pending()


def test_resume_fetches_a_kept_prediction_without_a_predict_request(server):
    kept: list[dict[str, Any]] = []
    model = fitted("classification")
    model.on_pending = kept.append
    server.fail_waiting = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        model.predict(frame(20))
    server.fail_waiting = None

    later = models_tabpfn.make_tabpfn("tabpfn4", "classification", {}, seed=3)  # a new process
    pred = later.resume(kept[0])
    np.testing.assert_array_equal(pred, np.full(20, 0.2))
    assert [m for m, _ in server.requests][-2:] == ["load_model", "wait_for_predict"]
    assert [m for m, _ in server.requests].count("predict_proba") == 1  # billed once in all
    info = later.info()
    assert info["resumed"] and info["usage_change_while_resuming"] == 0
    assert later.last_usage_tokens() is None  # the original charge stays unmeasured


def test_the_client_waits_long_enough_unless_told_otherwise(server, monkeypatch):
    models_tabpfn.connect()
    assert os.environ[models_tabpfn.POLL_TIMEOUT_ENV] == str(models_tabpfn.POLL_TIMEOUT_S)
    assert os.environ[models_tabpfn.REUPLOAD_ENV] == "1"
    models_tabpfn.connect.cache_clear()
    monkeypatch.setenv(models_tabpfn.POLL_TIMEOUT_ENV, "99999")
    models_tabpfn.connect()
    assert os.environ[models_tabpfn.POLL_TIMEOUT_ENV] == "99999"  # the user's setting wins


def test_variants_and_explicit_defaults():
    assert models_tabpfn.model_spec("tabpfn4_1est", {"n_estimators": 1}) == ("v4", 1)
    assert models_tabpfn.model_spec("tabpfn35_x") == ("v3.5", 8)
    assert models_tabpfn.request_spec("tabpfn4", {"n_estimators": 4}) == (
        models_tabpfn.request_spec("tabpfn4", {})
    )
    with pytest.raises(KeyError, match="Unknown TabPFN model 'tabpfn5'"):
        models_tabpfn.model_spec("tabpfn5")
    with pytest.raises(KeyError):
        models_tabpfn.model_spec("tabpfn4x")  # a variant needs the underscore


def test_only_the_requests_that_are_sent_are_quoted(server):
    tokens = budget.quote_run("tabpfn4", 10_000, 100_000, 28)  # one request covers the test set
    assert tokens == 100_000
    assert server.quotes == [(10_000, 100_000, "v4", 4)]  # no quote for a request never sent


def test_only_the_servers_word_ends_a_paid_prediction():
    ended = [PredictFailedError("failed"), RefitRequiredError("refit"), PredictionGoneError("410")]
    assert all(models_tabpfn.server_ended(err) for err in ended)
    kept = [
        TimeoutError("poll timeout"),
        RuntimeError("No API key"),
        RuntimeError("Polling prediction x failed 4 times in a row"),
        OSError(28, "No space left on device"),
        ValueError("1499 predictions for 1500 test rows"),
        FittedModelNotFoundError("Fitted model x was not found"),
        KeyboardInterrupt(),
    ]
    assert not any(models_tabpfn.server_ended(err) for err in kept)


def test_still_pending_is_true_whenever_it_cannot_tell(server, monkeypatch):
    model = models_tabpfn.make_tabpfn("tabpfn4", "classification", {}, seed=0)
    assert model.still_pending()  # nothing loaded yet (e.g. resume() failed to connect)
    monkeypatch.delenv("PRIOR_LABS_API_KEY")
    models_tabpfn.connect.cache_clear()
    prediction = {"fitted_test_set_id": "pred-1", "output_type": "probas"}
    record = {"model_id": "fit-1", "params": {}, "n_rows": 5, "pending_prediction": prediction}
    with pytest.raises(RuntimeError, match="No API key"):
        model.resume(record)
    assert model.still_pending()  # the server was never asked: the record must stay
    assert model.info()["prediction_id"] == "pred-1" and model.info()["resumed"]


# The runner with the real TabPFNAPIModel against the fake client
API_RUN = "synth__y_cls__tabpfn4__uniform__n500__s0"
API_ONLY = {"tasks": ["y_cls"], "strategies": ["uniform"], "models": ["tabpfn4"], "sizes": [500]}


def interrupted_run(server: SimpleNamespace, config: Path) -> Path:
    """A TabPFN-4 run whose wait for its accepted (billed) prediction is broken off by Ctrl-C;
    returns its pending file, which holds the client's record of the prediction."""
    server.fail_waiting = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run.run_experiment(config, **API_ONLY)
    server.fail_waiting = None
    pending = run.PENDING_DIR / f"{API_RUN}.json"
    assert json.loads(pending.read_text())["prediction_id"] == "pred-1"
    return pending


def test_a_paid_prediction_is_kept_until_its_predictions_are_saved(
    server, synthetic_config, results_dir, monkeypatch, capsys
):
    pending = interrupted_run(server, synthetic_config)
    billed, rows = server.monthly, len(ledger.load_runs())
    models_tabpfn.connect.cache_clear()  # every call below stands for a new process

    # ADVENT_ALLOW_API=1 without a key: the resume is skipped (no row), the record stays
    monkeypatch.delenv("PRIOR_LABS_API_KEY")
    assert run.run_experiment(synthetic_config, **API_ONLY).empty
    assert "no API key (PRIOR_LABS_API_KEY in .env)" in capsys.readouterr().out
    assert pending.exists() and len(ledger.load_runs()) == rows

    # ... and if the fetch is tried anyway, connect() fails before anything is loaded: kept
    monkeypatch.setattr(run, "api_token", lambda: "fake-key-for-tests")  # past the gate only
    failed = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(failed["status"]) == ["error"] and "No API key" in failed["error"].iloc[0]
    assert pending.exists()
    info = json.loads(failed["model_info"].iloc[0])
    assert info["prediction_id"] == "pred-1" and info["resumed"]

    # with the key: fetched, then the disk is full before the predictions are saved: kept
    monkeypatch.setattr(run, "api_token", models_tabpfn.api_token)
    monkeypatch.setenv("PRIOR_LABS_API_KEY", "fake-key-for-tests")
    save = run._save_predictions

    def full_disk(*args: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(run, "_save_predictions", full_disk)
    failed = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(failed["status"]) == ["error"] and "OSError" in failed["error"].iloc[0]
    assert pending.exists() and json.loads(failed["model_info"].iloc[0])["fetched_utc"]

    # the next call fetches it again, for free, and keeps it
    monkeypatch.setattr(run, "_save_predictions", save)
    done = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(done["status"]) == ["ok"] and not pending.exists()
    methods = [method for method, _ in server.requests]
    assert methods.count("predict_proba") == 1 and methods.count("load_model") == 2
    assert server.monthly == billed  # billed once, by the first attempt
    row = done.iloc[0]
    assert pd.isna(row["predict_seconds"]) and row["fit_seconds"] > 0  # the wait broke off
    info = json.loads(row["model_info"])
    assert info["usage_change_while_resuming"] == 0
    assert info["server_timings"]["predict"] == {"predict_s": 2.0}  # the server's own time


def test_the_record_goes_once_the_server_reports_the_prediction_gone(
    server, synthetic_config, results_dir
):
    pending = interrupted_run(server, synthetic_config)
    server.wait_failures = [TimeoutError("poll timeout")] * (1 + models_tabpfn.REWAITS)
    failed = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(failed["status"]) == ["error"] and pending.exists()  # still running: kept

    server.wait_failures = [PredictionGoneError("The server does not have prediction pred-1")]
    server.drop_on_failure = True  # as the client does: nothing left to wait for
    gone = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(gone["status"]) == ["error"] and not pending.exists()
    plan = run.run_experiment(synthetic_config, dry_run=True, **API_ONLY)
    assert list(plan["action"]) == ["skip"]
    assert "the server reported that its prediction failed or is gone" in plan["reason"].iloc[0]
    assert [method for method, _ in server.requests].count("predict_proba") == 1


def test_large_training_sets_always_predict_as_a_background_job(server, monkeypatch):
    fitted("classification")  # 50 rows: the client's AUTO mode decides
    assert "api_mode" not in server.estimators[-1]
    monkeypatch.setattr(models_tabpfn, "ASYNC_FROM_ROWS", 50)
    model = fitted("classification")  # from here on the server accepts it with its id at once
    assert server.estimators[-1]["api_mode"] == "async"
    model.predict(frame(20))
    assert [method for method, _ in server.requests] == ["fit", "fit", "predict_proba"]
