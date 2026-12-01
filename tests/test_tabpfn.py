"""The token-spending path against a fake tabpfn_client: what is requested, measured and quoted.

Nothing here reaches the network: tabpfn_client and tabpfn_client.client are replaced in
sys.modules by fakes that count requests and keep a usage counter like the server's.
"""

import sys
import types
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from tabpfn_client.api_models import ModelLimit
from tabpfn_client.estimator import _rows_per_call

from advent import budget, models_tabpfn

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
        fail_fit=None,
        fail_predict=None,
        limits={"v4": LIMIT, "v3.5": LIMIT},
    )

    class Estimator:
        classes_ = np.array([1, 0])  # the positive class is column 0

        def __init__(self, **kwargs: Any) -> None:
            state.estimators.append(kwargs)

        def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Estimator":
            state.requests.append(("fit", len(X)))
            if state.fail_fit is not None:
                raise state.fail_fit
            return self

        def _bill(self, method: str, X: pd.DataFrame) -> None:
            state.requests.append((method, len(X)))
            if state.fail_predict is not None:
                raise state.fail_predict
            state.monthly += state.charge
            state.daily += state.charge

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            self._bill("predict_proba", X)
            return np.column_stack([np.full(len(X), 0.2), np.full(len(X), 0.8)])

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            self._bill("predict", X)
            return np.full(len(X), 7.0)

    class ServiceClient:
        @classmethod
        def get_api_usage(cls, token: str) -> dict[str, int]:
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
