"""Token budget for metered API models (Prior Labs API).

Estimates are the server's own quotes (tabpfn_client.estimate_cost: free, sends only row and
column counts, uses no tokens), so they follow whatever pricing is live. Observed on
2026-12-01 (PLAN.md, Token-Budget): cost grows superlinearly with training rows up to 1M and
stays flat above, is linear in n_estimators, and grows only weakly with test rows and columns;
the minimum is 12,000 tokens per TabPFN-4 request and 10,000 per TabPFN-3.5 request.

Large test sets are split into several requests the way tabpfn-client does (row, row-pair and
cell limits per request) and every request is quoted. Quotes are never cached: prices can change
at any time (PLAN.md 4a), so every run gets a fresh one.

estimate_tokens returns 0 for local models and None for metered models when there is no key or
no quote can be obtained; check_budget refuses those runs, so the runner skips them instead of
spending tokens of unknown size. Spending itself additionally needs ADVENT_ALLOW_API=1
(advent.models_tabpfn.make_tabpfn), so dry runs can show costs without any risk.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pandas as pd

from . import models_tabpfn as api
from .schema import ATTEMPT_STATUS

METERED_PREFIX = "tabpfn"
_last_problem: dict[str, str] = {}  # model -> why its cost is unknown ("" = most recent)


def _note_problem(model: str, message: str) -> None:
    _last_problem[model] = _last_problem[""] = message


def is_metered(model: str, params: dict[str, Any] | None = None) -> bool:
    """API-backed models draw from the token budget; a local TabPFN backend would not."""
    if not model.startswith(METERED_PREFIX):
        return False
    return (params or {}).get("backend", "api") == "api"


def _quote(model_version: str, n_estimators: int, n_train: int, n_test: int, n_cols: int) -> int:
    from tabpfn_client import estimate_cost

    api.connect()
    response = estimate_cost(
        SimpleNamespace(shape=(n_train, n_cols)),
        SimpleNamespace(shape=(n_test, n_cols)),
        model_version=model_version,
        n_estimators=n_estimators,
    )
    return int(response.estimated_cost)


def rows_per_request(model_version: str, n_train: int, n_cols: int) -> int:
    """Test rows per predict request, as tabpfn-client splits them (0.11.2)."""
    limits = api.model_limits(model_version)
    return max(
        1,
        min(
            limits.test_set_max_rows,
            limits.predict_row_pairs_budget // n_train,
            limits.test_set_max_cells // n_cols,
        ),
    )


def quote_run(
    model: str, n_train: int, n_test: int, n_features: int, params: dict[str, Any] | None = None
) -> int:
    """Tokens for one fit + predict of a TabPFN model via the API (free server quote)."""
    model_version, n_estimators = api.model_spec(model, params)
    per_request = rows_per_request(model_version, n_train, n_features)
    full, rest = divmod(n_test, per_request)
    tokens = 0
    if full:  # only quote the requests that are sent: a failed quote would skip the run
        tokens += full * _quote(model_version, n_estimators, n_train, per_request, n_features)
    if rest:
        tokens += _quote(model_version, n_estimators, n_train, rest, n_features)
    return tokens


def estimate_tokens(
    model: str,
    task_type: str,
    n_train: int,
    n_test: int,
    n_features: int,
    params: dict[str, Any] | None = None,
) -> int | None:
    """Estimated tokens for one fit + predict; 0 for local models, None if unknown."""
    if not is_metered(model, params):
        return 0
    if api.api_token() is None:
        _note_problem(model, f"no API key ({api.KEY_ENVS[0]} in .env)")
        return None
    try:  # quotes are free, so they also work for dry runs without ADVENT_ALLOW_API
        return quote_run(model, n_train, n_test, n_features, params)
    except Exception as err:  # network, unknown model version, ...: refuse, do not guess
        _note_problem(model, f"no token quote: {err}")
        return None


def spent_tokens(runs: pd.DataFrame | None) -> int:
    """Tokens used so far according to runs.csv.

    Every attempt that may have reached the API counts once (status ok, error or started): the
    measured actual_tokens where available, otherwise the estimate. The rows of one attempt
    share run_id and timestamp_utc (a "started" row, its outcome, and a later evaluation of its
    saved predictions); the last of them counts, so a "started" row counts only if the process
    ended before the outcome was recorded. Failed and unfinished attempts count on purpose,
    because their requests may still be charged.
    """
    used = _attempts(runs)
    if used is None:
        return 0
    estimate = pd.to_numeric(used["est_tokens"], errors="coerce")
    if "actual_tokens" in used:
        estimate = pd.to_numeric(used["actual_tokens"], errors="coerce").fillna(estimate)
    return int(estimate.fillna(0).sum())


def unmeasured(runs: pd.DataFrame | None) -> pd.DataFrame:
    """The attempts spent_tokens counts at their estimate: metered, with no measured tokens.

    Unfinished ("started") and failed attempts whose charge could not be measured. Some were
    never billed (a process killed before its predict request), so the ledger may count more
    than the account used; `advent budget` lists them next to the account's own usage.
    """
    used = _attempts(runs)
    if used is None or "actual_tokens" not in used:
        return pd.DataFrame(columns=["run_id", "timestamp_utc", "status", "est_tokens"])
    estimate = pd.to_numeric(used["est_tokens"], errors="coerce").fillna(0)
    actual = pd.to_numeric(used["actual_tokens"], errors="coerce")
    rows = used[(estimate > 0) & actual.isna()]
    columns = [c for c in ("run_id", "timestamp_utc", "status", "est_tokens") if c in rows]
    return rows[columns].reset_index(drop=True)


def _attempts(runs: pd.DataFrame | None) -> pd.DataFrame | None:
    """One row per attempt that may have reached the API (its last row), or None."""
    if runs is None or runs.empty or "status" not in runs:
        return None
    used = runs[runs["status"].isin(ATTEMPT_STATUS)]
    if "est_tokens" not in used:
        return None
    if {"run_id", "timestamp_utc"} <= set(used.columns):
        used = used.drop_duplicates(["run_id", "timestamp_utc"], keep="last")
    return used


def check_budget(
    est_tokens: int | None,
    runs: pd.DataFrame | None,
    budget_cfg: dict[str, Any],
    max_tokens: int | None = None,
    model: str | None = None,
) -> tuple[bool, str]:
    """Decide whether a run may start. Returns (allowed, reason).

    Three limits apply to metered runs: max_tokens_per_run, the experiment's total budget
    (max_tokens or budget.max_tokens_total, counted from runs.csv) and what the account can
    still spend according to the API.
    """
    if est_tokens is None:
        reason = _last_problem.get(model or "", "token cost unknown")
        return False, reason
    if est_tokens == 0:
        return True, "not metered"
    per_run = budget_cfg.get("max_tokens_per_run")
    if per_run is not None and est_tokens > per_run:
        return False, f"estimated {est_tokens:,} tokens > max_tokens_per_run {per_run:,}"
    total = max_tokens if max_tokens is not None else budget_cfg.get("max_tokens_total")
    if total is not None:
        spent = spent_tokens(runs)
        if spent + est_tokens > total:
            return False, f"spent {spent:,} + estimated {est_tokens:,} > budget {total:,}"
    try:
        remaining = api.remaining_tokens()
    except Exception as err:
        return False, f"could not read the account's remaining tokens: {err}"
    if remaining is not None and est_tokens > remaining:
        return False, f"estimated {est_tokens:,} tokens > {remaining:,} left on the account"
    return True, "within budget"
