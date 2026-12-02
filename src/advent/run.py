"""Experiment runner.

run_experiment(config_path, *, tasks=None, models=None, sizes=None, strategies=None,
               dry_run=False, force=False, max_tokens=None) -> pd.DataFrame
    1. Load the config (advent.config.load_config) and the prepared dataset
       (advent.data.load_dataset); fail with a helpful message if it is not prepared, or was
       prepared with other parameters or by another PREP_VERSION. Except for dry runs, the call
       holds advent.ledger.writer_lock from planning to the last row: a second `advent run` on
       the same results is refused instead of billing the same runs twice. A call is refused
       (a dry run warns) when the prepared test set differs from the one the dataset's current
       runs were scored on (test_sha256): runs on two test sets are never mixed.
    2. Plan runs (plan_runs) for every task x strategy x model x size x seed:
       - the task pool is the train_pool rows with a non-null target; the test set is
         filtered the same way;
       - size "full" means the whole task pool (its run_id says "nfull", whatever the pool
         size); sizes above the pool size or a model's `max_n` are dropped (and logged); seeds
         come from experiment.sizes or from the model's own `sizes` mapping, capped by its
         `max_seeds`; a model's `sizes`, `strategies` and `strategy_sizes` and
         experiment.strategy_sizes restrict further.
    3. Decide each run from runs.csv with its run_hash (what decides the outcome) and eval_hash
       (how the outcome is scored). Local runs are free: done when the latest row is ok with
       the current run_hash, scored again from their saved predictions when only eval_hash
       changed ("rescore"), run otherwise. API (metered) runs are never bought again unless
       `--force --models` names them:
       - recover / resume, before anything else and even with force: the last attempt with
         the current run_hash did not finish (error or started), but it saved its predictions
         ("recover": evaluate them) or the server accepted its prediction and its record is in
         results/pending/ ("resume": fetch the result, no new predict request). Both are free.
         A resume needs the API (ADVENT_ALLOW_API=1 and a key); without it, it is skipped
         without a row and the record stays. The record goes only with the saved predictions
         or once the server has reported the prediction failed or gone (_resume);
       - done: an ok row with the current run_hash exists, whatever came after it. If a later
         row hides it (a skip under settings that were then changed back), the row is appended
         again unchanged ("restore": same timestamp_utc, so its tokens count once); if only
         eval_hash changed, it is scored again from its saved predictions ("rescore");
       - an unfinished attempt with the current run_hash whose predict request may have been
         sent (its fit had finished) and that left nothing to recover is skipped, with the
         prediction's id if known and the command that buys it again; one whose fit did not
         finish runs again (fits are free);
       - stale: it finished earlier with another run_hash (the dataset, the model's parameters
         or max_pos_frac changed), or an attempt under another run_hash may have been billed
         and did not finish. It is recorded as skipped, never re-billed silently, and the
         reason names the command that buys this run alone again; if the server still keeps
         the prediction of an attempt under other settings, it says that going back to those
         settings fetches it for free.
       force=True runs again what is done or stale, API (metered) models only when `models`
       names them, so refreshing the baselines never re-bills TabPFN.
    4. Token budget: est = advent.budget.estimate_tokens(...) (a fresh server quote per run);
       advent.budget.check_budget decides. Refused runs are recorded with status "skipped" and
       the reason in `error`, without calling the model. Models that cannot be built (e.g.
       NotImplementedError from advent.models_tabpfn) are skipped the same way.
    5. dry_run: print the plan as a table (run_id, n_train, est_tokens, cumulative tokens,
       action) and return it without fitting anything or writing anything.
    6. Otherwise, per run: an API run first appends a "started" row, so that even a killed
       process leaves the attempt in the token ledger. Then sample (advent.sampling), build
       X/y (DatasetMeta.features in order, stored dtypes) and the sample's cluster ids
       (DatasetMeta.cluster_col: validation splits hold out whole clusters), fit and predict
       inside advent.hardware.PeakMemory with separate time.perf_counter() timings. An API run
       writes results/pending/<run_id>.json between fit and predict (no predict request goes
       out before it exists), and its model adds the client's record of the prediction once
       the server has accepted it (advent.models_tabpfn). Apply advent.metrics.prior_correction
       for the strategies in PRIOR_CORRECTED, save the predictions to
       results/predictions/<run_id>.parquet (schema.PRED_COLUMNS, stamped with the attempt in
       schema.PRED_STAMP), remove the pending file, then compute metrics with TEST_WEIGHT as
       sample_weight and the bootstrap CI of the main metric (cluster bootstrap over
       DatasetMeta.cluster_col if set; replicates in results/bootstrap/<run_id>.npy), and append
       one row (schema.RUN_COLUMNS) to runs.csv right away (advent.ledger.append_run).
       A failure becomes status "error" and the experiment goes on, but after a failed API run,
       or one billed more than OVERBILL times its quote, the remaining API runs of this call
       are skipped: one systematic failure or price change must not bill them all. An
       interrupt (Ctrl-C) is recorded as an error "interrupted", then re-raised.
    Returns the rows recorded by this call ("started" rows excluded), or the plan for dry_run.

plan_runs(cfg, meta, pool_sizes) -> list[RunSpec]
run_hash(spec, cfg, data_version) -> str
eval_hash(cfg) -> str

Conventions
- runs.csv is an append-only ledger with one row per attempt (advent.ledger). It is also the
  token ledger (advent.budget.spent_tokens over the whole file, because all configs share the
  account's tokens), so rows are never rewritten. Rows that evaluate an attempt again
  (recover, resume, rescore, restore) keep its timestamp_utc, so its tokens count once.
- A skipped run is recorded only when that changes what advent.ledger.latest reports for it:
  never over an attempt with the same run_hash, and not again for the same reason.
- total_seconds = sampling + building the training matrix + fit + predict; evaluation (metrics,
  bootstrap, writing predictions) is excluded. A resumed attempt has no predict_seconds or
  total_seconds unless the attempt measured them: the wait it was sent with broke off, so its
  wall-clock predict time is unknown (model_info: predict_started_utc, fetched_utc and the
  server's own timings; advent.plots and advent.report leave it out of time medians and
  figures). peak_rss_gb covers the whole process during fit
  and predict, including the loaded pool; mem_peak_gb - mem_start_gb is what the run added
  (a lower bound: a run can reuse memory that earlier runs of the process freed).
- Probabilities are prior-corrected for case_control and spread (PRIOR_CORRECTED), whose samples
  shift the class balance by design: the correction restores the pool's positive rate (for
  spread only that rate; the mix of groups still differs). recent is not corrected: its rate
  can be a real change over time.
- Bootstrap CIs use seed 0 for every run, so all runs of a task share the same resamples, and
  the replicates of two runs give a paired comparison (advent.report).
- cost_eur stays empty: the API bills tokens, which est_tokens and actual_tokens record.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import ledger
from .budget import METERED_PREFIX, check_budget, estimate_tokens, is_metered, spent_tokens
from .budget import unmeasured as unmeasured_attempts
from .config import FULL, ConfigError, load_config, size_key
from .data import dataset_dir, get_source, load_dataset, load_meta, same_params
from .hardware import PeakMemory, git_commit, hardware_info, package_versions
from .metrics import bootstrap_interval, compute_metrics, prior_correction
from .models import get_model
from .models_tabpfn import (
    KEY_ENVS,
    SERVER_ENDED,
    api_allowed,
    api_token,
    pending_id,
    request_spec,
    server_ended,
)
from .sampling import sample_indices
from .schema import (
    ATTEMPT_STATUS,
    BOOTSTRAP_DIR,
    CLASSIFICATION_METRICS,
    MAIN_METRIC,
    PENDING_DIR,
    PRED_COLUMNS,
    PRED_STAMP,
    PREDICTIONS_DIR,
    REGRESSION_METRICS,
    ROW_ID,
    RUN_COLUMNS,
    TEST_FILE,
    TEST_WEIGHT,
    DatasetMeta,
    RunSpec,
    fingerprint,
)

MAX_MESSAGE = 1000  # characters of an error message or skip reason kept in runs.csv
METRICS_VERSION = 1  # part of eval_hash: bump it after a change to the metric code
OVERBILL = 1.10  # an API run billed above this multiple of its quote stops the call's API runs
PLAN_COLUMNS = [
    "run_id",
    "task",
    "model",
    "strategy",
    "n_train",
    "seed",
    "est_tokens",
    "cum_tokens",
    # run | recover | resume | rescore | restore (free: no new request) | skip | done
    "action",
    "reason",
]
PRIOR_CORRECTED = ("case_control", "spread")
UNFINISHED = "no outcome recorded: the run is still going, or the process ended during it"
DONE = "status ok in runs.csv"
RECOVER = "evaluate the predictions its unfinished attempt saved (no tokens)"
RESUME = "fetch the prediction the server accepted for its unfinished attempt (no tokens)"
RESCORE = "score its saved predictions again with the current bootstrap settings (no tokens)"
RESTORE = "finished earlier with the current settings; its row is shown again (no tokens)"
# The stamp fields of a predictions file that fill a recovered row (a "started" row lacks them)
MEASURED = (
    "fit_seconds",
    "predict_seconds",
    "total_seconds",
    "peak_rss_gb",
    "peak_vram_gb",
    "mem_start_gb",
    "mem_peak_gb",
    "n_pos_train",
    "n_pos_groups",
    "train_prevalence",
)
_METRICS = {"classification": CLASSIFICATION_METRICS, "regression": REGRESSION_METRICS}
# A prediction's id as tabpfn-client names it in its errors ("Prediction <id> failed", "polling
# prediction <id>"); never any other id in a message, such as a fit's or a trace's.
_PREDICTION_ID = re.compile(
    r"\b[Pp]rediction ([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b"
)
# tabpfn-client errors after which the server has no result to fetch (it may still have billed)
_SERVER_ENDED = re.compile(rf"\b({'|'.join(SERVER_ENDED)})\b")


# ---------------------------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------------------------
def plan_runs(cfg: dict[str, Any], meta: DatasetMeta, pool_sizes: dict[str, int]) -> list[RunSpec]:
    """Every run of a validated config, in execution order.

    Order: task -> strategy -> model -> size (ascending) -> seed, so an interrupted experiment
    leaves the cheap runs done. pool_sizes maps task name -> rows in its task pool. Sizes above
    the pool or a model's max_n, and strategies a task cannot use, are dropped with a note.
    """
    exp = cfg["experiment"]
    notes: list[str] = []
    specs: list[RunSpec] = []
    for task in cfg["tasks"]:
        name, task_type, target = task["name"], task["type"], task["target"]
        if meta.targets.get(target) != task_type:
            raise ConfigError(
                f"task {name!r}: {target!r} is not a {task_type} target of dataset {meta.name!r} "
                f"(targets: {meta.targets})"
            )
        sizes = _resolve_sizes(exp["sizes"], pool_sizes[name], name, notes)
        for strategy in exp["strategies"]:
            problem = _strategy_problem(strategy, task_type, meta)
            if problem:
                notes.append(f"{name}: strategy {strategy} dropped ({problem})")
                continue
            for model, opts in exp["models"].items():
                if strategy not in opts.get("strategies", [strategy]):
                    continue
                own_sizes = opts.get("sizes")
                strategy_sizes = opts.get("strategy_sizes", {}).get(
                    strategy, exp["strategy_sizes"].get(strategy)
                )
                keys = [
                    key
                    for key in sizes
                    if (own_sizes is None or key in own_sizes)
                    and (strategy_sizes is None or key in strategy_sizes)
                ]
                chosen = _model_sizes(sizes, keys, opts, f"{name}/{model}", notes)
                for n_train, n_seeds, full in chosen:
                    specs += [
                        RunSpec(
                            config=cfg.get("config_name", cfg["name"]),
                            dataset=cfg["name"],
                            task=name,
                            task_type=task_type,
                            target=target,
                            model=model,
                            strategy=strategy,
                            n_train=n_train,
                            seed=seed,
                            full=full,
                        )
                        for seed in range(n_seeds)
                    ]
    for note in dict.fromkeys(notes):
        print(f"[plan] {note}")
    return specs


def run_hash(spec: RunSpec, cfg: dict[str, Any], data_version: str) -> str:
    """Fingerprint of what decides a run's outcome besides its run_id.

    The prepared data (DatasetMeta.version), the model's params and, for case_control samples,
    max_pos_frac. For TabPFN models the params are what the request sends with every default
    filled in (advent.models_tabpfn.request_spec), so writing out a default changes nothing.
    How a run is scored (bootstrap settings) is not part of it: that is eval_hash, and a change
    there scores the saved predictions again instead of running anything again.
    """
    exp = cfg["experiment"]
    params = exp["models"][spec.model]["params"]
    if spec.model.startswith(METERED_PREFIX):
        # an unknown name or param is refused later, with the reason, before any request
        with contextlib.suppress(KeyError, ValueError):
            params = request_spec(spec.model, params)
    return fingerprint(
        {
            "data_version": data_version,
            "params": params,
            "max_pos_frac": exp["max_pos_frac"] if spec.strategy == "case_control" else None,
        }
    )


def eval_hash(cfg: dict[str, Any]) -> str:
    """Fingerprint of how runs are scored: the bootstrap settings and METRICS_VERSION."""
    return fingerprint(
        {"bootstrap": cfg["experiment"]["bootstrap"], "metrics_version": METRICS_VERSION}
    )


def _resolve_sizes(
    sizes: dict[int | str, int], pool: int, task: str, notes: list[str]
) -> dict[int | str, tuple[int, int]]:
    """size key -> (n_train, seeds) for the sizes that fit into the task pool."""
    resolved = {}
    for key, n_seeds in sizes.items():
        n_train = pool if key == FULL else key
        if not 1 <= n_train <= pool:
            notes.append(f"{task}: size {key} dropped (the task pool has {pool:,} rows)")
            continue
        resolved[key] = (n_train, n_seeds)
    return resolved


def _model_sizes(
    sizes: dict[int | str, tuple[int, int]],
    keys: list[int | str],
    opts: dict[str, Any],
    label: str,
    notes: list[str],
) -> list[tuple[int, int, bool]]:
    """Ascending (n_train, seeds, full) of the chosen size keys: the model's own seeds if it
    lists them, under its max_n and max_seeds. "full" equal to a listed size is that size."""
    max_n, max_seeds, own = opts.get("max_n"), opts.get("max_seeds"), opts.get("sizes")
    chosen: dict[int, tuple[int, bool]] = {}
    for key in keys:
        n_train, n_seeds = sizes[key]
        if own is not None:
            n_seeds = own[key]
        if max_n is not None and n_train > max_n:
            notes.append(f"{label}: size {n_train:,} dropped (above max_n {max_n:,})")
            continue
        if max_seeds is not None:
            n_seeds = min(n_seeds, max_seeds)
        seeds, full = chosen.get(n_train, (0, True))
        chosen[n_train] = (max(n_seeds, seeds), full and key == FULL)
    return sorted((n_train, seeds, full) for n_train, (seeds, full) in chosen.items())


def _strategy_problem(strategy: str, task_type: str, meta: DatasetMeta) -> str | None:
    """Why a strategy cannot be used for a task, or None."""
    if strategy == "case_control" and task_type != "classification":
        return "needs a binary target"
    if strategy == "recent" and meta.time_col is None:
        return "the dataset has no time column"
    if strategy == "spread" and meta.group_col is None:
        return "the dataset has no group column"
    return None


@dataclass(frozen=True)
class _History:
    """What runs.csv says about the runs, read once per call."""

    state: dict[str, dict[str, Any]]  # run_id -> the row advent.ledger.latest picks
    attempt: dict[tuple[str, str], dict[str, Any]]  # (run_id, run_hash) -> its last attempt row
    ok: dict[tuple[str, str], dict[str, Any]]  # (run_id, run_hash) -> its last ok row
    finished: dict[str, dict[str, Any]]  # run_id -> its last ok row, whatever its run_hash
    attempts_of: dict[str, list[dict[str, Any]]]  # run_id -> `attempt` rows of all its run_hashes

    @classmethod
    def read(cls, runs: pd.DataFrame) -> _History:
        def rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
            return [{k: _plain(v) for k, v in row.items()} for row in frame.to_dict("records")]

        attempts = rows(runs[runs["status"].isin(ATTEMPT_STATUS)])
        ok = [row for row in attempts if row["status"] == "ok"]
        attempt = {(row["run_id"], row["run_hash"]): row for row in attempts}
        attempts_of: dict[str, list[dict[str, Any]]] = {}
        for (run_id, _), row in attempt.items():
            attempts_of.setdefault(run_id, []).append(row)
        return cls(
            state={row["run_id"]: row for row in rows(ledger.latest(runs))},
            attempt=attempt,
            ok={(row["run_id"], row["run_hash"]): row for row in ok},
            finished={row["run_id"]: row for row in ok},
            attempts_of=attempts_of,
        )


@dataclass(frozen=True)
class _Planned:
    """A planned run with its run_hash and what to do about it."""

    spec: RunSpec
    run_hash: str
    metered: bool
    action: str  # done | skip | recover | resume | rescore | restore | run
    reason: str
    source: dict[str, Any] | None = field(default=None)  # the row recover/rescore/... start from
    pending: dict[str, Any] | None = field(default=None)  # resume: the results/pending record


@dataclass(frozen=True)
class _Context:
    """What _decide needs besides the run and its history."""

    data_version: str
    eval_hash: str
    config_path: str


def _decide(
    spec: RunSpec, key: str, metered: bool, rerun: bool, history: _History, ctx: _Context
) -> _Planned:
    """What to do about one run; see step 3 of the module docstring."""
    run_id = spec.run_id
    state = history.state.get(run_id)

    def plan(action: str, reason: str = "", **extra: Any) -> _Planned:
        return _Planned(spec, key, metered, action, reason, **extra)

    if not metered:
        if rerun or state is None or state["run_hash"] != key or state["status"] != "ok":
            return plan("run")
        if state["eval_hash"] != ctx.eval_hash:
            return plan("rescore", RESCORE, source=state) if _stamped(state) else plan("run")
        return plan("done", DONE)

    attempt = history.attempt.get((run_id, key))
    if attempt is not None and attempt["status"] != "ok":  # it did not finish: free ways first
        if _predictions_of(attempt):
            return plan("recover", RECOVER, source=attempt)
        if _held(attempt):
            return plan("resume", RESUME, source=attempt, pending=_pending_of(attempt))
    if rerun:
        return plan("run")
    ok = history.ok.get((run_id, key))
    if ok is not None:
        shown = state is not None and _same_attempt(state, ok) and state["status"] == "ok"
        if ok["eval_hash"] != ctx.eval_hash and _stamped(ok):
            return plan("rescore", RESCORE, source=ok)  # appended, so it is shown again too
        if not shown:
            return plan("restore", RESTORE, source=ok)
        return plan("done", DONE)
    if attempt is not None:  # unfinished, nothing to recover or resume
        if _maybe_billed(attempt):
            return plan("skip", _billed_reason(spec, attempt, ctx))
        return plan("run")  # its fit never finished: no predict request went out
    others = history.attempts_of.get(run_id, [])  # all under other settings by now
    held = next((row for row in others if _held(row)), None)  # the server keeps its prediction
    if run_id in history.finished:
        return plan("skip", _stale_reason(spec, history.finished[run_id], ctx, held=held))
    billed = [row for row in others if _maybe_billed(row)]
    if billed:  # unfinished under other settings: as stale as a finished run
        return plan("skip", _stale_reason(spec, held or billed[-1], ctx, finished=False, held=held))
    return plan("run")


def _same_attempt(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("run_id", "timestamp_utc", "run_hash")
    return all(a.get(k) == b.get(k) for k in keys)


def _maybe_billed(attempt: dict[str, Any]) -> bool:
    """Whether an unfinished API attempt may have sent its predict request.

    The runner sends it only after the fit has finished and results/pending/<run_id>.json
    exists, so a failed attempt with fit_seconds, any attempt with a pending file and any that
    saved predictions may have.
    """
    if attempt["status"] == "error" and attempt.get("fit_seconds") is not None:
        return True
    return _pending_of(attempt) is not None or _predictions_of(attempt)


def _held(attempt: dict[str, Any]) -> bool:
    """Whether the server accepted the attempt's prediction and its record is kept in
    results/pending/: fetching it costs nothing while the server keeps the result."""
    pending = _pending_of(attempt)
    return pending is not None and pending.get("model_record") is not None


def _force_command(spec: RunSpec, ctx: _Context) -> str:
    size = FULL if spec.full else spec.n_train
    return (
        f"uv run advent run --config {ctx.config_path} --force --models {spec.model} --tasks "
        f"{spec.task} --strategies {spec.strategy} --sizes {size} (all seeds of that size; "
        "--dry-run first)"
    )


def _billed_reason(spec: RunSpec, attempt: dict[str, Any], ctx: _Context) -> str:
    identity = _prediction_id(attempt)
    if _SERVER_ENDED.search(str(attempt.get("error") or "")):
        fetch = "the server reported that its prediction failed or is gone, so nothing to fetch"
    elif identity:
        fetch = (
            "to fetch it free for a day after it completes: tabpfn_client.service_wrapper."
            f'InferenceClient.wait_for_predict("{identity}")'
        )
    else:
        fetch = "its prediction id is unknown"
    return (
        f"its attempt of {attempt['timestamp_utc']} may have been billed (its predict request "
        f"may have been sent) and saved no predictions; {fetch}; to buy it again: "
        f"{_force_command(spec, ctx)}"
    )


def _stale_reason(
    spec: RunSpec,
    old: dict[str, Any],
    ctx: _Context,
    *,
    finished: bool = True,
    held: dict[str, Any] | None = None,
) -> str:
    """Why a run under other settings is skipped. `old` is its finished row (finished=True) or
    an unfinished attempt that may have been billed; `held`, an attempt under other settings
    whose prediction the server keeps (_held): going back to its settings fetches it free."""
    keeps = (
        "the server keeps its prediction for at least a day after it completes, and going back "
        "to those settings fetches it for free (no new request)"
    )
    if finished:
        reason = (
            f"finished earlier with other settings ({_what_changed(old, ctx)}), so it is not "
            "shown with the current ones"
        )
        if held is not None:
            reason += (
                f"; its attempt of {held['timestamp_utc']} under other settings "
                f"({_what_changed(held, ctx)}) did not finish, but {keeps}"
            )
        return f"{reason}; to spend tokens on it again: {_force_command(spec, ctx)}"
    if held is not None:
        return (
            f"its attempt of {held['timestamp_utc']} under other settings "
            f"({_what_changed(held, ctx)}) may have been billed and did not finish, but {keeps}; "
            f"to spend tokens on it with the current settings instead: {_force_command(spec, ctx)}"
        )
    return (
        f"its attempt of {old['timestamp_utc']} under other settings ({_what_changed(old, ctx)}) "
        "may have been billed and left no result; to spend tokens on it with the current "
        f"settings: {_force_command(spec, ctx)}"
    )


def _what_changed(old: dict[str, Any], ctx: _Context) -> str:
    if old.get("data_version") != ctx.data_version:
        return "the prepared dataset changed"
    return "the model's parameters or max_pos_frac changed"


def _prediction_id(attempt: dict[str, Any]) -> str | None:
    """The id of an attempt's prediction: from its pending file, its model_info, or else the
    error text, where only an id tabpfn-client calls a prediction's counts (_PREDICTION_ID)."""
    pending = _pending_of(attempt)
    if pending is not None and pending.get("prediction_id"):
        return str(pending["prediction_id"])
    try:
        identity = json.loads(attempt.get("model_info") or "{}").get("prediction_id")
    except (TypeError, ValueError, AttributeError):
        identity = None
    if identity:
        return str(identity)
    found = _PREDICTION_ID.search(str(attempt.get("error") or ""))
    return found.group(1) if found else None


# ---------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _TaskInfo:
    """Cheap facts about a task, known before any of its runs starts."""

    pool_rows: int
    test_rows: int
    pool_prevalence: float | None  # classification only


@dataclass
class _TaskData:
    """A task's sampling arrays and test set, built once and shared by its runs."""

    positions: np.ndarray | None  # task pool rows in the train pool (None: every row)
    y: np.ndarray  # target over the task pool
    time: np.ndarray | None
    groups: np.ndarray | None  # group codes over the task pool (spread sampling)
    clusters: np.ndarray | None  # cluster codes over the task pool (validation splits)
    X_test: pd.DataFrame
    y_test: np.ndarray
    weight: np.ndarray
    test_clusters: np.ndarray | None  # cluster codes of the test rows (bootstrap)
    row_id: np.ndarray


def run_experiment(
    config_path: str | Path,
    *,
    tasks: list[str] | None = None,
    models: list[str] | None = None,
    sizes: list[int | str] | None = None,
    strategies: list[str] | None = None,
    dry_run: bool = False,
    force: bool = False,
    max_tokens: int | None = None,
) -> pd.DataFrame:
    """Plan and run the experiments of one config; see the module docstring."""
    cfg = _select(load_config(config_path), tasks, models, sizes, strategies)
    meta = _prepared_meta(cfg, config_path)
    options = {"models": models, "dry_run": dry_run, "force": force, "max_tokens": max_tokens}
    if dry_run:
        return _plan_and_run(cfg, meta, str(config_path), **options)
    with ledger.writer_lock():
        return _plan_and_run(cfg, meta, str(config_path), **options)


def _plan_and_run(
    cfg: dict[str, Any],
    meta: DatasetMeta,
    config_path: str,
    *,
    models: list[str] | None,
    dry_run: bool,
    force: bool,
    max_tokens: int | None,
) -> pd.DataFrame:
    targets = [task["target"] for task in cfg["tasks"]]
    columns = targets if dry_run else [*meta.features, *targets]
    train, test, meta = load_dataset(cfg["name"], columns=list(dict.fromkeys(columns)))
    info = {task["name"]: _task_info(task, train, test) for task in cfg["tasks"]}
    specs = plan_runs(cfg, meta, {name: task.pool_rows for name, task in info.items()})

    exp, n_features, data_version = cfg["experiment"], len(meta.features), meta.version()
    test_sha = _file_sha256(dataset_dir(cfg["name"]) / TEST_FILE)
    runs = ledger.load_runs()
    changed = _test_set_changed(runs, cfg["name"], data_version, test_sha)
    if changed and not dry_run:
        raise RuntimeError(changed)
    if changed:
        print(f"[dry-run] warning: {changed}")
    history = _History.read(runs)
    ctx = _Context(data_version, eval_hash(cfg), config_path)
    planned = []
    for spec in specs:
        metered = is_metered(spec.model, exp["models"][spec.model]["params"])
        key = run_hash(spec, cfg, data_version)
        rerun = force and (not metered or models is not None)
        planned.append(_decide(spec, key, metered, rerun, history, ctx))
    if dry_run:
        return _dry_run(cfg, planned, info, n_features, runs, max_tokens)

    todo = [item for item in planned if item.action != "done"]
    print(
        f"[run] {cfg['config_name']}: {len(planned)} runs planned, {len(planned) - len(todo)} "
        f"already done, {len(todo)} to go",
        flush=True,
    )
    commit = _environment()["git_commit"]
    paying = api_allowed() and api_token() is not None  # else API runs are skipped, not paid
    if (
        (commit == "nogit" or commit.endswith("-dirty"))
        and paying
        and any(item.metered and item.action == "run" for item in todo)
    ):
        print(
            f"[run] warning: API runs will record git commit {commit!r}: commit the code and "
            "the configs first, so that paid results can be traced to them",
            flush=True,
        )
    written: list[dict[str, Any]] = []
    counts = {"ok": 0, "skipped": 0, "error": 0}
    tokens = 0
    arrays = _TaskArrays(cfg, train, test, meta)
    stop: str | None = None  # why the remaining API runs of this call are skipped
    started = time.perf_counter()
    for i, item in enumerate(todo, 1):
        spec = item.spec
        params = exp["models"][spec.model]["params"]
        task = info[spec.task]
        note = ""
        if item.action in ("recover", "rescore"):
            row = _from_predictions(item.source, spec, arrays.get(spec.task), exp, ctx, test_sha)
            note = " (evaluated from saved predictions)"
        elif item.action == "restore":
            row = {column: item.source.get(column) for column in RUN_COLUMNS}
            note = " (finished earlier with these settings; shown again)"
        elif item.action == "resume":
            row = _resume_row(item, test_sha)
            try:
                model = get_model(spec.model, spec.task_type, params, seed=spec.seed)
                if api_token() is None:  # the fetch could only fail; its record must stay
                    raise RuntimeError(f"no API key ({KEY_ENVS[0]} in .env)")
            except Exception as err:  # ADVENT_ALLOW_API off, no key: the next call tries again
                message = (
                    "fetching the prediction its attempt paid for costs no tokens but needs the "
                    "API; the server keeps it for at least a day after it completes, and its "
                    f"record stays in results/pending/: {str(err) or type(err).__name__}"
                )
                row.update(status="skipped", error=_clip(message))
            else:
                try:
                    _resume(row, item, model, arrays.get(spec.task), exp, ctx)
                except BaseException:  # _resume recorded the interrupt in the row
                    ledger.append_run(row)
                    raise
                note = " (fetched the prediction the server had accepted)"
                if row["status"] == "error":
                    stop = (
                        f"stopped after fetching {spec.run_id} failed: fix the cause (its error "
                        "says it), then run again"
                    )
        else:
            row = _base_row(spec, task, n_features, params, data_version, item.run_hash)
            row.update(eval_hash=ctx.eval_hash, test_sha256=test_sha)
            allowed, reason = item.action == "run", item.reason
            if allowed and item.metered and stop is not None:
                allowed, reason = False, stop
            if allowed:
                est = estimate_tokens(
                    spec.model, spec.task_type, spec.n_train, task.test_rows, n_features, params
                )
                row["est_tokens"] = est
                spent = ledger.load_runs() if est else None  # only metered runs need the ledger
                allowed, reason = check_budget(
                    est, spent, cfg["budget"], max_tokens, model=spec.model
                )
            if allowed:
                try:
                    model = get_model(spec.model, spec.task_type, params, seed=spec.seed)
                except Exception as err:  # e.g. an API model that is switched off: skip, not fail
                    allowed, reason = False, f"model unavailable: {str(err) or type(err).__name__}"
            if allowed:
                data = arrays.get(spec.task)
                pending = _Pending(row) if item.metered else None
                if pending is not None:  # write-ahead: in the ledger before any request
                    ledger.append_run({**row, "status": "started", "error": UNFINISHED})
                    model.on_pending = pending.keep
                try:
                    _run_one(row, spec, model, data, train, meta, exp, ctx, pending)
                except BaseException:  # _run_one recorded the interrupt in the row
                    ledger.append_run(row)
                    raise
                measured, est = row["actual_tokens"], row["est_tokens"]
                tokens += measured if measured is not None else est or 0
                if item.metered and row["status"] == "error":
                    stop = f"stopped after {spec.run_id} failed: fix the cause, then run again"
                elif item.metered and measured is not None and est and measured > OVERBILL * est:
                    stop = (
                        f"stopped after {spec.run_id} was billed {measured:,} tokens against a "
                        f"quote of {est:,}: check the pricing, then run again"
                    )
                    print(f"[run] warning: {stop}", flush=True)
            else:
                row.update(status="skipped", error=_clip(reason))
                note = " ".join(str(reason).split())  # printed whole: it may end in a command
        if row["status"] != "skipped" or _records_skip(history.state.get(spec.run_id), row):
            ledger.append_run(row)
            written.append(row)
        counts[row["status"]] += 1
        print(_progress(i, len(todo), row, note), flush=True)

    print(
        f"[run] {cfg['config_name']}: {counts['ok']} ok, {counts['skipped']} skipped, "
        f"{counts['error']} errors in {time.perf_counter() - started:.0f} s, {tokens:,} tokens "
        f"-> {ledger.RUNS_CSV}",
        flush=True,
    )
    return pd.DataFrame(written, columns=RUN_COLUMNS)


def _select(
    cfg: dict[str, Any],
    tasks: list[str] | None,
    models: list[str] | None,
    sizes: list[int | str] | None,
    strategies: list[str] | None,
) -> dict[str, Any]:
    """Restrict a config to the requested tasks, models, sizes and strategies (config order)."""
    exp = cfg["experiment"]
    if tasks is not None:
        _require_known("tasks", tasks, [task["name"] for task in cfg["tasks"]])
        cfg["tasks"] = [task for task in cfg["tasks"] if task["name"] in tasks]
    if models is not None:
        _require_known("models", models, list(exp["models"]))
        exp["models"] = {name: opts for name, opts in exp["models"].items() if name in models}
    if sizes is not None:
        keys = [size_key(size) for size in sizes]
        _require_known("sizes", keys, list(exp["sizes"]))
        exp["sizes"] = {key: seeds for key, seeds in exp["sizes"].items() if key in keys}
    if strategies is not None:
        _require_known("strategies", strategies, exp["strategies"])
        exp["strategies"] = [name for name in exp["strategies"] if name in strategies]
    return cfg


def _require_known(kind: str, requested: list[Any], available: list[Any]) -> None:
    unknown = [item for item in requested if item not in available]
    if unknown:
        raise ConfigError(f"unknown {kind} {unknown}; the config has {available}")


def _prepared_meta(cfg: dict[str, Any], config_path: str | Path) -> DatasetMeta:
    """The dataset's meta, if it was prepared with exactly the config's dataset parameters by
    the current preparation code."""
    hint = f"Run: uv run advent data --config {config_path}"
    try:
        meta = load_meta(cfg["name"])
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset {cfg['name']!r} is not prepared yet. {hint}") from None
    if not same_params(meta.params, cfg["dataset"]):
        raise RuntimeError(
            f"Dataset {cfg['name']!r} was prepared with other parameters than {config_path} "
            f"specifies now. {hint}"
        )
    if meta.prep_version != get_source(meta.source).PREP_VERSION:
        raise RuntimeError(
            f"Dataset {cfg['name']!r} was prepared by an older version of the preparation code. "
            f"{hint}"
        )
    return meta


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _test_set_changed(runs: pd.DataFrame, dataset: str, version: str, sha: str) -> str | None:
    """Why the dataset's current runs were scored on another test set than the prepared one."""
    rows = runs[(runs["dataset"] == dataset) & (runs["data_version"] == version)]
    others = sorted(set(rows["test_sha256"].dropna()) - {sha})
    if not others:
        return None
    return (
        f"the prepared test set of {dataset!r} (sha256 {sha[:12]}) is not the one its runs on "
        f"data_version {version} were scored on ({', '.join(o[:12] for o in others)}). The "
        "preparation was not reproduced exactly: restore that test.parquet, or change the "
        "preparation (PREP_VERSION) so that the data gets a new data_version"
    )


def _task_info(task: dict[str, Any], train: pd.DataFrame, test: pd.DataFrame) -> _TaskInfo:
    target = train[task["target"]]
    return _TaskInfo(
        pool_rows=int(target.notna().sum()),
        test_rows=int(test[task["target"]].notna().sum()),
        pool_prevalence=float(target.mean()) if task["type"] == "classification" else None,
    )


class _TaskArrays:
    """The _TaskData of one task at a time: building the next frees the previous."""

    def __init__(
        self, cfg: dict[str, Any], train: pd.DataFrame, test: pd.DataFrame, meta: DatasetMeta
    ) -> None:
        self._sources = (cfg, train, test, meta)
        self._task: str | None = None
        self._data: _TaskData | None = None

    def get(self, task: str) -> _TaskData:
        if self._data is None or self._task != task:
            cfg, train, test, meta = self._sources
            self._data = None  # free the previous task's arrays before building the next
            self._data = _task_data(cfg, task, train, test, meta)
            self._task = task
        return self._data


def _task_data(
    cfg: dict[str, Any], name: str, train: pd.DataFrame, test: pd.DataFrame, meta: DatasetMeta
) -> _TaskData:
    """Sampling arrays over the task pool (rows with a target) and the filtered test set."""
    task = next(task for task in cfg["tasks"] if task["name"] == name)
    target = task["target"]
    mask = train[target].notna().to_numpy()
    positions = None if mask.all() else np.flatnonzero(mask)

    def pool(values: np.ndarray) -> np.ndarray:
        return values if positions is None else values[positions]

    test = test[test[target].notna()]
    y, y_test = pool(train[target].to_numpy()), test[target].to_numpy()
    if task["type"] == "classification":  # int8 0/1 as the contract says, whatever was stored
        y, y_test = y.astype(np.int8, copy=False), y_test.astype(np.int8, copy=False)
    groups = pool(_codes(train[meta.group_col])) if meta.group_col else None
    if meta.cluster_col is None:
        clusters = None
    elif meta.cluster_col == meta.group_col:
        clusters = groups
    else:
        clusters = pool(_codes(train[meta.cluster_col]))
    return _TaskData(
        positions=positions,
        y=y,
        time=pool(_datetimes(train[meta.time_col])) if meta.time_col else None,
        groups=groups,
        clusters=clusters,
        X_test=test[meta.features],
        y_test=y_test,
        weight=test[TEST_WEIGHT].to_numpy(),
        test_clusters=_codes(test[meta.cluster_col]) if meta.cluster_col else None,
        row_id=test[ROW_ID].to_numpy(),
    )


def _datetimes(column: pd.Series) -> np.ndarray:
    """datetime64 values; parquet dates arrive in pandas as Python date objects."""
    return pd.to_datetime(column).to_numpy()


def _codes(column: pd.Series) -> np.ndarray:
    """Compact int32 labels for entity ids such as serial numbers (-1 = missing)."""
    return pd.factorize(column)[0].astype(np.int32)


def _base_row(
    spec: RunSpec,
    task: _TaskInfo,
    n_features: int,
    params: dict[str, Any],
    data_version: str,
    key: str,
) -> dict[str, Any]:
    """The fields of a run's row that are known before it runs."""
    return {
        "run_id": spec.run_id,
        # milliseconds: two attempts of a run never share a timestamp, which identifies one
        "timestamp_utc": _now(),
        "config": spec.config,
        "dataset": spec.dataset,
        "task": spec.task,
        "task_type": spec.task_type,
        "target": spec.target,
        "model": spec.model,
        "backend": "api" if is_metered(spec.model, params) else "local",
        "strategy": spec.strategy,
        "n_train": spec.n_train,
        "seed": spec.seed,
        "data_version": data_version,
        "run_hash": key,
        "n_test": task.test_rows,
        "n_features": n_features,
        "pool_prevalence": task.pool_prevalence,
        "metric_main_name": MAIN_METRIC[spec.task_type],
        "est_tokens": None,
        "actual_tokens": None,
        **_environment(),
    }


@functools.cache
def _environment() -> dict[str, Any]:
    """Hardware, software and git state, captured once per process."""
    info = hardware_info()
    return {
        "git_commit": git_commit(),
        "hardware_cpu": info["cpu"],
        "hardware_gpu": info["gpu"],
        "hardware_ram_gb": info["ram_gb"],
        "hardware_os": info["os"],
        "python_version": info["python"],
        "package_versions": _json(package_versions()),
    }


class _Pending:
    """results/pending/<run_id>.json of one API attempt (schema.PENDING_DIR)."""

    ROW_FIELDS = ("fit_seconds", "n_pos_train", "n_pos_groups", "train_prevalence", "est_tokens")

    def __init__(self, row: dict[str, Any]) -> None:
        self._row = row
        self._path = PENDING_DIR / f"{row['run_id']}.json"
        self._record: dict[str, Any] | None = None
        self._started: str | None = None

    def mark(self) -> None:
        """After the fit, before the predict request: the request may be billed from now on.

        Keeps the wall-clock time (UTC) of the request: a resumed attempt reports it."""
        self._started = _now()
        self._write()

    def keep(self, record: dict[str, Any]) -> None:
        """The client's record of the prediction the server accepted (tabpfn-client)."""
        self._record = record
        self._write()

    def drop(self) -> None:
        self._path.unlink(missing_ok=True)

    def _write(self) -> None:
        content = {
            "run_id": self._row["run_id"],
            "timestamp_utc": self._row["timestamp_utc"],
            "run_hash": self._row["run_hash"],
            "stage": "predicting",
            "predict_started_utc": self._started,
            "prediction_id": pending_id(self._record),
            "model_record": self._record,
            "row": {name: self._row.get(name) for name in self.ROW_FIELDS},
        }
        _write_json(self._path, content)


def _pending_of(attempt: dict[str, Any]) -> dict[str, Any] | None:
    """The pending file of exactly this attempt, or None."""
    path = PENDING_DIR / f"{attempt['run_id']}.json"
    try:
        content = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return content if _same_attempt(content, attempt) else None


def _run_one(
    row: dict[str, Any],
    spec: RunSpec,
    model: Any,
    task: _TaskData,
    train: pd.DataFrame,
    meta: DatasetMeta,
    exp: dict[str, Any],
    ctx: _Context,
    pending: _Pending | None = None,
) -> None:
    """Run one experiment and fill its row.

    A failure becomes status "error"; an interrupt (Ctrl-C) is recorded the same way, as
    "interrupted", and then raised again. The model's measured tokens are asked for only after
    the predictions are saved.
    """
    row["backend"] = model.backend
    interrupt: BaseException | None = None
    try:
        _fit_and_evaluate(row, spec, model, task, train, meta, exp, ctx, pending)
        row["status"] = "ok"
    except Exception as err:  # recorded, then the experiment goes on (MemoryError included)
        row.update(status="error", error=_clip(f"{type(err).__name__}: {err}"))
    except BaseException as err:  # KeyboardInterrupt, SystemExit
        row.update(status="error", error="interrupted")
        interrupt = err
    getters = {
        "model_version": model.version,
        "model_info": lambda: _json(model.info()),
        "actual_tokens": model.last_usage_tokens,
    }
    for column, getter in getters.items():
        try:
            row[column] = getter()
        except Exception:  # e.g. info() of a model whose fit failed: leave the field empty
            row[column] = None
    if interrupt is not None:
        raise interrupt


def _fit_and_evaluate(
    row: dict[str, Any],
    spec: RunSpec,
    model: Any,
    task: _TaskData,
    train: pd.DataFrame,
    meta: DatasetMeta,
    exp: dict[str, Any],
    ctx: _Context,
    pending: _Pending | None = None,
) -> None:
    start = time.perf_counter()
    sample = sample_indices(
        len(task.y),
        spec.n_train,
        spec.seed,
        spec.strategy,
        y=task.y if spec.task_type == "classification" else None,
        time=task.time,
        groups=task.groups,
        max_pos_frac=exp["max_pos_frac"],
    )
    rows = sample if task.positions is None else task.positions[sample]
    # one copy of the sample's feature columns, never of the whole pool or of other columns
    X = train.iloc[rows, train.columns.get_indexer(meta.features)]
    y = task.y[sample]
    groups = None if task.clusters is None else task.clusters[sample]
    correct = spec.task_type == "classification" and spec.strategy in PRIOR_CORRECTED
    if spec.task_type == "classification":
        row["n_pos_train"] = int(y.sum())
        row["train_prevalence"] = row["n_pos_train"] / len(y)
        entities = task.groups if task.groups is not None else task.clusters
        if entities is not None:
            row["n_pos_groups"] = int(np.unique(entities[sample][y == 1]).size)
        if correct and not 0 < row["train_prevalence"] < 1:  # checked before anything is billed
            raise ValueError(f"the {spec.strategy} sample has one class only: nothing to correct")

    memory = PeakMemory()
    try:
        with memory:
            fit_start = time.perf_counter()
            model.fit(X, y, meta.categorical, groups=groups)
            predict_start = time.perf_counter()
            row["fit_seconds"] = round(predict_start - fit_start, 4)
            if pending is not None:
                pending.mark()  # no predict request goes out before this file exists
            pred = np.asarray(model.predict(task.X_test), dtype=np.float64)
            end = time.perf_counter()
    finally:  # also after a failure: the peak memory of an OOM is worth reporting
        for column in ("peak_rss_gb", "peak_vram_gb", "mem_start_gb", "mem_peak_gb"):
            row[column] = getattr(memory, column, None)
    row["predict_seconds"] = round(end - predict_start, 4)
    row["total_seconds"] = round(end - start, 4)
    if len(pred) != len(task.y_test):
        raise ValueError(f"{len(pred)} predictions for {len(task.y_test)} test rows")
    if correct:
        pred = prior_correction(pred, row["pool_prevalence"], row["train_prevalence"])
    _save_predictions(row, task, pred)  # first: what was paid for is never lost
    if pending is not None:
        pending.drop()
    _evaluate(row, spec, task, pred, exp, ctx)


def _evaluate(
    row: dict[str, Any],
    spec: RunSpec,
    task: _TaskData,
    pred: np.ndarray,
    exp: dict[str, Any],
    ctx: _Context,
) -> None:
    """Metrics with the test weights and the bootstrap CI of the main metric, into the row."""
    metrics = compute_metrics(spec.task_type, task.y_test, pred, sample_weight=task.weight)
    main = MAIN_METRIC[spec.task_type]
    boot = exp["bootstrap"]
    low, high, samples = bootstrap_interval(
        spec.task_type,
        main,
        task.y_test,
        pred,
        sample_weight=task.weight,
        groups=task.test_clusters,
        n_boot=boot["n_boot"],
        alpha=boot["alpha"],
        seed=0,
    )
    _save_replicates(spec.run_id, samples)
    row.update({name: metrics[name] for name in _METRICS[spec.task_type]})
    row.update(metric_main=metrics[main], metric_main_ci_low=low, metric_main_ci_high=high)
    row["eval_hash"] = ctx.eval_hash


def _from_predictions(
    source: dict[str, Any],
    spec: RunSpec,
    task: _TaskData,
    exp: dict[str, Any],
    ctx: _Context,
    test_sha: str,
) -> dict[str, Any]:
    """An attempt evaluated from the predictions it saved, without calling any model.

    For "recover" (an attempt that ended before its outcome was recorded) and "rescore" (a
    finished run scored with new bootstrap settings). The row keeps the attempt's fields
    (timestamp_utc included, so that advent.budget counts the attempt's tokens once), fills
    the measured fields a "started" row lacks from the predictions' stamp, and replaces the
    outcome.
    """
    row = {column: source.get(column) for column in RUN_COLUMNS}
    stamp = _stamp_of(spec.run_id) or {}
    for name in MEASURED:
        if row.get(name) is None and stamp.get(name) is not None:
            row[name] = stamp[name]
    row.update(error=None, test_sha256=test_sha)
    try:
        frame = pd.read_parquet(_prediction_path(spec.run_id), columns=[ROW_ID, "y_pred"])
        if not np.array_equal(frame[ROW_ID].to_numpy(), task.row_id):
            raise ValueError("the saved predictions are not for the current test rows")
        _evaluate(row, spec, task, frame["y_pred"].to_numpy(dtype=np.float64), exp, ctx)
        row["status"] = "ok"
    except Exception as err:
        row.update(status="error", error=_clip(f"{type(err).__name__}: {err}"))
    return row


def _resume_row(item: _Planned, test_sha: str) -> dict[str, Any]:
    """The row of a resumed attempt: its own fields (timestamp_utc included, so its tokens
    count once), the measured fields its pending file kept, and no outcome yet."""
    row = {column: item.source.get(column) for column in RUN_COLUMNS}
    for name, value in (item.pending.get("row") or {}).items():
        if name in row and row.get(name) is None:
            row[name] = value
    row.update(error=None, test_sha256=test_sha)
    return row


def _resume(
    row: dict[str, Any],
    item: _Planned,
    model: Any,
    task: _TaskData,
    exp: dict[str, Any],
    ctx: _Context,
) -> None:
    """Complete an unfinished API attempt with the prediction the server accepted for it.

    No new predict request: the client fetches the result by its id (free while the server
    keeps it). The pending file goes once the predictions are saved, or once the server has
    reported the prediction failed or gone (models_tabpfn.server_ended) and the client no
    longer holds it. Any other failure keeps it, so that the next call fetches it again: no key,
    the network, a wait that broke off, or a local error after the fetch (disk full, ...).
    An interrupt is recorded in the row as "interrupted", then raised.

    Its wall-clock predict time is unknown (the wait it was sent with broke off), so
    predict_seconds and total_seconds stay empty unless the attempt measured them before it
    ended; model_info says when the request went out and when the result was fetched, and the
    model's own info keeps the server's timings.
    """
    spec, pending_file = item.spec, PENDING_DIR / f"{item.spec.run_id}.json"
    row["backend"] = model.backend
    interrupt: BaseException | None = None
    fetched: str | None = None
    try:
        pred = np.asarray(model.resume(item.pending["model_record"]), dtype=np.float64)
        fetched = _now()
        if len(pred) != len(task.y_test):
            raise ValueError(f"{len(pred)} predictions for {len(task.y_test)} test rows")
        if spec.task_type == "classification" and spec.strategy in PRIOR_CORRECTED:
            pred = prior_correction(pred, row["pool_prevalence"], row["train_prevalence"])
        _save_predictions(row, task, pred)
        pending_file.unlink(missing_ok=True)
        _evaluate(row, spec, task, pred, exp, ctx)
        row["status"] = "ok"
    except Exception as err:
        ended = server_ended(err) and not model.still_pending()  # only the server's word counts
        if ended:
            pending_file.unlink(missing_ok=True)
            kept = "the server has no result left to fetch"
        else:
            kept = "its record stays in results/pending/, and the next call fetches it again, free"
        message = f"fetching its prediction failed ({kept}): {type(err).__name__}: {err}"
        row.update(status="error", error=_clip(message))
    except BaseException as err:  # KeyboardInterrupt: the pending file stays for the next call
        row.update(status="error", error="interrupted")
        interrupt = err
    with contextlib.suppress(Exception):
        row["model_version"] = model.version()
    row["model_info"] = _json(_resumed_info(row, item, model, fetched))
    if interrupt is not None:
        raise interrupt


def _resumed_info(
    row: dict[str, Any], item: _Planned, model: Any, fetched: str | None
) -> dict[str, Any]:
    """model_info of a resumed attempt: the attempt's own, then the model's, and what names the
    prediction and its timing even when the fetch failed before the model knew them."""
    info: dict[str, Any] = {}
    with contextlib.suppress(TypeError, ValueError):
        info = dict(json.loads(row.get("model_info") or "{}"))  # an "error" attempt has one
    with contextlib.suppress(Exception):
        info |= model.info()
    pending = item.pending or {}
    identity = pending.get("prediction_id") or pending_id(pending.get("model_record"))
    return info | {
        "prediction_id": info.get("prediction_id") or identity,
        "resumed": True,
        "predict_started_utc": pending.get("predict_started_utc"),
        "fetched_utc": fetched,
    }


def _prediction_path(run_id: str) -> Path:
    return PREDICTIONS_DIR / f"{run_id}.parquet"


def _save_predictions(row: dict[str, Any], task: _TaskData, pred: np.ndarray) -> None:
    """results/predictions/<run_id>.parquet, stamped with the attempt, replaced atomically."""
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    values = (task.row_id, task.y_test, pred, task.weight)
    frame = pd.DataFrame(dict(zip(PRED_COLUMNS, values, strict=True)))
    stamp = {name: row.get(name) for name in ("run_id", "timestamp_utc", "run_hash", *MEASURED)}
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), PRED_STAMP: json.dumps(stamp, default=_number)}
    )
    path = _prediction_path(row["run_id"])
    partial = path.with_name(path.name + ".part")
    pq.write_table(table, partial)
    partial.replace(path)


def _stamp_of(run_id: str) -> dict[str, Any] | None:
    """The attempt stamp of a run's predictions file, or None (no file, or written without)."""
    try:
        metadata = pq.read_schema(_prediction_path(run_id)).metadata or {}
        return json.loads(metadata[PRED_STAMP])
    except (OSError, KeyError, ValueError):
        return None


def _stamped(row: dict[str, Any]) -> bool:
    """Whether the run's predictions file was written by exactly this row's attempt."""
    stamp = _stamp_of(row["run_id"])
    return stamp is not None and _same_attempt(stamp, row)


def _predictions_of(attempt: dict[str, Any]) -> bool:
    """Whether an unfinished attempt saved its predictions (files written before stamps:
    a failed attempt that has predict_seconds)."""
    if _stamped(attempt):
        return True
    legacy = _prediction_path(attempt["run_id"]).exists() and _stamp_of(attempt["run_id"]) is None
    return legacy and attempt["status"] == "error" and attempt.get("predict_seconds") is not None


def _save_replicates(run_id: str, samples: np.ndarray) -> None:
    """results/bootstrap/<run_id>.npy (float32), replaced atomically."""
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)
    path = BOOTSTRAP_DIR / f"{run_id}.npy"
    partial = path.with_name(path.name + ".part.npy")
    np.save(partial, np.asarray(samples, dtype=np.float32))
    partial.replace(path)


def _write_json(path: Path, content: dict[str, Any]) -> None:
    """A JSON file, written to its side and renamed over the old one, flushed to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with partial.open("w") as handle:
        handle.write(json.dumps(content, indent=1, default=_number) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    partial.replace(path)


def _records_skip(state: dict[str, Any] | None, row: dict[str, Any]) -> bool:
    """Whether a skipped row changes what advent.ledger.latest reports for its run."""
    if state is None or state["run_hash"] != row["run_hash"]:
        return True
    return state["status"] == "skipped" and state["error"] != row["error"]


def _dry_run(
    cfg: dict[str, Any],
    planned: list[_Planned],
    info: dict[str, _TaskInfo],
    n_features: int,
    runs: pd.DataFrame,
    max_tokens: int | None,
) -> pd.DataFrame:
    """Print and return the plan with token estimates and budget decisions; runs nothing."""
    planned_tokens = 0  # tokens of the runs that would start
    quotes: dict[tuple[str, str, int, int], int | None] = {}  # one quote per shape and model
    rows = []
    unquoted = 0  # API runs without a quote: their cost is unknown
    for item in planned:
        spec, action, reason = item.spec, item.action, item.reason
        est = 0 if action in ("recover", "resume", "rescore", "restore") else None
        if action == "run":
            params = cfg["experiment"]["models"][spec.model]["params"]
            test_rows = info[spec.task].test_rows
            shape = (spec.model, spec.task_type, spec.n_train, test_rows)
            if shape not in quotes:
                quotes[shape] = estimate_tokens(*shape, n_features, params)
            est = quotes[shape]
            unquoted += est is None
            spent = _with_planned(runs, planned_tokens) if est else None
            allowed, reason = check_budget(est, spent, cfg["budget"], max_tokens, model=spec.model)
            action = "run" if allowed else "skip"
            planned_tokens += est if allowed and est else 0
        identity = (spec.run_id, spec.task, spec.model, spec.strategy, spec.n_train, spec.seed)
        rows.append((*identity, est, planned_tokens, action, reason))
    plan = pd.DataFrame(rows, columns=PLAN_COLUMNS).astype({"est_tokens": "Int64"})
    _print_plan(cfg, plan, runs, max_tokens, unquoted)
    return plan


def _with_planned(runs: pd.DataFrame, tokens: int) -> pd.DataFrame:
    """The ledger plus one row for the tokens a dry run has planned so far."""
    if not tokens:
        return runs
    planned = pd.DataFrame({"status": ["ok"], "est_tokens": [tokens]})
    return pd.concat([runs, planned], ignore_index=True)


def _print_plan(
    cfg: dict[str, Any],
    plan: pd.DataFrame,
    runs: pd.DataFrame,
    max_tokens: int | None,
    unquoted: int,
) -> None:
    print(f"[dry-run] {cfg['config_name']}: {len(plan)} runs planned on dataset {cfg['name']!r}")
    if not plan.empty:
        table = pd.DataFrame(
            {
                "run_id": plan["run_id"],
                "n_train": plan["n_train"].map("{:,}".format),
                "est_tokens": [
                    "-" if action == "done" else "?" if pd.isna(est) else f"{est:,}"
                    for action, est in zip(plan["action"], plan["est_tokens"], strict=True)
                ],
                "cum_tokens": plan["cum_tokens"].map("{:,}".format),
                "action": [
                    f"skip: {reason}" if action == "skip" else action
                    for action, reason in zip(plan["action"], plan["reason"], strict=True)
                ],
            }
        )
        print(table.to_string(index=False))
    actions = plan["action"].value_counts()
    spent = spent_tokens(runs)
    planned = int(plan["cum_tokens"].iloc[-1]) if len(plan) else 0
    limit = max_tokens if max_tokens is not None else cfg["budget"].get("max_tokens_total")
    budget = f"of a {limit:,} budget" if limit is not None else "(no total budget set)"
    free = {
        "recover": "evaluated from saved predictions",
        "resume": "fetched from the server (paid before)",
        "rescore": "scored again from saved predictions",
        "restore": "shown again (finished earlier)",
    }
    extra = "".join(f", {actions[a]} {text}" for a, text in free.items() if actions.get(a, 0))
    print(
        f"[dry-run] {actions.get('run', 0)} would run{extra}, {actions.get('skip', 0)} would "
        f"be skipped, {actions.get('done', 0)} already done; tokens: {planned:,} planned + "
        f"{spent:,} spent = {planned + spent:,} {budget}"
    )
    if unquoted:
        print(
            f"[dry-run] {unquoted} API runs have no quote (no API key, or the quote failed): "
            "their cost is unknown and not in the planned tokens"
        )
    open_attempts = unmeasured_attempts(runs)
    if len(open_attempts):
        total = int(pd.to_numeric(open_attempts["est_tokens"]).sum())
        print(
            f"[dry-run] {len(open_attempts)} unfinished or unmeasured API attempts count "
            f"{total:,} tokens at their estimate (advent budget lists them)"
        )


def _progress(i: int, total: int, row: dict[str, Any], note: str = "") -> str:
    """One console line per run: id, main metric, seconds and tokens (or why it did not run).

    With a note (a row evaluated from what an earlier attempt left), the line says that no
    tokens were spent now, instead of the attempt's tokens. For a skipped run the note is the
    whole reason, which runs.csv keeps only up to MAX_MESSAGE characters.
    """
    head = f"[{i:>{len(str(total))}}/{total}] {row['run_id']}"
    if row["status"] == "skipped" and note:
        return f"{head}  skipped: {note}"
    if row["status"] != "ok":
        return f"{head}  {row['status']}: {row['error']}"
    tokens = row["actual_tokens"] if row["actual_tokens"] is not None else row["est_tokens"]
    seconds = row["total_seconds"]
    timing = f"{seconds:.1f} s" if seconds is not None else "- s"
    metric = f"{row['metric_main_name']}={row['metric_main']:.4f}"
    if note:
        return f"{head}  {metric}  no new tokens{note}"
    return f"{head}  {metric}  {timing}  {tokens or 0:,} tokens"


def _now() -> str:
    """The wall-clock time in UTC, ISO 8601 with milliseconds (runs.csv timestamp_utc)."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _plain(value: Any) -> Any:
    """None for a missing value (NaN, pd.NA), else the value itself."""
    return None if pd.isna(value) else value


def _clip(text: str) -> str:
    """One line of at most MAX_MESSAGE characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_MESSAGE else text[: MAX_MESSAGE - 3] + "..."


def _number(value: Any) -> Any:
    """JSON fallback: numpy scalars as Python numbers, anything else as text."""
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _json(obj: Any) -> str:
    """Compact, key-sorted JSON for one runs.csv cell."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
