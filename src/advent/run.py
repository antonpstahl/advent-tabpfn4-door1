"""Experiment runner.

run_experiment(config_path, *, tasks=None, models=None, sizes=None, strategies=None,
               dry_run=False, force=False, max_tokens=None) -> pd.DataFrame
    1. Load the config (advent.config.load_config) and the prepared dataset
       (advent.data.load_dataset); fail with a helpful message if it is not prepared, or was
       prepared with other parameters or by another PREP_VERSION.
    2. Plan runs (plan_runs) for every task x strategy x model x size x seed:
       - the task pool is the train_pool rows with a non-null target; the test set is
         filtered the same way;
       - size "full" means the whole task pool; sizes above the pool size or a model's
         `max_n` are dropped (and logged); seeds come from experiment.sizes or from the
         model's own `sizes` mapping, capped by its `max_seeds`; a model's `sizes`,
         `strategies` and `strategy_sizes` and experiment.strategy_sizes restrict further.
    3. Decide each run from runs.csv (advent.ledger.latest) and its run_hash:
       - done: the run's row is ok and has the current run_hash;
       - stale API run: it finished earlier with another run_hash (the dataset or the model's
         parameters changed). It is recorded as skipped, never re-billed silently;
       - recover: an API run whose last attempt (current run_hash) failed after saving its
         predictions is evaluated from them, without calling the API again;
       - everything else runs.
       force=True runs again what is done or stale, API (metered) models only when `models`
       names them, so refreshing the baselines never re-bills TabPFN.
    4. Token budget: est = advent.budget.estimate_tokens(...) (a fresh server quote per run);
       advent.budget.check_budget decides. Refused runs are recorded with status "skipped" and
       the reason in `error`, without calling the model. Models that cannot be built (e.g.
       NotImplementedError from advent.models_tabpfn) are skipped the same way.
    5. dry_run: print the plan as a table (run_id, n_train, est_tokens, cumulative tokens,
       action) and return it without fitting anything or writing runs.csv.
    6. Otherwise, per run: an API run first appends a "started" row, so that even a killed
       process leaves the attempt in the token ledger. Then sample (advent.sampling), build
       X/y (DatasetMeta.features in order, stored dtypes) and the sample's cluster ids
       (DatasetMeta.cluster_col: validation splits hold out whole clusters), fit and predict
       inside advent.hardware.PeakMemory with separate time.perf_counter() timings, apply
       advent.metrics.prior_correction for the strategies in PRIOR_CORRECTED, save the
       predictions to results/predictions/<run_id>.parquet (schema.PRED_COLUMNS) before
       evaluating them, compute metrics with TEST_WEIGHT as sample_weight and the bootstrap CI
       of the main metric (cluster bootstrap over DatasetMeta.cluster_col if set), and append
       one row (schema.RUN_COLUMNS) to runs.csv right away (advent.ledger.append_run).
       A failure becomes status "error" and the experiment goes on, but after a failed API run
       the remaining API runs of this call are skipped: one systematic failure must not bill
       them all. An interrupt (Ctrl-C) is recorded as an error "interrupted", then re-raised.
    Returns the rows recorded by this call ("started" rows excluded), or the plan for dry_run.

plan_runs(cfg, meta, pool_sizes) -> list[RunSpec]
run_hash(spec, cfg, data_version) -> str

Conventions
- runs.csv is an append-only ledger with one row per attempt (advent.ledger). It is also the
  token ledger (advent.budget.spent_tokens over the whole file, because all configs share the
  account's tokens), so rows are never rewritten.
- A skipped run is recorded only when that changes what advent.ledger.latest reports for it:
  never over an attempt with the same run_hash, and not again for the same reason.
- total_seconds = sampling + building the training matrix + fit + predict; evaluation (metrics,
  bootstrap, writing predictions) is excluded. peak_rss_gb covers the whole process during fit
  and predict, including the loaded pool.
- Probabilities are prior-corrected for case_control and spread (PRIOR_CORRECTED), whose samples
  shift the class balance by design: the correction restores the pool's positive rate (for
  spread only that rate; the mix of groups still differs). recent is not corrected: its rate
  can be a real change over time.
- Bootstrap CIs use seed 0 for every run, so all runs of a task share the same resamples.
- cost_eur stays empty: the API bills tokens, which est_tokens and actual_tokens record.
"""

from __future__ import annotations

import functools
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import ledger
from .budget import check_budget, estimate_tokens, is_metered, spent_tokens
from .config import FULL, ConfigError, load_config, size_key
from .data import get_source, load_dataset, load_meta, same_params
from .hardware import PeakMemory, git_commit, hardware_info, package_versions
from .metrics import bootstrap_ci, compute_metrics, prior_correction
from .models import get_model
from .sampling import sample_indices
from .schema import (
    ATTEMPT_STATUS,
    CLASSIFICATION_METRICS,
    MAIN_METRIC,
    PRED_COLUMNS,
    PREDICTIONS_DIR,
    REGRESSION_METRICS,
    ROW_ID,
    RUN_COLUMNS,
    TEST_WEIGHT,
    DatasetMeta,
    RunSpec,
    fingerprint,
)

MAX_MESSAGE = 500  # characters of an error message or skip reason kept in runs.csv
PLAN_COLUMNS = [
    "run_id",
    "task",
    "model",
    "strategy",
    "n_train",
    "seed",
    "est_tokens",
    "cum_tokens",
    "action",  # run | recover (evaluate saved predictions, no tokens) | skip | done
    "reason",
]
PRIOR_CORRECTED = ("case_control", "spread")
STALE = (
    "finished earlier with other settings (the dataset or the model's parameters changed); "
    "to spend tokens on it again: advent run --force --models <model>"
)
UNFINISHED = "no outcome recorded: the run is still going, or the process ended during it"
_METRICS = {"classification": CLASSIFICATION_METRICS, "regression": REGRESSION_METRICS}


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
                for n_train, n_seeds in _model_sizes(sizes, keys, opts, f"{name}/{model}", notes):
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
                        )
                        for seed in range(n_seeds)
                    ]
    for note in dict.fromkeys(notes):
        print(f"[plan] {note}")
    return specs


def run_hash(spec: RunSpec, cfg: dict[str, Any], data_version: str) -> str:
    """Fingerprint of what decides a run's outcome besides its run_id.

    The prepared data (DatasetMeta.version), the model's params, the bootstrap settings and,
    for case_control samples, max_pos_frac.
    """
    exp = cfg["experiment"]
    return fingerprint(
        {
            "data_version": data_version,
            "params": exp["models"][spec.model]["params"],
            "bootstrap": exp["bootstrap"],
            "max_pos_frac": exp["max_pos_frac"] if spec.strategy == "case_control" else None,
        }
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
) -> list[tuple[int, int]]:
    """Ascending (n_train, seeds) of the chosen size keys: the model's own seeds if it lists
    them, under its max_n and max_seeds."""
    max_n, max_seeds, own = opts.get("max_n"), opts.get("max_seeds"), opts.get("sizes")
    chosen: dict[int, int] = {}
    for key in keys:
        n_train, n_seeds = sizes[key]
        if own is not None:
            n_seeds = own[key]
        if max_n is not None and n_train > max_n:
            notes.append(f"{label}: size {n_train:,} dropped (above max_n {max_n:,})")
            continue
        if max_seeds is not None:
            n_seeds = min(n_seeds, max_seeds)
        chosen[n_train] = max(n_seeds, chosen.get(n_train, 0))  # "full" may equal a listed size
    return sorted(chosen.items())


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
    attempted: set[tuple[str, str]]  # (run_id, run_hash) of every attempt
    finished: set[str]  # run_ids with an ok row, whatever its run_hash

    @classmethod
    def read(cls, runs: pd.DataFrame) -> _History:
        rows = ledger.latest(runs).to_dict("records")
        attempts = runs[runs["status"].isin(ATTEMPT_STATUS)]
        return cls(
            state={row["run_id"]: {k: _plain(v) for k, v in row.items()} for row in rows},
            attempted=set(zip(attempts["run_id"], attempts["run_hash"], strict=True)),
            finished=set(runs.loc[runs["status"] == "ok", "run_id"]),
        )


@dataclass(frozen=True)
class _Planned:
    """A planned run with its run_hash and what to do about it."""

    spec: RunSpec
    run_hash: str
    metered: bool
    action: str  # done | skip | recover | run
    reason: str


def _decide(
    spec: RunSpec, key: str, metered: bool, rerun: bool, history: _History
) -> tuple[str, str]:
    """(action, reason) of one run; see step 3 of the module docstring."""
    state = history.state.get(spec.run_id)
    same = state is not None and state["run_hash"] == key
    if same and state["status"] == "ok" and not rerun:
        return "done", "status ok in runs.csv"
    if metered and not rerun:
        if spec.run_id in history.finished and (spec.run_id, key) not in history.attempted:
            return "skip", STALE
        if (
            same
            and state["status"] == "error"
            and state["predict_seconds"] is not None
            and _prediction_path(spec.run_id).exists()
        ):
            return "recover", "evaluate the predictions its failed attempt saved"
    return "run", ""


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
    targets = [task["target"] for task in cfg["tasks"]]
    columns = targets if dry_run else [*meta.features, *targets]
    train, test, meta = load_dataset(cfg["name"], columns=list(dict.fromkeys(columns)))
    info = {task["name"]: _task_info(task, train, test) for task in cfg["tasks"]}
    specs = plan_runs(cfg, meta, {name: task.pool_rows for name, task in info.items()})

    exp, n_features, data_version = cfg["experiment"], len(meta.features), meta.version()
    runs = ledger.load_runs()
    history = _History.read(runs)
    planned = []
    for spec in specs:
        metered = is_metered(spec.model, exp["models"][spec.model]["params"])
        key = run_hash(spec, cfg, data_version)
        rerun = force and (not metered or models is not None)
        planned.append(_Planned(spec, key, metered, *_decide(spec, key, metered, rerun, history)))
    if dry_run:
        return _dry_run(cfg, planned, info, n_features, runs, max_tokens)

    todo = [item for item in planned if item.action != "done"]
    print(
        f"[run] {cfg['config_name']}: {len(planned)} runs planned, {len(planned) - len(todo)} "
        f"already done, {len(todo)} to go",
        flush=True,
    )
    written: list[dict[str, Any]] = []
    counts = {"ok": 0, "skipped": 0, "error": 0}
    tokens = 0
    arrays = _TaskArrays(cfg, train, test, meta)
    failed_api_run: str | None = None  # after it, no more API runs in this call
    started = time.perf_counter()
    for i, item in enumerate(todo, 1):
        spec = item.spec
        if item.action == "recover":
            row = _recover(history.state[spec.run_id], spec, arrays.get(spec.task), exp)
        else:
            params = exp["models"][spec.model]["params"]
            task = info[spec.task]
            row = _base_row(spec, task, n_features, params, data_version, item.run_hash)
            allowed, reason = item.action == "run", item.reason
            if allowed and item.metered and failed_api_run is not None:
                allowed = False
                reason = f"stopped after {failed_api_run} failed: fix the cause, then run again"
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
                if item.metered:  # write-ahead: the attempt is in the ledger before any request
                    ledger.append_run({**row, "status": "started", "error": UNFINISHED})
                try:
                    _run_one(row, spec, model, data, train, meta, exp)
                except BaseException:  # _run_one recorded the interrupt in the row
                    ledger.append_run(row)
                    raise
                measured = row["actual_tokens"]
                tokens += measured if measured is not None else row["est_tokens"] or 0
                if item.metered and row["status"] == "error":
                    failed_api_run = spec.run_id
            else:
                row.update(status="skipped", error=_clip(reason))
        if row["status"] != "skipped" or _records_skip(history.state.get(spec.run_id), row):
            ledger.append_run(row)
            written.append(row)
        counts[row["status"]] += 1
        note = " (evaluated from saved predictions)" if item.action == "recover" else ""
        print(_progress(i, len(todo), row) + note, flush=True)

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
    hint = f"Run: advent data --config {config_path}"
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
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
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


def _run_one(
    row: dict[str, Any],
    spec: RunSpec,
    model: Any,
    task: _TaskData,
    train: pd.DataFrame,
    meta: DatasetMeta,
    exp: dict[str, Any],
) -> None:
    """Run one experiment and fill its row.

    A failure becomes status "error"; an interrupt (Ctrl-C) is recorded the same way, as
    "interrupted", and then raised again.
    """
    row["backend"] = model.backend
    interrupt: BaseException | None = None
    try:
        _fit_and_evaluate(row, spec, model, task, train, meta, exp)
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
) -> None:
    _prediction_path(spec.run_id).unlink(missing_ok=True)  # never mistake it for this attempt's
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
    X = train.take(rows)[meta.features]  # copies the sample only, never the whole pool
    y = task.y[sample]
    groups = None if task.clusters is None else task.clusters[sample]
    correct = spec.task_type == "classification" and spec.strategy in PRIOR_CORRECTED
    if spec.task_type == "classification":
        row["n_pos_train"] = int(y.sum())
        row["train_prevalence"] = row["n_pos_train"] / len(y)
        if correct and not 0 < row["train_prevalence"] < 1:  # checked before anything is billed
            raise ValueError(f"the {spec.strategy} sample has one class only: nothing to correct")

    memory = PeakMemory()
    try:
        with memory:
            fit_start = time.perf_counter()
            model.fit(X, y, meta.categorical, groups=groups)
            predict_start = time.perf_counter()
            row["fit_seconds"] = round(predict_start - fit_start, 4)
            pred = np.asarray(model.predict(task.X_test), dtype=np.float64)
            end = time.perf_counter()
    finally:  # also after a failure: the peak memory of an OOM is worth reporting
        row["peak_rss_gb"] = getattr(memory, "peak_rss_gb", None)
        row["peak_vram_gb"] = getattr(memory, "peak_vram_gb", None)
    row["predict_seconds"] = round(end - predict_start, 4)
    row["total_seconds"] = round(end - start, 4)
    if len(pred) != len(task.y_test):
        raise ValueError(f"{len(pred)} predictions for {len(task.y_test)} test rows")
    if correct:
        pred = prior_correction(pred, row["pool_prevalence"], row["train_prevalence"])
    _save_predictions(spec.run_id, task, pred)  # first: what was paid for is never lost
    _evaluate(row, spec, task, pred, exp)


def _evaluate(
    row: dict[str, Any], spec: RunSpec, task: _TaskData, pred: np.ndarray, exp: dict[str, Any]
) -> None:
    """Metrics with the test weights and the bootstrap CI of the main metric, into the row."""
    metrics = compute_metrics(spec.task_type, task.y_test, pred, sample_weight=task.weight)
    main = MAIN_METRIC[spec.task_type]
    boot = exp["bootstrap"]
    low, high = bootstrap_ci(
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
    row.update({name: metrics[name] for name in _METRICS[spec.task_type]})
    row.update(metric_main=metrics[main], metric_main_ci_low=low, metric_main_ci_high=high)


def _recover(
    state: dict[str, Any], spec: RunSpec, task: _TaskData, exp: dict[str, Any]
) -> dict[str, Any]:
    """A failed API attempt evaluated from the predictions it saved, without calling the API.

    The row keeps the attempt's fields (timestamp_utc included, so that advent.budget counts
    the attempt's tokens once) and replaces its outcome.
    """
    row = {column: state.get(column) for column in RUN_COLUMNS}
    row["error"] = None
    try:
        frame = pd.read_parquet(_prediction_path(spec.run_id), columns=[ROW_ID, "y_pred"])
        if not np.array_equal(frame[ROW_ID].to_numpy(), task.row_id):
            raise ValueError("the saved predictions are not for the current test rows")
        _evaluate(row, spec, task, frame["y_pred"].to_numpy(dtype=np.float64), exp)
        row["status"] = "ok"
    except Exception as err:
        row.update(status="error", error=_clip(f"{type(err).__name__}: {err}"))
    return row


def _prediction_path(run_id: str) -> Path:
    return PREDICTIONS_DIR / f"{run_id}.parquet"


def _save_predictions(run_id: str, task: _TaskData, pred: np.ndarray) -> None:
    """results/predictions/<run_id>.parquet, replaced atomically."""
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    values = (task.row_id, task.y_test, pred, task.weight)
    frame = pd.DataFrame(dict(zip(PRED_COLUMNS, values, strict=True)))
    path = _prediction_path(run_id)
    partial = path.with_name(path.name + ".part")
    frame.to_parquet(partial, index=False)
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
    for item in planned:
        spec, action, reason = item.spec, item.action, item.reason
        est = 0 if action == "recover" else None
        if action == "run":
            params = cfg["experiment"]["models"][spec.model]["params"]
            test_rows = info[spec.task].test_rows
            shape = (spec.model, spec.task_type, spec.n_train, test_rows)
            if shape not in quotes:
                quotes[shape] = estimate_tokens(*shape, n_features, params)
            est = quotes[shape]
            spent = _with_planned(runs, planned_tokens) if est else None
            allowed, reason = check_budget(est, spent, cfg["budget"], max_tokens, model=spec.model)
            action = "run" if allowed else "skip"
            planned_tokens += est if allowed and est else 0
        identity = (spec.run_id, spec.task, spec.model, spec.strategy, spec.n_train, spec.seed)
        rows.append((*identity, est, planned_tokens, action, reason))
    plan = pd.DataFrame(rows, columns=PLAN_COLUMNS).astype({"est_tokens": "Int64"})
    _print_plan(cfg, plan, spent_tokens(runs), max_tokens)
    return plan


def _with_planned(runs: pd.DataFrame, tokens: int) -> pd.DataFrame:
    """The ledger plus one row for the tokens a dry run has planned so far."""
    if not tokens:
        return runs
    planned = pd.DataFrame({"status": ["ok"], "est_tokens": [tokens]})
    return pd.concat([runs, planned], ignore_index=True)


def _print_plan(
    cfg: dict[str, Any], plan: pd.DataFrame, spent: int, max_tokens: int | None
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
    planned = int(plan["cum_tokens"].iloc[-1]) if len(plan) else 0
    limit = max_tokens if max_tokens is not None else cfg["budget"].get("max_tokens_total")
    budget = f"of a {limit:,} budget" if limit is not None else "(no total budget set)"
    recover = actions.get("recover", 0)
    recovered = f", {recover} evaluated from saved predictions" if recover else ""
    print(
        f"[dry-run] {actions.get('run', 0)} would run{recovered}, {actions.get('skip', 0)} would "
        f"be skipped, {actions.get('done', 0)} already done; tokens: {planned:,} planned + "
        f"{spent:,} spent = {planned + spent:,} {budget}"
    )


def _progress(i: int, total: int, row: dict[str, Any]) -> str:
    """One console line per run: id, main metric, seconds and tokens (or why it did not run)."""
    head = f"[{i:>{len(str(total))}}/{total}] {row['run_id']}"
    if row["status"] != "ok":
        return f"{head}  {row['status']}: {row['error']}"
    tokens = row["actual_tokens"] if row["actual_tokens"] is not None else row["est_tokens"]
    return (
        f"{head}  {row['metric_main_name']}={row['metric_main']:.4f}  "
        f"{row['total_seconds']:.1f} s  {tokens or 0:,} tokens"
    )


def _plain(value: Any) -> Any:
    """None for a missing value (NaN, pd.NA), else the value itself."""
    return None if pd.isna(value) else value


def _clip(text: str) -> str:
    """One line of at most MAX_MESSAGE characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_MESSAGE else text[: MAX_MESSAGE - 3] + "..."


def _json(obj: Any) -> str:
    """Compact, key-sorted JSON for one runs.csv cell."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
