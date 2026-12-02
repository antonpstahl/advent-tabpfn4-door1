"""advent.run: planning, fingerprints, resume/force, budget, recovery, dry runs, end to end."""

import dataclasses
import json
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from advent import ledger, models_tabpfn, plots, run
from advent.budget import spent_tokens
from advent.config import ConfigError, load_config, validate_config
from advent.data import load_dataset, load_meta, synthetic
from advent.schema import (
    CLASSIFICATION_METRICS,
    PRED_COLUMNS,
    REGRESSION_METRICS,
    RUN_COLUMNS,
    DatasetMeta,
    RunSpec,
)

# ---------------------------------------------------------------------------------------------
# plan_runs
# ---------------------------------------------------------------------------------------------
META = DatasetMeta(
    name="toy",
    source="synthetic",
    features=["x0"],
    categorical=[],
    targets={"y_cls": "classification", "y_reg": "regression"},
    time_col="t",
    group_col="g",
    cluster_col="g",
    train_pool_rows=5000,
    test_rows=100,
    train_period=["2025-01-01", "2025-06-29"],
    test_period=["2025-06-30", "2025-07-29"],
)


def config(**experiment: Any) -> dict[str, Any]:
    """A validated config with the tasks cls (classification) and reg (regression)."""
    return validate_config(
        {
            "name": "toy",
            "config_name": "toy_config",
            "dataset": {"source": "synthetic"},
            "tasks": [
                {"name": "cls", "type": "classification", "target": "y_cls"},
                {"name": "reg", "type": "regression", "target": "y_reg"},
            ],
            "experiment": {"sizes": {100: 2, 1000: 1}, "models": {"m": {}}, **experiment},
        }
    )


def keys(specs: list[RunSpec], task: str | None = None) -> list[tuple[Any, ...]]:
    return [
        (s.task, s.strategy, s.model, s.n_train, s.seed)
        for s in specs
        if task is None or s.task == task
    ]


def test_plan_order_and_full_size() -> None:
    cfg = config(
        sizes={"full": 1, 1000: 1, 100: 2},
        strategies=["uniform", "recent"],
        models={"a": {}, "b": {}},
    )
    specs = run.plan_runs(cfg, META, {"cls": 5000, "reg": 4000})
    expected = [
        (task, strategy, model, n_train, seed)
        for task, pool in (("cls", 5000), ("reg", 4000))
        for strategy in ("uniform", "recent")
        for model in ("a", "b")
        for n_train, seed in ((100, 0), (100, 1), (1000, 0), (pool, 0))
    ]
    assert keys(specs) == expected
    first = specs[0]
    assert (first.config, first.dataset, first.task_type, first.target) == (
        "toy_config",
        "toy",
        "classification",
        "y_cls",
    )
    assert first.run_id == "toy__cls__a__uniform__n100__s0"


def test_sizes_above_the_pool_are_dropped(capsys: pytest.CaptureFixture[str]) -> None:
    specs = run.plan_runs(config(sizes={100: 1, 1000: 1, "full": 1}), META, {"cls": 500, "reg": 50})
    assert [s.n_train for s in specs if s.task == "cls"] == [100, 500]
    assert [s.n_train for s in specs if s.task == "reg"] == [50]
    out = capsys.readouterr().out
    assert "[plan] cls: size 1000 dropped (the task pool has 500 rows)" in out
    assert "[plan] reg: size 100 dropped (the task pool has 50 rows)" in out


def test_model_options_restrict_sizes_seeds_and_strategies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = config(
        sizes={100: 3, 1000: 2, "full": 1},
        strategies=["uniform", "recent"],
        models={
            "big": {},
            "capped": {"max_n": 1000, "max_seeds": 1},
            "picky": {"sizes": [100, "full"], "strategies": ["recent"]},
        },
    )
    specs = run.plan_runs(cfg, META, {"cls": 5000, "reg": 5000})
    cls = keys(specs, "cls")
    assert [k for k in cls if k[2] == "capped"] == [
        ("cls", strategy, "capped", n_train, 0)
        for strategy in ("uniform", "recent")
        for n_train in (100, 1000)
    ]
    assert [k for k in cls if k[2] == "picky"] == [
        ("cls", "recent", "picky", n_train, seed)
        for n_train, seed in ((100, 0), (100, 1), (100, 2), (5000, 0))
    ]
    assert len([k for k in cls if k[2] == "big"]) == 2 * (3 + 2 + 1)
    assert "[plan] cls/capped: size 5,000 dropped (above max_n 1,000)" in capsys.readouterr().out


def test_strategy_sizes_and_strategies_a_task_cannot_use(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = config(
        strategies=["uniform", "case_control", "recent", "spread"],
        strategy_sizes={"case_control": [100], "spread": [1000]},
    )
    specs = run.plan_runs(cfg, META, {"cls": 5000, "reg": 5000})
    assert {(s.task, s.strategy, s.n_train) for s in specs if s.strategy != "uniform"} == {
        ("cls", "case_control", 100),
        ("cls", "recent", 100),
        ("cls", "recent", 1000),
        ("cls", "spread", 1000),
        ("reg", "recent", 100),
        ("reg", "recent", 1000),
        ("reg", "spread", 1000),
    }
    assert "reg: strategy case_control dropped (needs a binary target)" in capsys.readouterr().out

    no_time_or_groups = dataclasses.replace(META, time_col=None, group_col=None)
    specs = run.plan_runs(cfg, no_time_or_groups, {"cls": 5000, "reg": 5000})
    assert {s.strategy for s in specs} == {"uniform", "case_control"}
    out = capsys.readouterr().out
    assert "strategy recent dropped (the dataset has no time column)" in out
    assert "strategy spread dropped (the dataset has no group column)" in out


def test_full_equal_to_a_listed_size_is_planned_once() -> None:
    specs = run.plan_runs(config(sizes={1000: 1, "full": 3}), META, {"cls": 1000, "reg": 1000})
    assert [(s.n_train, s.seed) for s in specs if s.task == "cls"] == [
        (1000, 0),
        (1000, 1),
        (1000, 2),
    ]


def test_task_type_must_match_the_dataset() -> None:
    cfg = config()
    cfg["tasks"][1]["type"] = "classification"  # y_reg is a regression target
    with pytest.raises(ConfigError, match="'y_reg' is not a classification target"):
        run.plan_runs(cfg, META, {"cls": 5000, "reg": 5000})


def test_model_sizes_mapping_and_strategy_sizes_give_a_model_its_own_plan() -> None:
    cfg = config(
        sizes={100: 5, 1000: 2, "full": 1},
        strategies=["uniform", "case_control"],
        strategy_sizes={"case_control": [100, 1000]},
        models={
            "base": {},
            "api": {
                "sizes": {100: 3, 1000: 1},
                "strategy_sizes": {"case_control": [100]},
            },
        },
    )
    specs = run.plan_runs(cfg, META, {"cls": 5000, "reg": 5000})
    assert [k[2:] for k in keys(specs, "cls") if k[2] == "api"] == [
        ("api", 100, 0),
        ("api", 100, 1),
        ("api", 100, 2),
        ("api", 1000, 0),
        ("api", 100, 0),  # case_control: its own sizes, its own seeds
        ("api", 100, 1),
        ("api", 100, 2),
    ]
    base_case_control = [k[3:] for k in keys(specs, "cls") if k[1:3] == ("case_control", "base")]
    assert base_case_control == [(100, s) for s in range(5)] + [(1000, 0), (1000, 1)]


# ---------------------------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------------------------
def test_run_hash_follows_what_decides_the_outcome() -> None:
    cfg = config(strategies=["uniform", "case_control"], models={"m": {"params": {"a": 1}}})
    uniform = RunSpec("toy_config", "toy", "cls", "classification", "y_cls", "m", "uniform", 100, 0)
    case_control = dataclasses.replace(uniform, strategy="case_control")
    base = {spec: run.run_hash(spec, cfg, "v1") for spec in (uniform, case_control)}
    assert run.run_hash(uniform, cfg, "v1") == base[uniform]
    assert run.run_hash(uniform, cfg, "v2") != base[uniform]  # another prepared dataset

    cfg["experiment"]["max_pos_frac"] = 0.3
    assert run.run_hash(uniform, cfg, "v1") == base[uniform]  # uniform samples ignore it
    assert run.run_hash(case_control, cfg, "v1") != base[case_control]
    scoring = run.eval_hash(cfg)
    cfg["experiment"]["bootstrap"] = {"n_boot": 50, "alpha": 0.05}
    assert run.run_hash(uniform, cfg, "v1") == base[uniform]  # how it is scored: eval_hash
    assert run.eval_hash(cfg) != scoring
    cfg = config(strategies=["uniform", "case_control"], models={"m": {"params": {"a": 2}}})
    assert run.run_hash(uniform, cfg, "v1") != base[uniform]


def test_tabpfn_run_hash_follows_the_request_not_the_spelling() -> None:
    api = RunSpec("toy_config", "toy", "cls", "classification", "y_cls", "tabpfn4", "uniform", 9, 0)

    def key(params: dict[str, Any], model: str = "tabpfn4") -> str:
        cfg = config(models={model: {"params": params}})
        return run.run_hash(dataclasses.replace(api, model=model), cfg, "v1")

    assert key({}) == key({"n_estimators": 4}) == key({"model_version": "v4", "backend": "api"})
    assert key({"n_estimators": 1}) != key({})
    assert key({"n_estimators": 1}, "tabpfn4_1est") == key({"n_estimators": 1})  # a variant
    assert key({}, "tabpfn35") != key({})


def test_full_size_has_a_run_id_of_its_own() -> None:
    specs = run.plan_runs(config(sizes={100: 1, "full": 1}), META, {"cls": 5000, "reg": 4000})
    full = [s for s in specs if s.full]
    assert [(s.task, s.n_train) for s in full] == [("cls", 5000), ("reg", 4000)]
    # a re-prepared pool of another size is the same run, never a new one billed silently
    assert full[0].run_id == "toy__cls__m__uniform__nfull__s0"
    listed = run.plan_runs(config(sizes={1000: 1, "full": 3}), META, {"cls": 1000, "reg": 1000})
    assert not any(s.full for s in listed)  # "full" equal to a listed size is that size


def test_data_version_ignores_paths_and_notes_but_not_the_data() -> None:
    base = dataclasses.replace(
        META,
        params={"source": "synthetic", "seed": 0},
        source_files=[{"path": "/a/x.zip", "sha256": "abc"}],
        prep_version=1,
    )
    same = dataclasses.replace(
        base, source_files=[{"path": "/elsewhere/x.zip", "sha256": "abc"}], notes=["other"]
    )
    assert same.version() == base.version()
    for change in (
        {"params": {"source": "synthetic", "seed": 1}},
        {"source_files": [{"path": "/a/x.zip", "sha256": "def"}]},
        {"prep_version": 2},
        {"test_rows": 101},
        {"features": ["x0", "x1"]},
    ):
        assert dataclasses.replace(base, **change).version() != base.version(), change


# ---------------------------------------------------------------------------------------------
# run_experiment with fakes for sampling, models, metrics and hardware
# ---------------------------------------------------------------------------------------------
class FakeModel:
    """Predicts the training mean and keeps what it was trained on."""

    def __init__(
        self, name: str, task_type: str, params: dict | None, seed: int, calls: SimpleNamespace
    ) -> None:
        self.name, self.params, self.seed, self.calls = name, params or {}, seed, calls
        self.backend = "api" if name.startswith("tabpfn") else "local"
        self.on_pending = None  # set by the runner for API runs

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: list[str],
        groups: np.ndarray | None = None,
    ) -> "FakeModel":
        if "fail" in self.params:
            raise ValueError(self.params["fail"])
        if self.calls.fit_error is not None:
            raise self.calls.fit_error
        self.X, self.y, self.cat_cols, self.groups = X, y, cat_cols, groups
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.calls.pending_error is not None and self.backend == "api":
            self.on_pending(PENDING_RECORD)  # the server accepted the prediction, then the wait
            raise self.calls.pending_error  # broke off
        if self.calls.predict_error is not None:
            raise self.calls.predict_error
        return np.full(len(X), float(np.mean(self.y)))

    def resume(self, record: dict[str, Any]) -> np.ndarray:
        """Fetch an accepted prediction by its record: no new predict request."""
        self.calls.resumed.append(record)
        if self.calls.resume_error is not None:
            raise self.calls.resume_error
        return np.full(self.calls.test_rows, 0.25)

    def still_pending(self) -> bool:
        return self.calls.still_pending

    def version(self) -> str:
        return f"fake {self.name}"

    def last_usage_tokens(self) -> int | None:
        return self.calls.charge if self.backend == "api" else None

    def info(self) -> dict[str, Any]:
        return {"seed": self.seed, **self.params}


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, results_dir: Path) -> Iterator[SimpleNamespace]:
    """Fast stand-ins for sampling, models, metrics and hardware that record their calls."""
    calls = SimpleNamespace(
        samples=[],
        models=[],
        boots=[],
        corrections=[],
        unavailable=set(),
        fit_error=None,  # raised by every fake model's fit
        predict_error=None,  # raised by every fake model's predict
        pending_error=None,  # raised by an API model's predict after the server accepted it
        boot_error=None,  # raised by the bootstrap, i.e. after predict
        resumed=[],  # the records API models were asked to resume
        resume_error=None,
        still_pending=False,  # whether the client still holds the prediction after an error
        test_rows=0,  # rows a resumed prediction has
        charge=None,  # measured tokens of every API run
    )

    def sample_indices(pool_size, n, seed, strategy="uniform", **arrays):
        calls.samples.append(SimpleNamespace(pool_size=pool_size, n=n, strategy=strategy, **arrays))
        return np.sort(np.random.default_rng(seed).choice(pool_size, n, replace=False))

    def get_model(name, task_type, params=None, seed=0):
        if name in calls.unavailable:
            raise NotImplementedError(f"{name}: switched off")
        calls.models.append(FakeModel(name, task_type, params, seed, calls))
        return calls.models[-1]

    def compute_metrics(task_type, y_true, y_pred, sample_weight=None):
        names = CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS
        return dict.fromkeys(names, 0.5)

    def bootstrap_interval(task_type, metric, y_true, y_pred, **options):
        if calls.boot_error is not None:
            raise calls.boot_error
        calls.boots.append(SimpleNamespace(metric=metric, n_test=len(y_true), **options))
        return 0.4, 0.6, np.full(options["n_boot"], 0.5)

    def prior_correction(p, pool_prevalence, sample_prevalence):
        calls.corrections.append((pool_prevalence, sample_prevalence))
        return p

    class PeakMemory:
        def __enter__(self) -> "PeakMemory":
            return self

        def __exit__(self, *exc: object) -> None:
            self.peak_rss_gb, self.peak_vram_gb = 1.5, None

    hardware = {"cpu": "Test CPU", "gpu": "none", "ram_gb": 8.0, "os": "TestOS", "python": "3.12.0"}
    replacements: dict[str, Any] = {
        "sample_indices": sample_indices,
        "get_model": get_model,
        "compute_metrics": compute_metrics,
        "bootstrap_interval": bootstrap_interval,
        "prior_correction": prior_correction,
        "PeakMemory": PeakMemory,
        "hardware_info": lambda: hardware,
        "package_versions": lambda: {"numpy": "2.0"},
        "git_commit": lambda: "abc1234",
    }
    for name, replacement in replacements.items():
        monkeypatch.setattr(run, name, replacement)
    run._environment.cache_clear()
    yield calls
    run._environment.cache_clear()


@pytest.fixture
def metered(monkeypatch: pytest.MonkeyPatch) -> None:
    """tabpfn4 costs 100 tokens per training row; the account has no limit of its own."""
    monkeypatch.setattr(run, "estimate_tokens", per_token(100))
    monkeypatch.setattr(models_tabpfn, "remaining_tokens", lambda: None)


@pytest.fixture
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runner sees an API key, which a resume needs; nothing else does (models are fakes)."""
    monkeypatch.setattr(run, "api_token", lambda: "fake-key-for-tests")


def edited(source: Path, target: Path, edit: Callable[[dict[str, Any]], object]) -> Path:
    """Write a copy of a YAML config with `edit` applied."""
    cfg = yaml.safe_load(source.read_text())
    edit(cfg)
    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return target


def per_token(tokens_per_row: int) -> Callable[..., int]:
    """estimate_tokens stand-in: tabpfn4 costs tokens_per_row per training row."""
    return lambda model, task_type, n_train, *rest: (
        tokens_per_row * n_train if model == "tabpfn4" else 0
    )


API_RUN = "synth__y_cls__tabpfn4__uniform__n500__s0"
API_ONLY = {"tasks": ["y_cls"], "strategies": ["uniform"], "models": ["tabpfn4"]}
PENDING_ID = "1305a94b-0000-4000-8000-000000000001"
PENDING_RECORD = {
    "model_id": "fit-1",
    "pending_prediction": {"fitted_test_set_id": PENDING_ID, "output_type": "probas"},
}


def drop_last_row(results_dir: Path) -> None:
    """runs.csv without its last row: as if the process had died before writing it."""
    path = results_dir / "runs.csv"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))


def test_rows_predictions_and_skips(
    fakes: SimpleNamespace,
    synthetic_config: Path,
    results_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    written = run.run_experiment(synthetic_config)
    runs = ledger.load_runs()
    assert list(written.columns) == RUN_COLUMNS
    assert len(runs) == len(written) == 45 and runs["run_id"].is_unique

    local, api = runs[runs["model"] != "tabpfn4"], runs[runs["model"] == "tabpfn4"]
    assert (local["status"] == "ok").all() and len(api) == 9
    assert (api["status"] == "skipped").all()
    assert (api["error"] == "no API key (PRIOR_LABS_API_KEY in .env)").all()
    assert (api["backend"] == "api").all() and api["model_version"].isna().all()
    assert (local["backend"] == "local").all()
    assert (local["model_version"] == "fake " + local["model"]).all()
    assert local["model_info"].map(lambda text: json.loads(text)["seed"]).eq(local["seed"]).all()
    assert (runs["data_version"] == load_meta("synth").version()).all()
    # local models have params {}: one hash for case_control samples, one for the rest; TabPFN
    # is fingerprinted by what its requests send (model version, estimators)
    assert runs["run_hash"].str.fullmatch("[0-9a-f]{12}").all()
    assert local.groupby(local["strategy"] == "case_control")["run_hash"].nunique().eq(1).all()
    assert not set(api["run_hash"]) & set(local["run_hash"])
    assert runs["eval_hash"].nunique() == 1 and runs["test_sha256"].str.len().eq(64).all()

    first = runs.iloc[0]
    assert (first["hardware_cpu"], first["git_commit"], first["python_version"]) == (
        "Test CPU",
        "abc1234",
        "3.12.0",
    )
    assert json.loads(first["package_versions"]) == {"numpy": "2.0"}
    assert all(
        datetime.fromisoformat(t).utcoffset().total_seconds() == 0 for t in runs["timestamp_utc"]
    )
    assert (
        (local[["metric_main", "metric_main_ci_low", "peak_rss_gb"]] == [0.5, 0.4, 1.5]).all().all()
    )
    assert local[["fit_seconds", "predict_seconds", "total_seconds"]].notna().all().all()
    assert (local["est_tokens"] == 0).all() and local["actual_tokens"].isna().all()

    cls, reg = local[local["task"] == "y_cls"], local[local["task"] == "y_reg"]
    assert (cls["metric_main_name"] == "pr_auc").all() and cls["rmse"].isna().all()
    assert (cls["n_pos_train"] / cls["n_train"] == cls["train_prevalence"]).all()
    # distinct groups (drives) behind the positive rows: never more than the rows
    assert (cls["n_pos_groups"] <= cls["n_pos_train"]).all() and (cls["n_pos_groups"] > 0).all()
    assert (reg["metric_main_name"] == "rmse").all() and reg["pr_auc"].isna().all()
    assert reg[["pool_prevalence", "n_pos_train", "train_prevalence"]].isna().all().all()
    assert reg["n_pos_groups"].isna().all()

    files = sorted(path.name for path in (results_dir / "predictions").iterdir())
    assert files == sorted(f"{run_id}.parquet" for run_id in local["run_id"])
    for row in local.itertuples():
        predictions = pd.read_parquet(results_dir / "predictions" / f"{row.run_id}.parquet")
        assert list(predictions.columns) == list(PRED_COLUMNS) and len(predictions) == row.n_test
        assert predictions["y_true"].notna().all()
        assert run._stamp_of(row.run_id)["timestamp_utc"] == row.timestamp_utc  # its attempt
        replicates = np.load(results_dir / "bootstrap" / f"{row.run_id}.npy")
        assert replicates.dtype == np.float32 and replicates.size == 20  # n_boot of the config
    assert not (results_dir / "pending").exists()  # API runs only

    out = capsys.readouterr().out
    assert "synth: 45 runs planned, 0 already done, 45 to go" in out
    assert " synth__y_cls__prior__uniform__n500__s0  pr_auc=0.5000 " in out
    assert "synth__y_cls__tabpfn4__uniform__n500__s0  skipped: no API key" in out
    assert "36 ok, 9 skipped, 0 errors" in out


def test_task_pools_and_training_data(fakes: SimpleNamespace, synthetic_config: Path) -> None:
    train, test, meta = load_dataset("synth")
    run.run_experiment(synthetic_config, models=["prior"])
    regression_pool = int(train["y_reg"].notna().sum())
    assert regression_pool < len(train)  # positives have no y_reg

    for sample, model in zip(fakes.samples, fakes.models, strict=True):
        classification = sample.y is not None
        assert sample.pool_size == (len(train) if classification else regression_pool)
        assert sample.time.dtype.kind == "M" and len(sample.time) == sample.pool_size
        assert sample.groups.dtype == np.int32 and len(sample.groups) == sample.pool_size
        assert sample.max_pos_frac == 0.5
        X = model.X
        assert list(X.columns) == meta.features and model.cat_cols == meta.categorical
        assert (X.dtypes[meta.categorical] == np.int32).all()
        assert (X.dtypes.drop(meta.categorical) == np.float32).all()
        target = "y_cls" if classification else "y_reg"
        assert len(X) == sample.n
        np.testing.assert_array_equal(model.y, train[target].to_numpy()[X.index])
        assert model.y.dtype == (np.int8 if classification else np.float32)
        # the cluster of each training row (cluster_col "g"), for validation splits
        assert model.groups.dtype == np.int32 and len(model.groups) == len(X)
        clusters = train[meta.cluster_col].to_numpy()[X.index]
        np.testing.assert_array_equal(pd.factorize(model.groups)[0], pd.factorize(clusters)[0])
    assert {s.strategy for s in fakes.samples if s.y is None} == {"uniform", "recent", "spread"}

    boot = fakes.boots[0]
    assert (boot.n_boot, boot.alpha, boot.seed) == (20, 0.1, 0)
    assert boot.groups.dtype == np.int32 and len(boot.groups) == boot.n_test
    assert {b.n_test for b in fakes.boots} == {len(test), int(test["y_reg"].notna().sum())}


def test_prior_correction_for_case_control_and_spread(
    fakes: SimpleNamespace, synthetic_config: Path
) -> None:
    train, _, _ = load_dataset("synth")
    written = run.run_experiment(synthetic_config, models=["prior"], tasks=["y_cls"])
    shifted = written[written["strategy"].isin(["case_control", "spread"])]
    assert set(shifted["strategy"]) == {"case_control", "spread"}
    assert fakes.corrections == [
        (pytest.approx(train["y_cls"].mean()), prevalence)
        for prevalence in shifted["train_prevalence"]
    ]


def test_resume_force_and_repeated_skips(
    fakes: SimpleNamespace,
    synthetic_config: Path,
    results_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    subset = {"tasks": ["y_cls"], "sizes": [500]}
    first = run.run_experiment(synthetic_config, **subset)
    assert first["status"].value_counts().to_dict() == {"ok": 16, "skipped": 4}
    csv_text = (results_dir / "runs.csv").read_text()

    again = run.run_experiment(synthetic_config, **subset)
    assert again.empty  # finished runs are kept, the unchanged skips are not recorded twice
    assert (results_dir / "runs.csv").read_text() == csv_text
    assert "20 runs planned, 16 already done, 4 to go" in capsys.readouterr().out

    forced = run.run_experiment(synthetic_config, force=True, **subset)
    assert forced["status"].value_counts().to_dict() == {"ok": 16}
    assert len(ledger.load_runs()) == 20 + 16

    monkeypatch.setattr(run, "estimate_tokens", per_token(10_000))  # 5M tokens per run
    changed = run.run_experiment(synthetic_config, **subset)
    assert len(changed) == 4 and changed["error"].str.contains("max_tokens_per_run").all()
    assert run.run_experiment(synthetic_config, **subset).empty


def test_budget_decides_and_refusals_are_skipped(
    fakes: SimpleNamespace,
    synthetic_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run, "estimate_tokens", per_token(1_000))
    monkeypatch.setattr(models_tabpfn, "remaining_tokens", lambda: None)

    written = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(written["n_train"]) == [500, 2000]
    assert list(written["status"]) == ["ok", "skipped"]
    assert list(written["est_tokens"]) == [500_000, 2_000_000]
    assert written["error"].iloc[1] == "estimated 2,000,000 tokens > max_tokens_per_run 1,000,000"
    assert written["backend"].iloc[0] == "api" and len(fakes.models) == 1
    runs = ledger.load_runs()
    assert list(runs["status"]) == ["started", "ok", "skipped"]  # write-ahead row of the API run
    assert runs["timestamp_utc"].iloc[0] == runs["timestamp_utc"].iloc[1]
    assert spent_tokens(runs) == 500_000  # its two rows are one attempt

    again = run.run_experiment(synthetic_config, force=True, max_tokens=600_000, **API_ONLY)
    assert again.empty  # the refusal is reported, never recorded over the finished run
    assert "skipped: spent 500,000 + estimated 500,000 > budget 600,000" in capsys.readouterr().out
    assert len(fakes.models) == 1  # refused runs never build or call the model


def test_changing_settings_and_back_never_bills_a_finished_api_run_again(
    fakes: SimpleNamespace,
    metered: None,
    synthetic_config: Path,
    results_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    subset = {"tasks": ["y_cls"], "strategies": ["uniform"], "sizes": [500]}
    first = run.run_experiment(synthetic_config, **subset)  # prior, lightgbm x 2; API x 1
    assert len(first) == 5 and len(fakes.models) == 5
    paid = first[first["model"] == "tabpfn4"].iloc[0]
    spent = spent_tokens(ledger.load_runs())

    def variant(name: str, edit: Callable[[dict[str, Any]], object]) -> Path:
        return edited(synthetic_config, tmp_path / f"{name}.yaml", edit)

    # 1. Other bootstrap settings: every run is scored again from its saved predictions
    boot = variant("boot", lambda cfg: cfg["experiment"]["bootstrap"].update(n_boot=30))
    rescored = run.run_experiment(boot, **subset)
    assert len(rescored) == 5 and (rescored["status"] == "ok").all()
    assert len(fakes.models) == 5  # nothing was fitted, nothing was billed
    assert set(rescored["eval_hash"]) == {run.eval_hash(load_config(boot))}
    assert [b.n_boot for b in fakes.boots[-5:]] == [30] * 5
    assert np.load(results_dir / "bootstrap" / f"{API_RUN}.npy").size == 30
    assert spent_tokens(ledger.load_runs()) == spent
    # 2. ... and back: scored again, still nothing runs
    assert len(run.run_experiment(synthetic_config, **subset)) == 5
    assert len(fakes.models) == 5 and spent_tokens(ledger.load_runs()) == spent
    assert "no new tokens (evaluated from saved predictions)" in capsys.readouterr().out

    # 3. Other model parameters: the API run is stale, skipped with the command for it alone
    one = variant("one", lambda cfg: cfg["experiment"]["models"]["tabpfn4"].update(
        params={"n_estimators": 1}))  # fmt: skip
    stale = run.run_experiment(one, **subset)
    assert list(stale["model"]) == ["tabpfn4"] and list(stale["status"]) == ["skipped"]
    reason = stale["error"].iloc[0]
    assert reason.startswith("finished earlier with other settings (the model's parameters")
    assert "--force --models tabpfn4 --tasks y_cls --strategies uniform --sizes 500" in reason
    assert len(fakes.models) == 5
    assert "tabpfn4" not in set(plots.completed(ledger.load_runs(), "synth", "y_cls")["model"])

    # 4. ... and back: the paid row is shown again, without a model, a request or new tokens
    restored = run.run_experiment(synthetic_config, **subset)
    assert list(restored["status"]) == ["ok"]
    assert restored["timestamp_utc"].iloc[0] == paid["timestamp_utc"]  # the same attempt
    assert len(fakes.models) == 5
    runs = ledger.load_runs()
    assert (runs["status"] == "started").sum() == 1  # the first attempt's write-ahead row only
    assert spent_tokens(runs) == spent
    assert "tabpfn4" in set(plots.completed(runs, "synth", "y_cls")["model"])
    assert run.run_experiment(synthetic_config, **subset).empty  # all done now
    assert "shown again" in capsys.readouterr().out

    # 5. Writing a default out changes nothing
    four = variant("four", lambda cfg: cfg["experiment"]["models"]["tabpfn4"].update(
        params={"n_estimators": 4}))  # fmt: skip
    assert run.run_experiment(four, **subset).empty

    # 6. --force alone runs the baselines again; naming the API model buys it again
    forced = run.run_experiment(synthetic_config, force=True, **subset)
    assert set(forced["model"]) == {"prior", "lightgbm"}
    named = run.run_experiment(synthetic_config, force=True, models=["tabpfn4"], **subset)
    assert list(named["status"]) == ["ok"] and len(fakes.models) == 5 + 4 + 1


def test_a_stale_runs_command_names_that_run_alone(
    fakes: SimpleNamespace, metered: None, synthetic_config: Path, tmp_path: Path
) -> None:
    subset = {"tasks": ["y_cls"], "models": ["tabpfn4"], "sizes": [500]}
    first = run.run_experiment(synthetic_config, **subset)  # four strategies, one seed each
    assert len(first) == 4 and (first["status"] == "ok").all()
    changed = edited(
        synthetic_config, tmp_path / "frac.yaml", lambda c: c["experiment"].update(max_pos_frac=0.3)
    )
    stale = run.run_experiment(changed, **subset)  # max_pos_frac matters to case_control only
    assert list(stale["strategy"]) == ["case_control"] and list(stale["status"]) == ["skipped"]
    assert "--strategies case_control --sizes 500" in stale["error"].iloc[0]
    assert len(fakes.models) == 4


def test_an_attempt_that_may_have_been_billed_is_never_bought_again_silently(
    fakes: SimpleNamespace,
    metered: None,
    synthetic_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fakes.predict_error = TimeoutError(f"Prediction {PENDING_ID} did not reach a terminal state")
    first = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(first["status"]) == ["error", "skipped"]  # the next API run was stopped
    assert first["fit_seconds"].notna().iloc[0]  # its predict request may have gone out

    fakes.predict_error = None
    plan = run.run_experiment(synthetic_config, dry_run=True, **API_ONLY)
    assert list(plan["action"]) == ["skip", "run"]
    capsys.readouterr()
    again = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(again["n_train"]) == [2000]  # the refusal is printed, never recorded
    assert len(fakes.models) == 2  # one model per call: the n500 run was not built again
    out = capsys.readouterr().out
    assert "may have been billed (its predict request may have been sent)" in out
    assert f'wait_for_predict("{PENDING_ID}")' in out
    assert "--force --models tabpfn4 --tasks y_cls --strategies uniform --sizes 500" in out

    bought = run.run_experiment(synthetic_config, force=True, sizes=[500], **API_ONLY)
    assert list(bought["status"]) == ["ok"] and len(fakes.models) == 3  # named: bought again


def test_a_skip_reason_is_printed_whole_though_runs_csv_clips_it() -> None:
    reason = "x" * 2 * run.MAX_MESSAGE + " to buy it again: uv run advent run --force"
    row = {"run_id": API_RUN, "status": "skipped", "error": run._clip(reason)}
    assert len(row["error"]) == run.MAX_MESSAGE
    assert run._progress(1, 1, row, reason).endswith("to buy it again: uv run advent run --force")
    assert run._progress(1, 1, row).endswith("...")  # without the reason: the clipped cell


def test_a_failed_fit_runs_again_because_nothing_was_billed(
    fakes: SimpleNamespace, metered: None, synthetic_config: Path
) -> None:
    fakes.fit_error = ConnectionError("upload failed")
    first = run.run_experiment(synthetic_config, sizes=[500], **API_ONLY)
    assert list(first["status"]) == ["error"] and first["fit_seconds"].isna().all()
    fakes.fit_error = None
    again = run.run_experiment(synthetic_config, sizes=[500], **API_ONLY)
    assert list(again["status"]) == ["ok"] and len(fakes.models) == 2


def test_a_killed_attempt_runs_again_only_if_its_fit_never_finished(
    fakes: SimpleNamespace, metered: None, synthetic_config: Path, results_dir: Path
) -> None:
    subset = {"sizes": [500], **API_ONLY}
    fakes.fit_error = KeyboardInterrupt()  # stands in for a kill during the (free) fit
    with pytest.raises(KeyboardInterrupt):
        run.run_experiment(synthetic_config, **subset)
    drop_last_row(results_dir)  # a killed process records no outcome: "started" stands
    assert list(ledger.load_runs()["status"]) == ["started"]
    fakes.fit_error = None
    plan = run.run_experiment(synthetic_config, dry_run=True, **subset)
    assert list(plan["action"]) == ["run"]  # its fit never finished: no request went out

    fakes.predict_error = KeyboardInterrupt()  # a kill after the fit: the request may be out
    with pytest.raises(KeyboardInterrupt):
        run.run_experiment(synthetic_config, **subset)
    drop_last_row(results_dir)
    assert (results_dir / "pending" / f"{API_RUN}.json").exists()
    plan = run.run_experiment(synthetic_config, dry_run=True, **subset)
    assert list(plan["action"]) == ["skip"] and "may have been billed" in plan["reason"].iloc[0]


def test_an_accepted_prediction_is_fetched_without_a_new_request(
    fakes: SimpleNamespace,
    metered: None,
    api_key: None,
    synthetic_config: Path,
    results_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fakes.pending_error = KeyboardInterrupt()  # Ctrl-C while waiting for an accepted prediction
    with pytest.raises(KeyboardInterrupt):
        run.run_experiment(synthetic_config, **API_ONLY)
    pending_file = results_dir / "pending" / f"{API_RUN}.json"
    pending = json.loads(pending_file.read_text())
    assert pending["prediction_id"] == PENDING_ID and pending["model_record"] == PENDING_RECORD
    assert pending["row"]["fit_seconds"] is not None
    assert datetime.fromisoformat(pending["predict_started_utc"]).utcoffset().total_seconds() == 0
    attempt = ledger.load_runs().iloc[-1]
    assert (attempt["status"], attempt["error"]) == ("error", "interrupted")

    fakes.pending_error = None
    fakes.test_rows = len(load_dataset("synth")[1])
    plan = run.run_experiment(synthetic_config, dry_run=True, **API_ONLY)
    assert list(plan["action"]) == ["resume", "run"] and plan["est_tokens"].iloc[0] == 0
    second = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(second["status"]) == ["ok", "ok"]
    assert fakes.resumed == [PENDING_RECORD]  # fetched by its record: no new predict request
    resumed = second.iloc[0]
    assert resumed["timestamp_utc"] == attempt["timestamp_utc"]  # the same attempt
    assert resumed["fit_seconds"] == attempt["fit_seconds"] and pd.isna(resumed["error"])
    # the wait it was sent with broke off: its wall-clock predict time is unknown, not the fetch
    assert pd.isna(resumed["predict_seconds"]) and pd.isna(resumed["total_seconds"])
    info = json.loads(resumed["model_info"])
    assert info["resumed"] and info["prediction_id"] == PENDING_ID
    assert info["predict_started_utc"] == pending["predict_started_utc"]
    assert info["fetched_utc"] > info["predict_started_utc"]
    assert not pending_file.exists()
    assert run._stamp_of(API_RUN)["timestamp_utc"] == attempt["timestamp_utc"]
    runs = ledger.load_runs()
    assert (runs["status"] == "started").sum() == 2  # n500's first attempt and n2000
    assert spent_tokens(runs) == 50_000 + 200_000  # the paid attempt counts once
    assert "(fetched the prediction the server had accepted)" in capsys.readouterr().out


def test_a_resume_needs_the_api_and_keeps_the_record_until_then(
    fakes: SimpleNamespace,
    metered: None,
    synthetic_config: Path,
    results_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    subset = {"sizes": [500], **API_ONLY}
    fakes.pending_error = TimeoutError("poll timeout")
    run.run_experiment(synthetic_config, **subset)
    fakes.pending_error = None
    pending_file = results_dir / "pending" / f"{API_RUN}.json"
    rows = len(ledger.load_runs())

    fakes.unavailable.add("tabpfn4")  # ADVENT_ALLOW_API is off: try again another time
    capsys.readouterr()
    assert run.run_experiment(synthetic_config, **subset).empty
    out = capsys.readouterr().out
    assert "skipped: fetching the prediction its attempt paid for costs no tokens" in out
    fakes.unavailable.clear()
    # ADVENT_ALLOW_API=1 but no key (`PRIOR_LABS_API_KEY= make run`): the same, never a failure
    assert run.api_token() is None
    assert run.run_experiment(synthetic_config, **subset).empty
    assert "no API key (PRIOR_LABS_API_KEY in .env)" in capsys.readouterr().out
    assert pending_file.exists() and not fakes.resumed and len(ledger.load_runs()) == rows

    monkeypatch.setattr(run, "api_token", lambda: "fake-key-for-tests")
    fakes.test_rows = len(load_dataset("synth")[1])
    fetched = run.run_experiment(synthetic_config, **subset)
    assert list(fetched["status"]) == ["ok"] and fakes.resumed == [PENDING_RECORD]


def test_a_failed_fetch_keeps_the_record_unless_the_server_ended_the_prediction(
    fakes: SimpleNamespace,
    metered: None,
    api_key: None,
    synthetic_config: Path,
    results_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PredictionGoneError(RuntimeError):  # the name tabpfn-client gives it
        pass

    subset = {"sizes": [500], **API_ONLY}
    fakes.pending_error = TimeoutError("poll timeout")
    run.run_experiment(synthetic_config, **subset)
    fakes.pending_error = None
    pending_file = results_dir / "pending" / f"{API_RUN}.json"

    fakes.resume_error, fakes.still_pending = TimeoutError("still running"), True
    failed = run.run_experiment(synthetic_config, **subset)
    assert list(failed["status"]) == ["error"] and pending_file.exists()  # the next call tries
    assert "its record stays in results/pending/" in failed["error"].iloc[0]
    # a failure before the client could load the record (no key, network): the client holds
    # nothing, but the server was never asked, so the record stays
    fakes.resume_error, fakes.still_pending = RuntimeError("No API key: set it in .env"), False
    failed = run.run_experiment(synthetic_config, **subset)
    assert list(failed["status"]) == ["error"] and pending_file.exists()
    info = json.loads(failed["model_info"].iloc[0])  # the fake's info() has no id: the record's
    assert info["prediction_id"] == PENDING_ID and info["resumed"] and not info["fetched_utc"]

    # fetched, then a local failure (disk full) before the predictions were saved
    fakes.resume_error, fakes.test_rows = None, len(load_dataset("synth")[1])
    save = run._save_predictions

    def full_disk(*args: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(run, "_save_predictions", full_disk)
    failed = run.run_experiment(synthetic_config, **subset)
    assert list(failed["status"]) == ["error"] and pending_file.exists()
    assert json.loads(failed["model_info"].iloc[0])["fetched_utc"]
    monkeypatch.setattr(run, "_save_predictions", save)
    assert list(run.run_experiment(synthetic_config, dry_run=True, **subset)["action"]) == [
        "resume"
    ]

    # only the server's word ends it: the prediction failed or is gone
    fakes.resume_error = PredictionGoneError(f"The server does not have prediction {PENDING_ID}")
    gone = run.run_experiment(synthetic_config, **subset)
    assert list(gone["status"]) == ["error"] and not pending_file.exists()
    assert "the server has no result left to fetch" in gone["error"].iloc[0]
    plan = run.run_experiment(synthetic_config, dry_run=True, **subset)
    assert list(plan["action"]) == ["skip"]  # may have been billed: only --force buys it again
    assert "the server reported that its prediction failed or is gone" in plan["reason"].iloc[0]
    assert len(fakes.resumed) == 4
    runs = ledger.load_runs()
    assert spent_tokens(runs) == 50_000  # every fetch belongs to the one paid attempt


def test_a_process_killed_after_saving_its_predictions_is_recovered(
    fakes: SimpleNamespace, metered: None, synthetic_config: Path, results_dir: Path
) -> None:
    fakes.boot_error = MemoryError("bootstrap")  # fails after the predictions were saved
    first = run.run_experiment(synthetic_config, sizes=[500], **API_ONLY)
    drop_last_row(results_dir)  # as if killed before the outcome was written
    assert list(ledger.load_runs()["status"]) == ["started"]
    fakes.boot_error = None
    second = run.run_experiment(synthetic_config, sizes=[500], **API_ONLY)
    assert list(second["status"]) == ["ok"] and len(fakes.models) == 1  # recovered, not bought
    assert second["fit_seconds"].iloc[0] == first["fit_seconds"].iloc[0]  # from the stamp
    assert second["timestamp_utc"].iloc[0] == first["timestamp_utc"].iloc[0]


def test_force_recovers_saved_predictions_before_buying_again(
    fakes: SimpleNamespace, metered: None, synthetic_config: Path
) -> None:
    fakes.boot_error = MemoryError("bootstrap")
    run.run_experiment(synthetic_config, sizes=[500], **API_ONLY)
    fakes.boot_error = None
    forced = run.run_experiment(synthetic_config, force=True, sizes=[500], **API_ONLY)
    assert list(forced["status"]) == ["ok"] and len(fakes.models) == 1


def test_an_unfinished_attempt_under_other_settings_is_never_bought_again_silently(
    fakes: SimpleNamespace,
    metered: None,
    synthetic_config: Path,
    results_dir: Path,
    tmp_path: Path,
) -> None:
    subset = {"sizes": [500], **API_ONLY}
    one = edited(
        synthetic_config,
        tmp_path / "one.yaml",
        lambda cfg: cfg["experiment"]["models"]["tabpfn4"].update(params={"n_estimators": 1}),
    )
    # 1. A wait that broke off, then other model parameters: as stale as a finished run
    fakes.predict_error = TimeoutError("poll timeout")
    run.run_experiment(synthetic_config, **subset)
    fakes.predict_error = None
    plan = run.run_experiment(one, dry_run=True, **subset)
    assert list(plan["action"]) == ["skip"]
    reason = plan["reason"].iloc[0]
    assert "under other settings (the model's parameters or max_pos_frac changed)" in reason
    assert "--force --models tabpfn4 --tasks y_cls --strategies uniform --sizes 500" in reason
    skipped = run.run_experiment(one, **subset)
    assert list(skipped["status"]) == ["skipped"] and len(fakes.models) == 1  # nothing built
    # ... and back: still the attempt that may have been billed, still nothing bought
    plan = run.run_experiment(synthetic_config, dry_run=True, **subset)
    assert list(plan["action"]) == ["skip"] and "may have been billed" in plan["reason"].iloc[0]
    # naming it buys it with the new settings
    bought = run.run_experiment(one, force=True, **subset)
    assert list(bought["status"]) == ["ok"] and len(fakes.models) == 2


def test_saved_predictions_under_other_settings_are_never_bought_again_silently(
    fakes: SimpleNamespace,
    metered: None,
    synthetic_config: Path,
    results_dir: Path,
    tmp_path: Path,
) -> None:
    subset = {"sizes": [500], **API_ONLY}
    fakes.boot_error = MemoryError("bootstrap")  # predictions saved, then the process is killed
    run.run_experiment(synthetic_config, **subset)
    drop_last_row(results_dir)
    fakes.boot_error = None
    one = edited(
        synthetic_config,
        tmp_path / "one.yaml",
        lambda cfg: cfg["experiment"]["models"]["tabpfn4"].update(params={"n_estimators": 1}),
    )
    assert list(run.run_experiment(one, dry_run=True, **subset)["action"]) == ["skip"]
    assert list(run.run_experiment(synthetic_config, dry_run=True, **subset)["action"]) == [
        "recover"
    ]
    assert len(fakes.models) == 1


def test_a_prediction_the_server_reported_failed_offers_nothing_to_fetch(
    fakes: SimpleNamespace, metered: None, synthetic_config: Path
) -> None:
    class PredictFailedError(RuntimeError):  # the name tabpfn-client gives it
        pass

    fakes.predict_error = PredictFailedError(f"Prediction {PENDING_ID} failed: worker crashed")
    run.run_experiment(synthetic_config, sizes=[500], **API_ONLY)
    fakes.predict_error = None
    plan = run.run_experiment(synthetic_config, dry_run=True, sizes=[500], **API_ONLY)
    reason = plan["reason"].iloc[0]
    assert list(plan["action"]) == ["skip"] and "may have been billed" in reason
    assert "the server reported that its prediction failed or is gone" in reason
    assert "wait_for_predict" not in reason


def test_the_fetch_hint_names_only_a_prediction_id(results_dir: Path) -> None:
    fit = "0a1b2c3d-0000-4000-8000-000000000042"

    def attempt(error: str, prediction_id: str | None = None) -> dict[str, Any]:
        info = json.dumps({"prediction_id": prediction_id})
        return {"run_id": API_RUN, "timestamp_utc": "t", "run_hash": "h", "error": error} | {
            "model_info": info
        }

    not_found = (
        f"FittedModelNotFoundError: Fitted model {fit} was not found on the server. "
        f"(trace id {PENDING_ID.replace('1305', 'abcd')})"
    )
    assert run._prediction_id(attempt(not_found)) is None  # a fit's id, a trace's: never
    for error in (
        f"TimeoutError: Prediction {PENDING_ID} did not reach a terminal state",
        f"RuntimeError: Polling prediction {PENDING_ID} failed 4 times in a row: 500",
    ):
        assert run._prediction_id(attempt(error)) == PENDING_ID
    assert run._prediction_id(attempt(not_found, prediction_id=PENDING_ID)) == PENDING_ID


@pytest.mark.parametrize("finished_first", [False, True])
def test_a_prediction_the_server_keeps_under_other_settings_is_named_in_the_skip(
    fakes: SimpleNamespace,
    metered: None,
    api_key: None,
    synthetic_config: Path,
    results_dir: Path,
    tmp_path: Path,
    finished_first: bool,
) -> None:
    subset = {"sizes": [500], **API_ONLY}

    def estimators(n: int) -> Path:
        return edited(
            synthetic_config,
            tmp_path / f"est{n}.yaml",
            lambda cfg: cfg["experiment"]["models"]["tabpfn4"].update(params={"n_estimators": n}),
        )

    held_settings, other = estimators(1), estimators(2)
    if finished_first:  # it finished under the default settings first
        assert list(run.run_experiment(synthetic_config, **subset)["status"]) == ["ok"]
    fakes.pending_error = TimeoutError("poll timeout")  # accepted, then the wait broke off
    forced = run.run_experiment(held_settings, force=finished_first, **subset)
    assert list(forced["status"]) == ["error"]
    fakes.pending_error = None

    plan = run.run_experiment(other, dry_run=True, **subset)
    reason = plan["reason"].iloc[0]
    assert list(plan["action"]) == ["skip"]
    assert reason.startswith(
        "finished earlier with other settings" if finished_first else "its attempt of"
    )
    assert f"its attempt of {forced['timestamp_utc'].iloc[0]} under other settings" in reason
    assert "the server keeps its prediction for at least a day after it completes" in reason
    assert "going back to those settings fetches it for free" in reason
    assert "left no result" not in reason
    assert "--force --models tabpfn4 --tasks y_cls --strategies uniform --sizes 500" in reason
    skipped = run.run_experiment(other, **subset)
    assert list(skipped["status"]) == ["skipped"]  # recorded, nothing built or bought

    fakes.test_rows = len(load_dataset("synth")[1])
    back = run.run_experiment(held_settings, **subset)  # back to its settings: fetched, free
    assert list(back["status"]) == ["ok"] and fakes.resumed == [PENDING_RECORD]
    assert len(fakes.models) == 1 + finished_first + 1  # the resume built one, bought nothing


def test_a_tabpfn4_variant_is_a_series_of_its_own(
    fakes: SimpleNamespace,
    synthetic_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quotes: list[str] = []

    def estimate(model: str, task_type: str, n_train: int, *rest: Any) -> int:
        quotes.append(model)
        return 10 * n_train if model.startswith("tabpfn") else 0

    monkeypatch.setattr(run, "estimate_tokens", estimate)
    monkeypatch.setattr(models_tabpfn, "remaining_tokens", lambda: None)
    path = edited(
        synthetic_config,
        tmp_path / "variant.yaml",
        lambda cfg: cfg["experiment"]["models"].update(
            tabpfn4_1est={"params": {"n_estimators": 1}, "max_n": 500, "max_seeds": 1}
        ),
    )
    subset = {"tasks": ["y_cls"], "strategies": ["uniform"], "sizes": [500]}
    written = run.run_experiment(path, models=["tabpfn4", "tabpfn4_1est"], **subset)
    assert list(written["run_id"]) == [API_RUN, "synth__y_cls__tabpfn4_1est__uniform__n500__s0"]
    assert (written["status"] == "ok").all() and (written["backend"] == "api").all()
    assert written["run_hash"].nunique() == 2  # 4 estimators against 1
    assert [model.params for model in fakes.models] == [{}, {"n_estimators": 1}]
    assert quotes == ["tabpfn4", "tabpfn4_1est"]  # both metered: quoted, budgeted, started
    assert (ledger.load_runs()["status"] == "started").sum() == 2
    assert plots.model_style("tabpfn4_1est")[0] == "TabPFN-4 (1est)"


def test_a_run_billed_above_its_quote_stops_the_api_runs_of_the_call(
    fakes: SimpleNamespace,
    metered: None,
    synthetic_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fakes.charge = 150_000  # three times the quote of 50,000
    written = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(written["status"]) == ["ok", "skipped"]
    assert written["error"].iloc[1] == (
        f"stopped after {API_RUN} was billed 150,000 tokens against a quote of 50,000: check the "
        "pricing, then run again"
    )
    assert len(fakes.models) == 1 and "[run] warning: stopped after" in capsys.readouterr().out


def test_a_second_writer_is_refused(fakes: SimpleNamespace, synthetic_config: Path) -> None:
    with ledger.writer_lock():  # another `advent run` on the same results
        with pytest.raises(RuntimeError, match="Another `advent run`"):
            run.run_experiment(synthetic_config, models=["prior"])
        plan = run.run_experiment(synthetic_config, models=["prior"], dry_run=True)
    assert len(plan) and not fakes.models  # a dry run writes nothing and needs no lock


def test_runs_on_another_test_set_are_never_mixed(
    fakes: SimpleNamespace,
    synthetic_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    subset = {"models": ["prior"], "tasks": ["y_cls"], "strategies": ["uniform"]}
    run.run_experiment(synthetic_config, **subset)
    monkeypatch.setattr(run, "_file_sha256", lambda path: "f" * 64)  # re-prepared differently
    with pytest.raises(RuntimeError, match="is not the one its runs on data_version"):
        run.run_experiment(synthetic_config, **subset)
    run.run_experiment(synthetic_config, dry_run=True, **subset)
    assert "[dry-run] warning: the prepared test set" in capsys.readouterr().out


def test_api_runs_warn_without_a_clean_commit(
    fakes: SimpleNamespace,
    metered: None,
    synthetic_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run, "git_commit", lambda: "nogit")
    run._environment.cache_clear()
    run.run_experiment(synthetic_config, sizes=[500], **API_ONLY)
    assert "git commit" not in capsys.readouterr().out  # no key, API off: nothing is paid
    monkeypatch.setenv("PRIOR_LABS_API_KEY", "fake-key-for-tests")  # the model is a fake
    monkeypatch.setenv(models_tabpfn.ALLOW_ENV, "1")
    run.run_experiment(synthetic_config, sizes=[2000], **API_ONLY)
    assert "API runs will record git commit 'nogit'" in capsys.readouterr().out


def test_a_failed_api_run_is_evaluated_from_its_saved_predictions(
    fakes: SimpleNamespace,
    metered: None,
    synthetic_config: Path,
    results_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fakes.boot_error = MemoryError("bootstrap")  # fails after predict, after the request is paid
    first = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(first["status"]) == ["error", "skipped"]
    assert first["error"].iloc[1].startswith(f"stopped after {API_RUN} failed")
    assert len(fakes.models) == 1  # the next API run was never built
    assert (results_dir / "predictions" / f"{API_RUN}.parquet").exists()

    fakes.boot_error = None
    second = run.run_experiment(synthetic_config, **API_ONLY)
    assert list(second["status"]) == ["ok", "ok"]
    assert len(fakes.models) == 2  # only the n2000 run called a model
    recovered, attempt = second.iloc[0], first.iloc[0]
    assert recovered["timestamp_utc"] == attempt["timestamp_utc"]  # the same attempt
    assert recovered["fit_seconds"] == attempt["fit_seconds"] and pd.isna(recovered["error"])
    assert spent_tokens(ledger.load_runs()) == 50_000 + 200_000  # each attempt once
    assert f"{API_RUN}  pr_auc=0.5000" in capsys.readouterr().out


def test_an_interrupt_is_recorded_then_stops_the_experiment(
    fakes: SimpleNamespace, metered: None, synthetic_config: Path
) -> None:
    fakes.predict_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run.run_experiment(synthetic_config, **API_ONLY)
    runs = ledger.load_runs()
    assert list(runs["status"]) == ["started", "error"] and runs["error"].iloc[1] == "interrupted"
    assert runs["timestamp_utc"].nunique() == 1
    assert spent_tokens(runs) == 50_000  # an interrupted request may still be charged


def test_models_that_cannot_be_built_are_skipped(
    fakes: SimpleNamespace, synthetic_config: Path
) -> None:
    fakes.unavailable.add("lightgbm")
    written = run.run_experiment(
        synthetic_config, tasks=["y_cls"], strategies=["uniform"], sizes=[500]
    )
    lightgbm = written[written["model"] == "lightgbm"]
    assert len(lightgbm) == 2 and (lightgbm["status"] == "skipped").all()
    assert (lightgbm["error"] == "model unavailable: lightgbm: switched off").all()
    assert (written.loc[written["model"] == "prior", "status"] == "ok").all()


def test_errors_are_recorded_and_the_experiment_goes_on(
    fakes: SimpleNamespace, synthetic_config: Path, results_dir: Path, tmp_path: Path
) -> None:
    message = "first line\n" + "x" * 2000
    path = edited(
        synthetic_config,
        tmp_path / "synth.yaml",
        lambda cfg: cfg["experiment"]["models"]["lightgbm"].update(params={"fail": message}),
    )
    written = run.run_experiment(path, tasks=["y_cls"], strategies=["uniform"])
    failed = written[written["model"] == "lightgbm"]
    assert len(failed) == 4 and (failed["status"] == "error").all()
    assert failed["error"].str.startswith("ValueError: first line xxx").all()
    assert (failed["error"].str.len() == run.MAX_MESSAGE).all()
    assert failed["metric_main"].isna().all() and failed["model_version"].notna().all()
    assert (written.loc[written["model"] == "prior", "status"] == "ok").all()
    assert not list((results_dir / "predictions").glob("*lightgbm*"))


def test_dry_run_plans_without_running(
    fakes: SimpleNamespace,
    synthetic_config: Path,
    results_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    quotes = []

    def estimate(model: str, *rest: Any) -> int:
        quotes.append((model, *rest[:3]))
        return 700_000 if model == "tabpfn4" else 0

    monkeypatch.setattr(run, "estimate_tokens", estimate)
    monkeypatch.setattr(models_tabpfn, "remaining_tokens", lambda: None)
    plan = run.run_experiment(synthetic_config, dry_run=True)

    assert list(plan.columns) == run.PLAN_COLUMNS and len(plan) == 45
    assert not (results_dir / "runs.csv").exists() and not (results_dir / "predictions").exists()
    assert not fakes.samples and not fakes.models
    api = plan[plan["model"] == "tabpfn4"]
    assert list(api["action"]) == ["run", "run"] + ["skip"] * 7  # 2,000,000 total budget
    assert api["cum_tokens"].max() == 1_400_000 and plan["cum_tokens"].is_monotonic_increasing
    assert set(plan.loc[plan["model"] != "tabpfn4", "action"]) == {"run"}
    assert len(quotes) == len(set(quotes))  # one quote per shape within a dry run

    out = capsys.readouterr().out
    assert "synth__y_reg__tabpfn4__spread__n500__s0" in out
    assert "skip: spent 1,400,000 + estimated 700,000 > budget 2,000,000" in out
    assert "38 would run, 7 would be skipped, 0 already done" in out
    assert "1,400,000 planned + 0 spent = 1,400,000 of a 2,000,000 budget" in out


def test_dry_run_says_which_costs_are_unknown_and_what_is_unfinished(
    fakes: SimpleNamespace,
    synthetic_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = run.run_experiment(synthetic_config, dry_run=True, **API_ONLY)  # no API key: no quote
    assert len(plan) == 2 and plan["est_tokens"].isna().all()
    out = capsys.readouterr().out
    assert "tokens: 0 planned + 0 spent" in out
    assert "[dry-run] 2 API runs have no quote (no API key, or the quote failed)" in out

    monkeypatch.setattr(run, "estimate_tokens", per_token(100))
    monkeypatch.setattr(models_tabpfn, "remaining_tokens", lambda: None)
    fakes.predict_error = TimeoutError("poll timeout")
    run.run_experiment(synthetic_config, sizes=[500], **API_ONLY)
    fakes.predict_error = None
    capsys.readouterr()
    run.run_experiment(synthetic_config, dry_run=True, **API_ONLY)
    out = capsys.readouterr().out
    assert "have no quote" not in out
    assert "[dry-run] 1 unfinished or unmeasured API attempts count 50,000 tokens" in out


def test_dry_run_marks_finished_runs_done(
    fakes: SimpleNamespace, synthetic_config: Path, results_dir: Path
) -> None:
    run.run_experiment(synthetic_config, models=["prior"])
    csv_text = (results_dir / "runs.csv").read_text()
    plan = run.run_experiment(synthetic_config, models=["prior", "lightgbm"], dry_run=True)
    assert set(plan.loc[plan["model"] == "prior", "action"]) == {"done"}
    assert set(plan.loc[plan["model"] == "lightgbm", "action"]) == {"run"}
    assert (results_dir / "runs.csv").read_text() == csv_text


def test_selection_and_unknown_names(fakes: SimpleNamespace, synthetic_config: Path) -> None:
    plan = run.run_experiment(
        synthetic_config,
        tasks=["y_reg"],
        models=["prior"],
        sizes=["full", "500"],
        strategies=["uniform"],
        dry_run=True,
    )
    assert set(zip(plan["task"], plan["model"], plan["strategy"], strict=True)) == {
        ("y_reg", "prior", "uniform")
    }
    assert list(plan["seed"]) == [0, 1, 0]  # 500 x 2 seeds, full x 1
    for selection in ({"tasks": ["y"]}, {"models": ["x"]}, {"sizes": [123]}, {"strategies": ["z"]}):
        with pytest.raises(ConfigError, match="unknown"):
            run.run_experiment(synthetic_config, dry_run=True, **selection)


def test_unprepared_changed_or_outdated_dataset(
    synthetic_config: Path, results_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = edited(synthetic_config, tmp_path / "missing.yaml", lambda c: c.update(name="none"))
    with pytest.raises(
        FileNotFoundError, match=r"not prepared yet\. Run: uv run advent data --config"
    ):
        run.run_experiment(missing)
    changed = edited(
        synthetic_config, tmp_path / "changed.yaml", lambda c: c["dataset"].update(seed=9)
    )
    with pytest.raises(RuntimeError, match="prepared with other parameters"):
        run.run_experiment(changed)
    monkeypatch.setattr(synthetic, "PREP_VERSION", synthetic.PREP_VERSION + 1)
    with pytest.raises(RuntimeError, match="older version of the preparation code"):
        run.run_experiment(synthetic_config)


def test_loaded_pools_have_no_object_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strings such as serial numbers load as categoricals and dates as datetime64."""
    import advent.data

    monkeypatch.setattr(advent.data, "PROCESSED_DIR", tmp_path)
    directory = tmp_path / "strings"
    directory.mkdir()
    dataclasses.replace(META, name="strings").save(directory / "meta.json")
    frame = pd.DataFrame(
        {
            "row_id": np.arange(4, dtype=np.int64),
            "t": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03"]).date,
            "g": ["ZA1", "ZB2", "ZA1", "ZC3"],
            "x0": np.array([0.1, np.nan, 0.3, 0.4], dtype=np.float32),
            "y_cls": np.array([0, 1, 0, 0], dtype=np.int8),
        }
    )
    frame.to_parquet(directory / "train_pool.parquet")
    frame.assign(test_weight=np.float32(1.0)).to_parquet(directory / "test.parquet")

    train, test, _ = load_dataset("strings", columns=["x0", "y_cls"])
    for loaded in (train, test):
        assert not any(pd.api.types.is_object_dtype(dtype) for dtype in loaded.dtypes)
        assert loaded["t"].dtype.kind == "M"
        assert isinstance(loaded["g"].dtype, pd.CategoricalDtype)
    assert run._codes(train["g"]).tolist() == [0, 1, 0, 2]


# ---------------------------------------------------------------------------------------------
# The real pipeline
# ---------------------------------------------------------------------------------------------
def test_end_to_end_on_the_synthetic_dataset(synthetic_config: Path, results_dir: Path) -> None:
    """Real sampling, models, metrics and hardware capture on the prepared synthetic dataset."""
    written = run.run_experiment(synthetic_config)
    runs = ledger.load_runs()
    assert list(runs.columns) == RUN_COLUMNS and len(runs) == len(written) == 45

    local, api = runs[runs["model"] != "tabpfn4"], runs[runs["model"] == "tabpfn4"]
    problems = local.loc[local["status"] != "ok", ["run_id", "error"]]
    assert problems.empty, problems.to_string()
    assert (api["status"] == "skipped").all() and api["error"].notna().all()

    for row in local.itertuples():
        predictions = pd.read_parquet(results_dir / "predictions" / f"{row.run_id}.parquet")
        assert list(predictions.columns) == list(PRED_COLUMNS) and len(predictions) == row.n_test
    cls, reg = local[local["task"] == "y_cls"], local[local["task"] == "y_reg"]
    assert cls["pr_auc"].between(0, 1).all() and (cls["metric_main"] == cls["pr_auc"]).all()
    assert (reg["rmse"] > 0).all() and (reg["metric_main"] == reg["rmse"]).all()
    assert (local["metric_main_ci_low"] <= local["metric_main_ci_high"]).all()
    lightgbm = local.loc[local["model"] == "lightgbm", "model_info"].map(json.loads)
    assert all(info["valid_split"] == "groups" for info in lightgbm)  # whole drives held out
    recorded = [
        "model_version",
        "model_info",
        "fit_seconds",
        "predict_seconds",
        "total_seconds",
        "peak_rss_gb",
        "hardware_cpu",
        "hardware_ram_gb",
        "hardware_os",
        "python_version",
        "package_versions",
        "git_commit",
    ]
    assert local[recorded].notna().all().all()
    assert run.run_experiment(synthetic_config).empty  # resumed: nothing left to do
