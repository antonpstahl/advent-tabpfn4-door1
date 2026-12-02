"""Shared contracts between modules: paths, prepared-dataset layout, run identity, runs.csv schema.

Data preparation, runner, plots and report import their names from here. Change this file
deliberately and update every user of a changed name. How runs.csv is read (which row stands
for a run) is defined in advent.ledger.

Paths can be redirected with the environment variables ADVENT_DATA_DIR and ADVENT_RESULTS_DIR.
They are read once at import time, so tests set them before importing advent.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
CHECKSUMS_DIR = CONFIG_DIR / "checksums"  # <source>.json: raw file name -> sha256
DATA_DIR = Path(os.environ.get("ADVENT_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"  # RAW_DIR/<source>/...: downloads, never modified afterwards
PROCESSED_DIR = DATA_DIR / "processed"  # PROCESSED_DIR/<dataset name>/...
RESULTS_DIR = Path(os.environ.get("ADVENT_RESULTS_DIR", ROOT / "results"))
RUNS_CSV = RESULTS_DIR / "runs.csv"  # one row per attempt (advent.ledger), columns = RUN_COLUMNS
# <run_id>.parquet with PRED_COLUMNS; its schema metadata (PRED_STAMP) names the attempt
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
# <run_id>.npy: the bootstrap replicates of a run's main metric (float32, n_boot values). All runs
# of a task share the resamples, so the replicates of two runs give paired comparisons.
BOOTSTRAP_DIR = RESULTS_DIR / "bootstrap"
# <run_id>.json while an API run predicts: which attempt it is, when its request went out and,
# once the server has accepted the prediction, the client's record of it (tabpfn-client
# save_model), so that a later call can fetch a paid prediction without paying again. Removed
# once the predictions are saved, or once the server has reported the prediction failed or gone.
PENDING_DIR = RESULTS_DIR / "pending"
FIGURES_DIR = RESULTS_DIR / "figures"  # FIGURES_DIR/<dataset>/<task>/<figure>.{png,svg}
SUMMARY_MD = RESULTS_DIR / "summary.md"
README = ROOT / "README.md"
README_MARKERS = ("<!-- RESULTS:START -->", "<!-- RESULTS:END -->")

# ---------------------------------------------------------------------------------------------
# Prepared dataset layout (written by advent.data.<source>.prepare, read by advent.data)
#
#   PROCESSED_DIR/<name>/train_pool.parquet  rows that training samples are drawn from
#   PROCESSED_DIR/<name>/test.parquet        fixed held-out test set, never used for tuning
#   PROCESSED_DIR/<name>/meta.json           DatasetMeta (below)
#   PROCESSED_DIR/<name>/categories.json     {column: [label of code 0, label of code 1, ...]}
#
# Column conventions in both parquet files
#   ROW_ID       int64, unique across train_pool and test of one dataset
#   features     numeric: float32; categorical: int32 codes 0..K-1 built on the train pool,
#                -1 = missing or category unseen in the train pool
#   targets      classification: int8 0/1; regression: float32 (NaN = undefined for this row)
#   time_col     date/timestamp of the row (not a feature)
#   group_col    entity id for group splits, e.g. a drive serial number (not a feature)
#   cluster_col  correlated rows share a value; used for the cluster bootstrap (not a feature)
#   TEST_WEIGHT  float32, test.parquet only: inverse sampling probability of the row, so that
#                weighted metrics estimate the metric on the whole test period (1.0 for a
#                uniform test sample)
# ---------------------------------------------------------------------------------------------
TRAIN_POOL_FILE = "train_pool.parquet"
TEST_FILE = "test.parquet"
META_FILE = "meta.json"
CATEGORIES_FILE = "categories.json"
ROW_ID = "row_id"
TEST_WEIGHT = "test_weight"
PRED_COLUMNS = (ROW_ID, "y_true", "y_pred", "weight")
# Key of the parquet schema metadata of a predictions file: JSON with the run_id, timestamp_utc
# and run_hash of the attempt that wrote it, and its measured fields (fit/predict seconds, ...).
PRED_STAMP = b"advent.attempt"

TASK_TYPES = ("classification", "regression")
MAIN_METRIC = {"classification": "pr_auc", "regression": "rmse"}
CLASSIFICATION_METRICS = ("pr_auc", "roc_auc", "log_loss", "brier", "recall_at_1pct_fpr")
REGRESSION_METRICS = ("rmse", "mae", "r2")
HIGHER_IS_BETTER = {
    "pr_auc": True,
    "roc_auc": True,
    "log_loss": False,
    "brier": False,
    "recall_at_1pct_fpr": True,
    "rmse": False,
    "mae": False,
    "r2": True,
}


@dataclass
class DatasetMeta:
    """Everything the runner and the report need to know about a prepared dataset."""

    name: str
    source: str
    features: list[str]  # model input columns, in this order
    categorical: list[str]  # subset of features stored as int32 codes
    targets: dict[str, str]  # target column -> "classification" | "regression"
    time_col: str | None
    group_col: str | None
    cluster_col: str | None
    train_pool_rows: int
    test_rows: int
    train_period: list[str]  # [first, last] ISO dates, inclusive
    test_period: list[str]
    # target -> {"train_pool": prevalence, "test_weighted": prevalence}; classification only
    positive_rate: dict[str, dict[str, float]] = field(default_factory=dict)
    source_files: list[dict[str, Any]] = field(default_factory=list)  # url, path, sha256, bytes
    leakage_checks: dict[str, Any] = field(default_factory=dict)  # check name -> result (passed)
    params: dict[str, Any] = field(default_factory=dict)  # the config's dataset section, verbatim
    prep_version: int = 0  # the source module's PREP_VERSION when this was prepared
    notes: list[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=str) + "\n")

    @classmethod
    def load(cls, path: Path) -> DatasetMeta:
        return cls(**json.loads(Path(path).read_text()))

    def version(self) -> str:
        """Fingerprint of the prepared data, the same on every machine (runs.csv: data_version).

        It changes with the parameters, the source files, the preparation code (prep_version),
        the columns, the row counts or the periods. Paths and notes do not count.
        """
        return fingerprint(
            {
                "source": self.source,
                "prep_version": self.prep_version,
                "params": self.params,
                "source_sha256": sorted(str(f.get("sha256")) for f in self.source_files),
                "features": self.features,
                "categorical": self.categorical,
                "targets": self.targets,
                "rows": [self.train_pool_rows, self.test_rows],
                "periods": [self.train_period, self.test_period],
            }
        )


def fingerprint(obj: Any) -> str:
    """12 hex digits of the sha256 of obj as canonical JSON (sorted keys, as in meta.json)."""
    plain = json.loads(json.dumps(obj, default=str))
    text = json.dumps(plain, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RunSpec:
    """One planned run. The run_id is deterministic, which makes resuming possible."""

    config: str
    dataset: str
    task: str
    task_type: str
    target: str
    model: str
    strategy: str
    n_train: int
    seed: int
    # Size "full" (the whole task pool): the run_id says "nfull", not the resolved row count, so
    # that a re-prepared pool of another size is the same run (stale, never billed again
    # silently) instead of a new one. n_train still holds the resolved count.
    full: bool = False

    @property
    def run_id(self) -> str:
        size = "full" if self.full else self.n_train
        return f"{self.dataset}__{self.task}__{self.model}__{self.strategy}__n{size}__s{self.seed}"


# ok/error: an attempt that finished or failed. skipped: never attempted (budget, no API key).
# started: written before an API model is called and superseded by the attempt's outcome; as the
# last row of its attempt it means the process ended during the run.
RUN_STATUS = ("ok", "error", "skipped", "started")
ATTEMPT_STATUS = ("ok", "error", "started")  # rows of attempts that may have reached the model
RUN_COLUMNS = [
    # identity; the rows of one attempt share run_id and timestamp_utc (when the attempt started)
    "run_id",
    "timestamp_utc",
    "git_commit",
    "config",
    "dataset",
    "task",
    "task_type",
    "target",
    "model",
    "model_version",
    "backend",
    "strategy",
    "n_train",
    "seed",
    "data_version",  # DatasetMeta.version() of the prepared data the run used
    "run_hash",  # fingerprint of what decides the outcome besides run_id (advent.run.run_hash)
    "eval_hash",  # fingerprint of how it was scored: bootstrap settings (advent.run.eval_hash)
    # data actually used
    "n_test",
    "test_sha256",  # sha256 of the prepared test.parquet the run was scored on
    "n_features",
    "n_pos_train",
    "n_pos_groups",  # distinct groups (group_col, else cluster_col) with a positive sample row
    "train_prevalence",
    "pool_prevalence",
    # quality
    "metric_main_name",
    "metric_main",
    "metric_main_ci_low",
    "metric_main_ci_high",
    "pr_auc",
    "roc_auc",
    "log_loss",
    "brier",
    "recall_at_1pct_fpr",
    "rmse",
    "mae",
    "r2",
    # cost
    "fit_seconds",
    "predict_seconds",
    "total_seconds",
    "peak_rss_gb",  # peak resident set size of the whole process during fit + predict
    "peak_vram_gb",
    # Memory (advent.hardware.PeakMemory: physical footprint on macOS, which counts compressed
    # pages, else RSS) at the start of fit and at its peak during fit + predict; their
    # difference is what the run itself added (a lower bound: memory that earlier runs of the
    # process freed can be reused unseen). For API runs: the client side only.
    "mem_start_gb",
    "mem_peak_gb",
    "est_tokens",
    "actual_tokens",
    "cost_eur",
    # environment
    "hardware_cpu",
    "hardware_gpu",
    "hardware_ram_gb",
    "hardware_os",
    "python_version",
    "package_versions",  # JSON object: distribution -> version
    # JSON object: the parameters the model actually used; API runs add the server's timings and
    # the ids of the fit and of the prediction (advent.models_tabpfn.TabPFNAPIModel.info)
    "model_info",
    # outcome
    "status",
    "error",
]
