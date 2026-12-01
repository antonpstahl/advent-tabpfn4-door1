"""results/runs.csv: the append-only ledger of run attempts, and which row stands for a run.

load_runs() -> pd.DataFrame     runs.csv with typed columns (integer columns as nullable Int64), or
                                an empty frame with RUN_COLUMNS
append_run(row: dict) -> None   one row in a single flushed write, the header first if the file is
                                new; a file with another header is refused, never mixed
latest(runs) -> pd.DataFrame    the row that stands for each run_id now
current(runs) -> pd.DataFrame   the rows on each dataset's current data version

The runner (what is done), the figures and the report all read the ledger with these rules:
- Rows are never rewritten. A run_id gets one row per attempt, plus a "started" row before an
  API model is called, and a "skipped" row when it is refused (advent.schema.RUN_STATUS).
- latest: the last row of each run_id wins, except that a skipped row never hides an attempt
  (ok, error, started) recorded with the same run_hash: refusing to repeat a run does not undo
  it. A skipped row recorded for other settings (another run_hash) does hide older attempts.
- current: each dataset's current version is the data_version of its last row. Rows on other
  versions used another prepared dataset, and so another test set; they are never compared
  with the current ones.
"""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import ATTEMPT_STATUS, RUN_COLUMNS, RUNS_CSV

_INT_COLUMNS = {"n_train", "seed", "n_test", "n_features", "n_pos_train"}
_INT_COLUMNS |= {"est_tokens", "actual_tokens"}
_TEXT_COLUMNS = {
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
    "data_version",
    "run_hash",
    "metric_main_name",
    "hardware_cpu",
    "hardware_gpu",
    "hardware_os",
    "python_version",
    "package_versions",
    "model_info",
    "status",
    "error",
}
_DTYPES: dict[str, Any] = {
    column: "Int64" if column in _INT_COLUMNS else str if column in _TEXT_COLUMNS else "float64"
    for column in RUN_COLUMNS
}


def load_runs() -> pd.DataFrame:
    """results/runs.csv with typed columns, or an empty frame with RUN_COLUMNS."""
    if not _has_content(RUNS_CSV):
        return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in _DTYPES.items()})
    _check_header(RUNS_CSV)
    return pd.read_csv(
        RUNS_CSV,
        dtype=_DTYPES,
        keep_default_na=False,  # only empty cells are missing ("None" can be a real value)
        na_values=[""],
        float_precision="round_trip",  # the default parser can be off in the last digit
    )


def append_run(row: dict[str, Any]) -> None:
    """Append one row to results/runs.csv, writing the header first if the file is new.

    The line goes out in a single write and is flushed to disk, so a crash cannot leave half a
    row behind. A file with a different header is refused instead of being corrupted.
    """
    unknown = sorted(set(row) - set(RUN_COLUMNS))
    if unknown:
        raise ValueError(f"Not columns of runs.csv: {unknown}")
    path = RUNS_CSV
    text = _csv_line([_cell(row.get(column)) for column in RUN_COLUMNS])
    if _has_content(path):
        _check_header(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = _csv_line(RUN_COLUMNS) + text
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def latest(runs: pd.DataFrame) -> pd.DataFrame:
    """The row that stands for each run_id now (rules: module docstring), in file order."""
    keys = runs["run_id"].astype(str) + "\x00" + runs["run_hash"].fillna("").astype(str)
    attempted = set(keys[runs["status"].isin(ATTEMPT_STATUS)])
    hidden = (runs["status"] == "skipped") & keys.isin(attempted)
    return runs[~hidden].drop_duplicates("run_id", keep="last")


def current(runs: pd.DataFrame) -> pd.DataFrame:
    """The rows on the data_version of their dataset's last row."""
    version = runs["data_version"].fillna("")
    newest = version.groupby(runs["dataset"].fillna(""), sort=False).transform("last")
    return runs[version == newest]


def _has_content(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _check_header(path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle), [])
    if header != RUN_COLUMNS:
        missing = [column for column in RUN_COLUMNS if column not in header]
        unexpected = [column for column in header if column not in RUN_COLUMNS]
        detail = (
            f"missing {missing}, unexpected {unexpected}"
            if missing or unexpected
            else "same columns in another order"
        )
        raise RuntimeError(
            f"{path} does not have the columns of advent.schema.RUN_COLUMNS ({detail}). "
            "Refusing to mix layouts: move the file away or migrate it."
        )


def _csv_line(cells: list[str]) -> str:
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerow(cells)
    return buffer.getvalue()


def _cell(value: Any) -> str:
    """CSV text of one value: empty when missing, shortest round-trip text for floats."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float | np.floating):
        return "" if np.isnan(value) else str(value)
    if isinstance(value, np.integer):
        return str(int(value))
    return str(value)
