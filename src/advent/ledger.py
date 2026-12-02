"""results/runs.csv: the append-only ledger of run attempts, and which row stands for a run.

load_runs() -> pd.DataFrame     runs.csv with typed columns (integer columns as nullable Int64), or
                                an empty frame with RUN_COLUMNS
append_run(row: dict) -> None   one row in a single flushed write, the header first if the file is
                                new
writer_lock()                   context manager: the only writer of runs.csv (`advent run`) holds
                                it, so two processes can never plan, bill or append at once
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

The file is the token ledger too (advent.budget.spent_tokens), so it is never replaced or
emptied: moving it away would forget every paid run and let the next `advent run` buy them all
again. Two exceptions keep it usable, both with a copy of the old file next to it:
- Layout: a file whose header holds a subset of RUN_COLUMNS (written before columns were
  added) is read with the missing columns empty, and rewritten once with the current header
  before the next row is appended (backup: runs.csv.bak-<UTC time>). A header with columns
  RUN_COLUMNS does not know is refused.
- A last line without its newline (a write cut off by a power loss or a full disk) is ignored
  when reading, and moved to runs.csv.torn-<UTC time> before the next row is appended, so it is
  never glued to that row.
"""

from __future__ import annotations

import contextlib
import csv
import io
import os
import shutil
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import ATTEMPT_STATUS, RUN_COLUMNS, RUNS_CSV

_INT_COLUMNS = {"n_train", "seed", "n_test", "n_features", "n_pos_train", "n_pos_groups"}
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
    "eval_hash",
    "test_sha256",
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
    text = _complete_lines(RUNS_CSV) if _has_content(RUNS_CSV) else ""
    if not text:
        return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in _DTYPES.items()})
    header = next(csv.reader(io.StringIO(text)), [])
    _check_header(RUNS_CSV, header)
    try:
        runs = pd.read_csv(
            io.StringIO(text),
            dtype={column: _DTYPES[column] for column in header},
            keep_default_na=False,  # only empty cells are missing ("None" can be a real value)
            na_values=[""],
            float_precision="round_trip",  # the default parser can be off in the last digit
        )
    except (pd.errors.ParserError, ValueError) as err:
        raise RuntimeError(
            f"{RUNS_CSV} cannot be read: {err}. Repair that line by hand, and keep every other "
            "row: the file is the token ledger, and a deleted row of a paid run would be bought "
            "again."
        ) from None
    if header == RUN_COLUMNS:
        return runs
    missing = {
        column: pd.Series(index=runs.index, dtype=_DTYPES[column])
        for column in RUN_COLUMNS
        if column not in header
    }
    return pd.concat([runs, pd.DataFrame(missing, index=runs.index)], axis=1)[RUN_COLUMNS]


def append_run(row: dict[str, Any]) -> None:
    """Append one row to results/runs.csv, writing the header first if the file is new.

    The line goes out in a single write and is flushed to disk, so a killed process cannot leave
    half a row behind. A file of an older layout is migrated first, and a cut-off last line is
    moved aside (module docstring); a file with columns RUN_COLUMNS does not know is refused.
    """
    unknown = sorted(set(row) - set(RUN_COLUMNS))
    if unknown:
        raise ValueError(f"Not columns of runs.csv: {unknown}")
    path = RUNS_CSV
    text = _csv_line([_cell(row.get(column)) for column in RUN_COLUMNS])
    if _needs_header(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        text = _csv_line(RUN_COLUMNS) + text
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


@contextlib.contextmanager
def writer_lock() -> Iterator[None]:
    """Hold the exclusive lock on runs.csv (runs.csv.lock next to it) or refuse at once.

    Two `advent run` processes on one results directory would plan from the same ledger and
    bill the same runs twice, and each would book the other's charges as its own measured
    tokens. The lock is released when the block ends or the process dies.
    """
    try:
        import fcntl
    except ImportError:  # not POSIX: nothing to lock with (the Makefile needs a POSIX shell)
        print("advent: warning: cannot lock runs.csv on this system", file=sys.stderr)
        yield
        return
    path = RUNS_CSV.with_name(RUNS_CSV.name + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(
                f"Another `advent run` is using {RUNS_CSV}. Wait for it to finish: two runs at "
                "once would bill the same API runs twice and mix up their measured tokens."
            ) from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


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


def _needs_header(path: Path) -> bool:
    """Get the file ready for one more row; whether that row needs the header first.

    A file with no complete line (its first write was cut off) is moved aside whole. Otherwise
    the header is checked, a cut-off last line is moved aside and an older layout migrated.
    """
    if not _has_content(path):
        return True
    with path.open("rb") as handle:
        has_line = b"\n" in handle.read(1 << 16)  # a header is far shorter than 64 KiB
    if not has_line:
        _set_aside_torn_tail(path)
        return True
    with path.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle), [])
    _check_header(path, header)
    _set_aside_torn_tail(path)
    if header != RUN_COLUMNS:
        _migrate(path)
    return False


def _check_header(path: Path, header: list[str]) -> None:
    """Refuse a header that is not RUN_COLUMNS or a subset of them (an older layout)."""
    unexpected = [column for column in header if column not in RUN_COLUMNS]
    if unexpected or len(set(header)) != len(header) or not header:
        raise RuntimeError(
            f"{path} has columns that advent.schema.RUN_COLUMNS does not know ({unexpected}). "
            "Add them to RUN_COLUMNS or rename them in the file's header. Keep the file where "
            "it is: it is the token ledger, and without it every finished API run would be "
            "bought again."
        )


def _complete_lines(path: Path) -> str:
    """The file's text up to its last newline; a cut-off last line is left out (with a note)."""
    text = path.read_text(encoding="utf-8")
    if text.endswith("\n"):
        return text
    print(
        f"advent: warning: the last line of {path} was cut off and is ignored; the next "
        "`advent run` moves it aside",
        file=sys.stderr,
    )
    return text[: text.rfind("\n") + 1]


def _set_aside_torn_tail(path: Path) -> None:
    """Move a last line without its newline to <path>.torn-<UTC time>, keeping the rest."""
    with path.open("rb+") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(size - 1)
        if handle.read(1) == b"\n":
            return
        handle.seek(0)
        data = handle.read()
        keep = data.rfind(b"\n") + 1
        aside = path.with_name(f"{path.name}.torn-{_stamp()}")
        aside.write_bytes(data[keep:])
        handle.truncate(keep)
        handle.flush()
        os.fsync(handle.fileno())
    print(f"advent: warning: moved the cut-off last line of {path} to {aside}", file=sys.stderr)


def _migrate(path: Path) -> None:
    """Rewrite a file of an older layout with RUN_COLUMNS, keeping a copy of the old file."""
    runs = load_runs()  # the old rows, with the new columns empty
    backup = path.with_name(f"{path.name}.bak-{_stamp()}")
    shutil.copy2(path, backup)
    text = _csv_line(RUN_COLUMNS) + "".join(
        _csv_line([_cell(None if pd.isna(value) else value) for value in values])
        for values in runs[RUN_COLUMNS].itertuples(index=False, name=None)
    )
    partial = path.with_name(path.name + ".part")
    with partial.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    partial.replace(path)
    print(f"advent: {path} now has the current columns; the old file is {backup}", file=sys.stderr)


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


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
