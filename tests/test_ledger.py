"""advent.ledger (runs.csv I/O, which row stands for a run) and advent.budget.spent_tokens."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advent import ledger
from advent.budget import spent_tokens, unmeasured
from advent.schema import RUN_COLUMNS


def test_runs_csv_round_trip(results_dir: Path) -> None:
    empty = ledger.load_runs()
    assert list(empty.columns) == RUN_COLUMNS and empty.empty
    assert str(empty["n_train"].dtype) == "Int64" and empty["metric_main"].dtype == np.float64

    message = 'comma, "quotes"\nand a newline'
    ledger.append_run(
        {
            "run_id": "a",
            "status": "ok",
            "metric_main": 0.1 + 0.2,
            "pr_auc": np.float32(0.1),
            "n_train": np.int64(1000),
            "est_tokens": None,
            "run_hash": "0123456789ab",
            "error": message,
        }
    )
    ledger.append_run(
        {"run_id": "b", "status": "skipped", "rmse": float("nan"), "actual_tokens": 7}
    )

    assert (results_dir / "runs.csv").read_text().splitlines()[0] == ",".join(RUN_COLUMNS)
    runs = ledger.load_runs()
    assert list(runs.columns) == RUN_COLUMNS and list(runs["run_id"]) == ["a", "b"]
    a, b = runs.iloc[0], runs.iloc[1]
    assert a["metric_main"] == 0.1 + 0.2  # every digit survives
    assert a["pr_auc"] == 0.1  # float32 written as its shortest decimal
    assert a["n_train"] == 1000 and pd.isna(a["est_tokens"]) and a["error"] == message
    assert a["run_hash"] == "0123456789ab"
    assert pd.isna(b["rmse"]) and b["actual_tokens"] == 7 and pd.isna(b["error"])


def test_append_refuses_a_file_with_unknown_columns(results_dir: Path) -> None:
    path = results_dir / "runs.csv"
    path.write_text("run_id,accuracy\nold,0.9\n")
    with pytest.raises(RuntimeError, match="accuracy") as refused:
        ledger.append_run({"run_id": "new", "status": "ok"})
    assert "move the file away" not in str(refused.value)  # that would re-bill every paid run
    assert "token ledger" in str(refused.value)
    assert path.read_text() == "run_id,accuracy\nold,0.9\n"
    with pytest.raises(RuntimeError, match="RUN_COLUMNS"):
        ledger.load_runs()


def test_an_older_layout_is_read_and_migrated_with_a_backup(results_dir: Path) -> None:
    """A ledger written before columns were added keeps its rows: never moved away."""
    path = results_dir / "runs.csv"
    old = [c for c in RUN_COLUMNS if c not in ("eval_hash", "test_sha256", "mem_peak_gb")]
    lines = [",".join(old), ",".join("a" if c == "run_id" else "" for c in old)]
    paid = dict.fromkeys(old, "") | {"run_id": "paid", "status": "ok", "est_tokens": "2400000"}
    lines.append(",".join(paid[c] for c in old))
    path.write_text("\n".join(lines) + "\n")

    runs = ledger.load_runs()  # read as it is, the new columns empty
    assert list(runs.columns) == RUN_COLUMNS and list(runs["run_id"]) == ["a", "paid"]
    assert runs["eval_hash"].isna().all() and runs.loc[1, "est_tokens"] == 2_400_000
    assert spent_tokens(runs) == 2_400_000

    ledger.append_run({"run_id": "new", "status": "ok", "eval_hash": "e1"})
    assert path.read_text().splitlines()[0] == ",".join(RUN_COLUMNS)
    backups = list(results_dir.glob("runs.csv.bak-*"))
    assert len(backups) == 1 and backups[0].read_text() == "\n".join(lines) + "\n"
    runs = ledger.load_runs()
    assert list(runs["run_id"]) == ["a", "paid", "new"] and runs["eval_hash"].iloc[2] == "e1"
    assert spent_tokens(runs) == 2_400_000


def test_a_cut_off_last_line_is_ignored_then_moved_aside(
    results_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = results_dir / "runs.csv"
    ledger.append_run({"run_id": "paid", "status": "ok", "est_tokens": 2_400_000})
    whole = path.read_text()
    path.write_text(whole + "half,2026-12-0")  # a power loss during the next write

    assert list(ledger.load_runs()["run_id"]) == ["paid"]  # the partial line is left out
    assert "cut off" in capsys.readouterr().err
    ledger.append_run({"run_id": "next", "status": "ok"})
    assert list(ledger.load_runs()["run_id"]) == ["paid", "next"]  # never glued together
    (torn,) = results_dir.glob("runs.csv.torn-*")
    assert torn.read_text() == "half,2026-12-0"

    path.write_text("run_id,timest")  # even the first write was cut off
    assert ledger.load_runs().empty
    ledger.append_run({"run_id": "fresh", "status": "ok"})
    assert list(ledger.load_runs()["run_id"]) == ["fresh"]


def test_a_broken_line_is_reported_with_advice_not_to_delete_rows(results_dir: Path) -> None:
    ledger.append_run({"run_id": "a", "status": "ok"})
    with (results_dir / "runs.csv").open("a") as handle:
        handle.write("x," * (len(RUN_COLUMNS) + 3) + "\n")
    with pytest.raises(RuntimeError, match="keep every other row"):
        ledger.load_runs()


def test_only_one_writer_holds_the_lock(results_dir: Path) -> None:
    with (
        ledger.writer_lock(),
        pytest.raises(RuntimeError, match="Another `advent run`"),
        ledger.writer_lock(),
    ):
        pass
    with ledger.writer_lock():  # released when the block ends
        pass


def test_append_rejects_unknown_columns(results_dir: Path) -> None:
    with pytest.raises(ValueError, match="accuracy"):
        ledger.append_run({"run_id": "a", "accuracy": 0.9})
    assert not (results_dir / "runs.csv").exists()


def rows(*specs: tuple[str, str, str, str]) -> pd.DataFrame:
    """Ledger rows from (run_id, status, run_hash, data_version), all of dataset "d"."""
    return pd.DataFrame(
        [
            {"run_id": r, "status": s, "run_hash": h, "data_version": v, "dataset": "d"}
            for r, s, h, v in specs
        ]
    )


def test_a_refused_rerun_never_hides_the_finished_run() -> None:
    runs = rows(("a", "ok", "h1", "v"), ("a", "skipped", "h1", "v"), ("b", "error", "h1", "v"))
    runs = pd.concat([runs, rows(("b", "skipped", "h1", "v"))], ignore_index=True)
    state = ledger.latest(runs).set_index("run_id")["status"]
    assert state.to_dict() == {"a": "ok", "b": "error"}


def test_the_last_attempt_wins_and_skips_for_other_settings_count() -> None:
    runs = rows(
        ("a", "ok", "h1", "v"),
        ("a", "error", "h1", "v"),  # a later attempt that failed: it stands for the run
        ("b", "ok", "h1", "v"),
        ("b", "skipped", "h2", "v"),  # refused under new settings: the old result is stale
        ("c", "started", "h1", "v"),  # the process ended during the run
    )
    state = ledger.latest(runs).set_index("run_id")
    assert state["status"].to_dict() == {"a": "error", "b": "skipped", "c": "started"}
    assert state.loc["b", "run_hash"] == "h2"


def test_only_each_datasets_current_version_counts() -> None:
    runs = rows(("a", "ok", "h1", "v1"), ("b", "ok", "h1", "v1"), ("a", "ok", "h2", "v2"))
    other = rows(("x", "ok", "h1", "w1")).assign(dataset="e")
    current = ledger.current(pd.concat([runs, other], ignore_index=True))
    assert list(zip(current["run_id"], current["data_version"], strict=True)) == [
        ("a", "v2"),  # b ran on the test set of v1 only: never compared with v2's runs
        ("x", "w1"),
    ]


def test_spent_tokens_counts_each_attempt_once() -> None:
    def attempt(run_id: str, status: str, stamp: str, est: int, actual: float = np.nan) -> dict:
        return {
            "run_id": run_id,
            "timestamp_utc": stamp,
            "status": status,
            "est_tokens": est,
            "actual_tokens": actual,
        }

    runs = pd.DataFrame(
        [
            attempt("a", "started", "t1", 100),
            attempt("a", "ok", "t1", 100, 90),  # the outcome replaces the write-ahead row
            attempt("b", "started", "t2", 200),  # killed: counted at its estimate
            attempt("c", "started", "t3", 300),
            attempt("c", "error", "t3", 300, 280),  # failed after its predictions were saved
            attempt("c", "ok", "t3", 300, 280),  # evaluated later: the same attempt, once
            attempt("d", "error", "t4", 400, 0),  # failed before any billed request
            attempt("e", "skipped", "t5", 500),
        ]
    )
    assert spent_tokens(runs) == 90 + 200 + 280 + 0
    # counted at their estimate, without a measurement: listed by `advent budget`
    assert list(unmeasured(runs)["run_id"]) == ["b"]
