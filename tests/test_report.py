"""Markdown tables, setup section and README block from a synthetic runs.csv in tmp_path."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advent import ledger, plots, report
from advent.schema import MAIN_METRIC, README_MARKERS, RUN_COLUMNS, RunSpec

START, END = README_MARKERS
README_TEXT = (
    f"# Title\n\nIntro stays.\n\n## Results\n\n{START}\n_No runs yet._\n{END}\n\n## Tail\n"
)


def run_row(task, model, n_train, seed, metric, *, strategy="uniform", **fields) -> dict:
    """One runs.csv row of dataset "drives"; fields override any column."""
    task_type, target = {
        "fails": ("classification", "failure"),
        "delay": ("regression", "arr_delay_min"),
    }[task]
    spec = RunSpec("drives", "drives", task, task_type, target, model, strategy, n_train, seed)
    return dict.fromkeys(RUN_COLUMNS, np.nan) | {
        "run_id": spec.run_id,
        "git_commit": "abc1234",
        "dataset": "drives",
        "task": task,
        "task_type": task_type,
        "target": target,
        "model": model,
        "model_version": f"{model} 1.0",
        "backend": "api" if model.startswith("tabpfn") else "local",
        "strategy": strategy,
        "n_train": n_train,
        "seed": seed,
        "n_test": 5_000,
        "n_features": 12,
        "pool_prevalence": 0.0123 if task_type == "classification" else np.nan,
        "metric_main_name": MAIN_METRIC[task_type],
        "metric_main": metric,
        "est_tokens": 0,
        "hardware_cpu": "Apple M4 Pro (14 cores)",
        "hardware_gpu": "Apple M4 Pro GPU (MPS)",
        "hardware_ram_gb": 24.0,
        "hardware_os": "macOS-27.2-arm64",
        "python_version": "3.12.13",
        "package_versions": '{"numpy": "2.5.5", "lightgbm": "4.6.0"}',
        "status": "ok",
        **fields,
    }


def seconds(fit_and_predict: float) -> dict[str, float]:
    """Timing fields; total_seconds also counts sampling, which the cost tables leave out."""
    return {
        "fit_seconds": fit_and_predict - 0.5,
        "predict_seconds": 0.5,
        "total_seconds": fit_and_predict + 1.0,
    }


def synthetic_runs() -> list[dict]:
    rows = [
        run_row("fails", "lightgbm", 1_000, s, m, **seconds(t), n_pos_train=p)
        for s, (m, t, p) in enumerate([(0.30, 1.0, 10), (0.31, 2.0, 12), (0.32, 3.0, 14)])
    ]
    rows += [
        run_row(
            "fails", "tabpfn4", 1_000, s, m, actual_tokens=12_000, est_tokens=12_000, n_pos_train=12
        )
        for s, m in enumerate([0.33, 0.34, 0.35])
    ]
    rows += [
        run_row(
            "fails",
            "lightgbm",
            10_000,
            0,
            0.40,
            metric_main_ci_low=0.38,
            metric_main_ci_high=0.42,
            **seconds(20.0),
            n_pos_train=100,
        ),
        run_row(
            "fails",
            "tabpfn4",
            10_000,
            0,
            0.45,
            metric_main_ci_low=0.43,
            metric_main_ci_high=0.47,
            est_tokens=2_400_000,
            n_pos_train=100,
        ),
        run_row(
            "fails",
            "tabpfn4",
            1_000,
            0,
            0.36,
            strategy="case_control",
            metric_main_ci_low=0.35,
            metric_main_ci_high=0.37,
            n_pos_train=500,
        ),
        run_row(
            "fails",
            "tabpfn35",
            10_000,
            0,
            np.nan,
            status="error",
            est_tokens=50_000,
            error="MemoryError | out of memory\nTraceback (most recent call last): ...",
        ),
        run_row("fails", "lightgbm", 10_000, 1, np.nan, status="skipped", error="budget refused"),
        run_row("delay", "lightgbm", 1_000, 0, 40.0, git_commit="def5678-dirty"),
        run_row("delay", "lightgbm", 1_000, 1, 42.0, git_commit="def5678-dirty"),
        run_row("delay", "prior", 1_000, 0, 50.0),
        run_row("delay", "prior", 1_000, 1, 50.0),
    ]
    return rows


@pytest.fixture
def results(tmp_path, monkeypatch) -> pd.DataFrame:
    """runs.csv, figures and summary.md under tmp_path/results; never the real ones."""
    monkeypatch.setattr(ledger, "RUNS_CSV", tmp_path / "results" / "runs.csv")
    monkeypatch.setattr(plots, "FIGURES_DIR", tmp_path / "results" / "figures")
    monkeypatch.setattr(report, "SUMMARY_MD", tmp_path / "results" / "summary.md")
    for row in synthetic_runs():
        ledger.append_run(row)  # the runner's own writer and reader: the real file format
    return ledger.load_runs()


@pytest.fixture
def readme(tmp_path):
    path = tmp_path / "README.md"
    path.write_text(README_TEXT)
    return path


def test_summary_table_reports_seeds_cis_cost_and_positives(results):
    table = report.summary_table(results, "drives", "fails").splitlines()

    assert "| Model | 1k | 10k |" in table
    assert "| TabPFN-4 | **0.340 ± 0.010** | **0.450 [0.430, 0.470]** |" in table
    assert "| LightGBM | 0.310 ± 0.010 | 0.400 [0.380, 0.420] |" in table
    assert "| _positives in training_ | 12 | 100 |" in table
    assert "| TabPFN-4 | 12k tokens · n=3 | ≈2.4M tokens · n=1 |" in table  # ≈: estimate only
    assert "| LightGBM | 2 s · n=3 | 20 s · n=1 |" in table  # median of 1, 2 and 3 s
    assert "| TabPFN-3.5 |" not in "\n".join(table)  # its only run failed


def test_summary_table_lists_sampling_strategies_separately(results):
    table = report.summary_table(results, "drives", "fails")
    strategies = table.split("**Sampling strategies**")[1].splitlines()
    assert "| Model | Sampling | 1k |" in strategies
    assert "| TabPFN-4 | uniform random | 0.340 ± 0.010 |" in strategies
    # the highest mean, but its CI [0.35, 0.37] touches uniform TabPFN-4's seed range: no bold
    assert "| TabPFN-4 | all positives + random negatives | 0.360 [0.350, 0.370] |" in strategies


def test_summary_table_for_regression(results):
    table = report.summary_table(results, "drives", "delay")
    assert "**RMSE, minutes** on the fixed test set, lower is better" in table
    assert "| LightGBM | **41.0 ± 1.4** |" in table.splitlines()
    assert "| Constant baseline | 50.0 ± 0.0 |" in table.splitlines()
    assert "positives" not in table
    assert "Sampling strategies" not in table
    assert report.summary_table(results, "drives", "unknown") == "_No completed runs yet._\n"


def test_setup_section_describes_data_hardware_software_and_measurement(results):
    setup = report.setup_section(results)

    assert "15 runs: 13 completed, 1 failed, 1 skipped" in setup
    assert "| drives | fails (classification) | 5,000 | 12 | 1.23% |" in setup
    assert "1k (1–3) · 10k (1)" in setup  # case-control ran one seed, uniform three
    assert "Apple M4 Pro (14 cores), GPU: Apple M4 Pro GPU (MPS), 24 GB RAM" in setup
    assert "TabPFN-4 ran on Prior Labs' servers through the API" in setup
    assert "Packages: lightgbm 4.6.0 · numpy 2.5.5" in setup
    assert "`abc1234` (11 runs), `def5678-dirty` (2 runs)" in setup
    assert "uncommitted changes" in setup
    assert "time.perf_counter()" in setup
    assert "excluding data loading" in setup
    # 3 x 12,000 measured + 2,400,000 estimated + 50,000 of the failed run (may be charged)
    assert "2,486,000 tokens" in setup
    assert report.setup_section(pd.DataFrame(columns=RUN_COLUMNS)).endswith("_No runs yet._\n")


def test_write_report_writes_summary_and_replaces_only_the_readme_block(results, readme):
    curve = plots.figure_path("drives", "fails", "learning_curve")
    curve.parent.mkdir(parents=True)
    curve.write_bytes(b"png")

    path = report.write_report(readme)

    assert path == report.SUMMARY_MD
    summary = path.read_text()
    assert "## drives · fails" in summary
    assert "(figures/drives/fails/learning_curve.png)" in summary
    assert "pareto.png" not in summary  # not drawn, so not linked
    assert "MemoryError \\| out of memory" in summary  # first line of the error, pipe escaped
    assert "Traceback" not in summary
    assert "## Experimental setup" in summary

    text = readme.read_text()
    head, rest = text.split(START)
    block, tail = rest.split(END)
    assert head == README_TEXT.split(START)[0]
    assert tail == README_TEXT.split(END)[1]
    assert "### drives · fails" in block
    assert "(results/figures/drives/fails/learning_curve.png)" in block
    assert "| TabPFN-4 | **0.340 ± 0.010** | **0.450 [0.430, 0.470]** |" in block
    assert "[results/summary.md](results/summary.md)" in block

    report.write_report(readme)  # unchanged runs: unchanged files
    assert readme.read_text() == text
    assert path.read_text() == summary


def test_write_report_without_readme_writes_only_the_summary(results, readme):
    path = report.write_report(None)  # make smoke / make quick: the README stays as it is
    assert "## drives · fails" in path.read_text()
    assert readme.read_text() == README_TEXT


def test_write_report_needs_the_readme_markers(results, readme):
    readme.write_text("# No markers here\n")
    with pytest.raises(ValueError, match="RESULTS:START"):
        report.write_report(readme)
    assert readme.read_text() == "# No markers here\n"
    assert not report.SUMMARY_MD.exists()  # nothing is written when the README is wrong


def test_write_report_without_runs(results, readme):
    ledger.RUNS_CSV.unlink()
    report.write_report(readme)
    assert f"{START}\n_No runs yet._\n{END}" in readme.read_text()
    assert "_No runs yet._" in report.SUMMARY_MD.read_text()


def test_bold_needs_a_clear_winner_and_single_run_cis_are_labelled(results):
    close = run_row("fails", "lightgbm", 10_000, 0, 0.44, metric_main_ci_low=0.40)
    close |= {"metric_main_ci_high": 0.48, "run_id": "drives__fails__lightgbm__uniform__n10000__s0"}
    ledger.append_run(close)  # a later attempt of the same run: overlaps TabPFN-4's CI
    table = report.summary_table(ledger.load_runs(), "drives", "fails").splitlines()
    assert "| TabPFN-4 | **0.340 ± 0.010** | 0.450 [0.430, 0.470] |" in table
    assert "| LightGBM | 0.310 ± 0.010 | 0.440 [0.400, 0.480] |" in table
    assert "bootstrap CI over the test set only (seed-to-seed variation not included)" in table[0]


def test_summary_lists_capped_boosting_and_hides_older_dataset_versions(results, readme):
    capped = run_row("delay", "lightgbm", 10_000, 0, 39.0, model_info='{"capped": true}')
    stopped = run_row("delay", "lightgbm", 1_000, 2, 41.0, model_info='{"capped": false}')
    for row in (capped, stopped):
        ledger.append_run(row)
    report.write_report(readme)
    summary = report.SUMMARY_MD.read_text()
    assert (
        "**Boosting stopped at its round limit**, with the validation loss still improving, so "
        "more rounds might have helped: LightGBM at 10k (1 of 1 runs)." in summary
    )

    newer = run_row("delay", "lightgbm", 1_000, 0, 38.0, data_version="v2")
    ledger.append_run(newer)  # the dataset was prepared again: only its runs count now
    runs = ledger.load_runs()
    assert "| LightGBM | 38.0 |" in report.summary_table(runs, "drives", "delay").splitlines()
    assert "16 runs on an earlier version of their dataset are not shown" in (
        report.setup_section(runs)
    )
