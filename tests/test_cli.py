"""advent.cli: argument parsing, dispatch to the pipeline modules and exit codes."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from advent import cli, ledger, models_tabpfn, plots, report, run
from advent.data import dataset_dir, load_meta, synthetic
from advent.schema import README


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never load the project's .env: it holds the user's API key."""
    monkeypatch.setattr(cli, "load_dotenv", lambda *args, **kwargs: False)


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace run_experiment by a recorder of its arguments."""
    calls: dict[str, Any] = {}

    def run_experiment(config_path: Path, **kwargs: Any) -> pd.DataFrame:
        calls.update(config_path=config_path, **kwargs)
        return pd.DataFrame({"status": calls.get("statuses", [])})

    monkeypatch.setattr(run, "run_experiment", run_experiment)
    return calls


def test_run_parses_lists_sizes_and_flags(captured: dict[str, Any], synthetic_config: Path) -> None:
    argv = [
        "run",
        "--config",
        str(synthetic_config),
        "--tasks",
        "y_cls, y_reg",
        "--models",
        "prior",
    ]
    argv += ["--sizes", "1_000,FULL", "--strategies", "uniform,recent", "--dry-run", "--force"]
    assert cli.main([*argv, "--max-tokens", "5_000"]) == 0
    assert captured == {
        "config_path": synthetic_config,
        "tasks": ["y_cls", "y_reg"],
        "models": ["prior"],
        "sizes": [1000, "full"],
        "strategies": ["uniform", "recent"],
        "dry_run": True,
        "force": True,
        "max_tokens": 5000,
    }


def test_failed_runs_exit_3(
    captured: dict[str, Any], synthetic_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    captured["statuses"] = ["ok", "skipped", "error", "error"]
    assert cli.main(["run", "--config", str(synthetic_config)]) == cli.RUNS_FAILED == 3
    assert "advent: 2 runs failed" in capsys.readouterr().err
    captured["statuses"] = ["ok", "skipped"]
    assert cli.main(["run", "--config", str(synthetic_config)]) == 0


def test_run_defaults(captured: dict[str, Any], synthetic_config: Path) -> None:
    assert cli.main(["run", "--config", str(synthetic_config)]) == 0
    assert captured == {
        "config_path": synthetic_config,
        "tasks": None,
        "models": None,
        "sizes": None,
        "strategies": None,
        "dry_run": False,
        "force": False,
        "max_tokens": None,
    }


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["bogus"],
        ["run"],
        ["run", "--config", "no/such/config.yaml"],
        ["run", "--config", "{config}", "--sizes", "10k"],
        ["run", "--config", "{config}", "--sizes", "0"],
        ["run", "--config", "{config}", "--tasks", " , "],
        ["run", "--config", "{config}", "--max-tokens", "-1"],
        ["run", "--config", "{config}", "--unknown-flag"],
    ],
)
def test_usage_errors_exit_2(
    argv: list[str], synthetic_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([arg.replace("{config}", str(synthetic_config)) for arg in argv]) == 2
    assert "usage: advent" in capsys.readouterr().err


def test_help_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert all(command in out for command in ("data", "run", "plots", "report", "budget"))


def test_invalid_config_and_unknown_names_exit_2(
    tmp_path: Path, synthetic_config: Path, results_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("name: x\n")
    assert cli.main(["run", "--config", str(broken)]) == 2
    assert "missing top-level keys" in capsys.readouterr().err
    broken.write_text("name: x\nexperiment: [unclosed\n")
    assert cli.main(["run", "--config", str(broken), "--dry-run"]) == 2
    assert "not valid YAML" in capsys.readouterr().err
    cfg = yaml.safe_load(synthetic_config.read_text())
    cfg["budget"]["max_tokens_total"] = "38e6"  # YAML 1.1 reads this as a string
    broken.write_text(yaml.safe_dump(cfg))
    assert cli.main(["run", "--config", str(broken), "--dry-run"]) == 2
    assert "write 38_000_000, not 38e6" in capsys.readouterr().err
    assert cli.main(["run", "--config", str(synthetic_config), "--models", "nope"]) == 2
    assert "unknown models ['nope']" in capsys.readouterr().err


def test_unknown_data_source_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = {
        "name": "nosuch",
        "dataset": {"source": "kaggle"},
        "tasks": [{"name": "t", "type": "classification", "target": "y"}],
        "experiment": {"sizes": {100: 1}, "models": {"prior": {}}},
    }
    path = tmp_path / "nosuch.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert cli.main(["data", "--config", str(path), "--no-download"]) == 2
    assert capsys.readouterr().err.startswith("advent: error: Unknown data source 'kaggle'")


def test_unprepared_dataset_is_a_one_line_error(
    tmp_path: Path, synthetic_config: Path, results_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = yaml.safe_load(synthetic_config.read_text())
    cfg["name"] = "never_prepared"
    path = tmp_path / "never.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert cli.main(["run", "--config", str(path)]) == 1
    err = capsys.readouterr().err
    assert err == (
        "advent: error: Dataset 'never_prepared' is not prepared yet. "
        f"Run: uv run advent data --config {path}\n"
    )


def test_data_prepares_once_per_parameters_and_code_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = {
        "name": "cli_synth",
        "dataset": {"source": "synthetic", "n_train_pool": 800, "n_test": 200, "n_groups": 40},
        "tasks": [{"name": "y_cls", "type": "classification", "target": "y_cls"}],
        "experiment": {"sizes": {100: 1}, "models": {"prior": {}}},
    }
    path = tmp_path / "cli_synth.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert cli.main(["data", "--config", str(path), "--no-download"]) == 0
    assert (dataset_dir("cli_synth") / "meta.json").exists()
    assert "[data] cli_synth: 800 train-pool rows, 200 test rows" in capsys.readouterr().out
    assert cli.main(["data", "--config", str(path)]) == 0
    assert "already prepared" in capsys.readouterr().out
    monkeypatch.setattr(synthetic, "PREP_VERSION", synthetic.PREP_VERSION + 1)
    assert cli.main(["data", "--config", str(path)]) == 0
    assert "of the preparation code, now 2; rebuilding" in capsys.readouterr().out
    assert load_meta("cli_synth").prep_version == 2


def test_plots_for_all_runs_or_a_config(
    monkeypatch: pytest.MonkeyPatch, synthetic_config: Path, results_dir: Path
) -> None:
    received: list[pd.DataFrame | None] = []
    monkeypatch.setattr(plots, "make_all", lambda runs=None: received.append(runs) or [])
    for dataset in ("synth", "other"):
        ledger.append_run({"run_id": f"{dataset}__a", "dataset": dataset, "status": "ok"})

    assert cli.main(["plots"]) == 0
    assert received[-1] is None  # make_all reads every dataset in runs.csv itself
    assert cli.main(["plots", "--config", str(synthetic_config)]) == 0
    assert list(received[-1]["dataset"]) == ["synth"]


def test_report_writes_the_given_readme(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    received: list[Path] = []
    monkeypatch.setattr(report, "write_report", lambda path: received.append(path) or path)
    assert cli.main(["report", "--readme", str(tmp_path / "README.md")]) == 0
    assert cli.main(["report"]) == 0
    assert cli.main(["report", "--no-readme"]) == 0  # make smoke / make quick
    assert received == [tmp_path / "README.md", README, None]
    assert cli.main(["report", "--no-readme", "--readme", str(tmp_path / "README.md")]) == 2


def test_budget_prints_spent_and_remaining(
    synthetic_config: Path, results_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        {"model": "tabpfn4", "status": "ok", "est_tokens": 300_000, "actual_tokens": 250_000},
        {"model": "tabpfn4", "status": "error", "est_tokens": 100_000},
        {"model": "tabpfn35", "status": "skipped", "est_tokens": 900_000},
        {"model": "lightgbm", "status": "ok", "est_tokens": 0},
    ]
    for i, row in enumerate(rows):
        ledger.append_run({"run_id": f"r{i}", **row})
    assert cli.main(["budget", "--config", str(synthetic_config)]) == 0
    out = capsys.readouterr().out
    assert "  tabpfn4                350,000\n  total                  350,000\n" in out
    assert "tabpfn35" not in out and "lightgbm" not in out
    assert f"{synthetic_config}: budget 2,000,000, remaining 1,650,000" in out


def test_budget_lists_unmeasured_attempts_and_the_accounts_own_usage(
    synthetic_config: Path,
    results_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stamp = "2026-12-02T10:00:00.000+00:00"
    rows = [
        {"model": "tabpfn4", "status": "ok", "est_tokens": 300_000, "actual_tokens": 250_000},
        {"model": "tabpfn4", "status": "started", "est_tokens": 2_400_000},  # killed
    ]
    for i, row in enumerate(rows):
        ledger.append_run({"run_id": f"r{i}", "timestamp_utc": stamp, **row})
    usage = {"monthly_tokens_used": 2_650_000, "monthly_token_limit": 40_000_000}
    monkeypatch.setattr(models_tabpfn, "account_usage", lambda: usage)
    monkeypatch.setenv("PRIOR_LABS_API_KEY", "fake-key-for-tests")  # a free read, faked here
    assert cli.main(["budget"]) == 0
    out = capsys.readouterr().out
    assert "  total                2,650,000\n" in out
    assert "Counted at their estimate, without a measurement (2,400,000 tokens;" in out
    assert f"  r1  started  2,400,000  ({stamp})" in out
    assert "Account usage this month (Prior Labs): 2,650,000 of 40,000,000 tokens" in out

    monkeypatch.delenv("PRIOR_LABS_API_KEY")  # without a key the account is never asked
    monkeypatch.setattr(models_tabpfn, "account_usage", lambda: pytest.fail("asked"))
    assert cli.main(["budget"]) == 0
    assert "Account usage" not in capsys.readouterr().out


def test_runtime_errors_exit_1_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(runs: pd.DataFrame | None = None) -> list[Path]:
        raise RuntimeError("figures failed")

    monkeypatch.setattr(plots, "make_all", broken)
    assert cli.main(["plots"]) == 1
    assert capsys.readouterr().err == "advent: error: figures failed\n"


def test_interrupt_exits_130(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(runs: pd.DataFrame | None = None) -> list[Path]:
        raise KeyboardInterrupt

    monkeypatch.setattr(plots, "make_all", interrupted)
    assert cli.main(["plots"]) == 130
