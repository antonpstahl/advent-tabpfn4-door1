"""Shared test setup: isolated data and results directories, no API access, a synthetic dataset."""

import atexit
import os
import shutil
import sys
import tempfile

# Before any advent import: advent.schema reads these once, so no test touches data/ or results/.
if "advent" in sys.modules:
    raise RuntimeError("advent was imported before tests/conftest.py could redirect its paths")
_SANDBOX = tempfile.mkdtemp(prefix="advent-tests-")
atexit.register(shutil.rmtree, _SANDBOX, ignore_errors=True)
os.environ["ADVENT_DATA_DIR"] = os.path.join(_SANDBOX, "data")
os.environ["ADVENT_RESULTS_DIR"] = os.path.join(_SANDBOX, "results")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import yaml  # noqa: E402

from advent import models_tabpfn  # noqa: E402

SYNTHETIC_CONFIG = {
    "name": "synth",
    "dataset": {
        "source": "synthetic",
        "n_train_pool": 6000,
        "n_test": 1500,
        "n_groups": 300,
        "positive_rate": 0.05,
        "n_numeric": 4,
        "n_categorical": 2,
        "seed": 0,
    },
    "tasks": [
        {"name": "y_cls", "type": "classification", "target": "y_cls"},
        {"name": "y_reg", "type": "regression", "target": "y_reg"},
    ],
    "experiment": {
        "sizes": {500: 2, 2000: 1, "full": 1},
        "strategies": ["uniform", "case_control", "recent", "spread"],
        "strategy_sizes": {"case_control": [500], "recent": [500], "spread": [500]},
        "bootstrap": {"n_boot": 20, "alpha": 0.1},
        "models": {
            "prior": {},
            "lightgbm": {},
            "tabpfn4": {"max_n": 2000, "max_seeds": 1},
        },
    },
    "budget": {"max_tokens_per_run": 1_000_000, "max_tokens_total": 2_000_000},
}


@pytest.fixture(autouse=True)
def _offline(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an API key nothing can reach the Prior Labs API or spend tokens."""
    if request.node.get_closest_marker("network") is None:
        for name in (*models_tabpfn.KEY_ENVS, models_tabpfn.ALLOW_ENV):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def synthetic_config(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Path of a small experiment config (SYNTHETIC_CONFIG) whose dataset is prepared."""
    from advent.config import load_config
    from advent.data import prepare_dataset

    path = tmp_path_factory.mktemp("configs") / "synth.yaml"
    path.write_text(yaml.safe_dump(SYNTHETIC_CONFIG, sort_keys=False))
    prepare_dataset(load_config(path), download=False)
    return path


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh, empty results directory for runs.csv, predictions, bootstrap replicates and
    pending records of one test."""
    from advent import ledger, run

    monkeypatch.setattr(ledger, "RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(run, "PREDICTIONS_DIR", tmp_path / "predictions")
    monkeypatch.setattr(run, "BOOTSTRAP_DIR", tmp_path / "bootstrap")
    monkeypatch.setattr(run, "PENDING_DIR", tmp_path / "pending")
    return tmp_path
