"""advent.config: validation, defaults and clear errors for every field the runner relies on."""

import copy
from pathlib import Path
from typing import Any

import pytest

from advent.config import ConfigError, load_config, validate_config

BASE: dict[str, Any] = {
    "name": "toy",
    "dataset": {"source": "synthetic"},
    "tasks": [{"name": "cls", "type": "classification", "target": "y_cls"}],
    "experiment": {
        "sizes": {10_000: 3, 100_000: 1, "full": 1},
        "strategies": ["uniform", "case_control"],
        "models": {"lightgbm": {}, "tabpfn4": {"max_n": 100_000}},
    },
    "budget": {"max_tokens_per_run": None, "max_tokens_total": 38_000_000},
}


def config(**changes: Any) -> dict[str, Any]:
    """A validated copy of BASE; changes are dotted paths, e.g. {"experiment.max_pos_frac": 1}."""
    cfg = copy.deepcopy(BASE)
    for path, value in changes.items():
        *parents, key = path.split(".")
        target = cfg
        for parent in parents:
            target = target[parent]
        target[key] = value
    return validate_config(cfg)


def test_defaults() -> None:
    exp = config()["experiment"]
    assert exp["bootstrap"] == {"n_boot": 1000, "alpha": 0.05}
    assert exp["max_pos_frac"] == 0.5 and exp["strategy_sizes"] == {}
    assert exp["models"]["lightgbm"] == {"params": {}}
    assert config(**{"experiment.bootstrap": {"n_boot": 200}})["experiment"]["bootstrap"] == {
        "n_boot": 200,
        "alpha": 0.05,
    }


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("experiment.bootstrap", {"n_boot": 1000, "alpha": 5}, "alpha must lie in"),
        ("experiment.bootstrap", {"n_boot": 0}, "n_boot must be a positive integer"),
        ("experiment.bootstrap", {"n_boot": "1000"}, "n_boot must be a positive integer"),
        ("experiment.bootstrap", {"resamples": 10}, "unknown keys in experiment.bootstrap"),
        ("experiment.max_pos_frac", 0, "max_pos_frac must lie in"),
        ("experiment.max_pos_frac", 1.5, "max_pos_frac must lie in"),
        ("experiment.max_pos_frac", True, "max_pos_frac must lie in"),
        ("experiment.sizes", {10_000: True}, "must be a positive integer"),
        ("experiment.sizes", {"1e7": 1}, "invalid size"),
        ("experiment.strategy_sizes", {"case_control": [50_000]}, "experiment.sizes lacks"),
        ("experiment.strategy_sizes", {"recent": [10_000]}, "not in its strategies"),
        ("experiment.seeds", 3, "unknown keys in experiment"),
        ("budget.max_tokens_total", "38e6", "write 38_000_000, not 38e6"),
        ("budget.max_tokens_total", 38_000_000.0, "whole number of tokens"),
        ("budget.max_tokens_per_run", -1, "whole number of tokens"),
        ("budget.max_tokens", 1, "unknown keys in budget"),
    ],
)
def test_invalid_experiment_and_budget_fields(path: str, value: Any, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        config(**{path: value})


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_n": "1e7"}, "max_n must be a positive integer"),
        ({"max_seeds": 0}, "max_seeds must be a positive integer"),
        ({"max_seed": 1}, "unknown keys in model 'tabpfn4'"),
        ({"sizes": [50_000]}, "experiment.sizes lacks"),
        ({"sizes": {10_000: 0}}, "seeds for size 10000 must be a positive integer"),
        ({"strategies": ["recent"]}, "unknown strategies"),
        ({"strategies": ["uniform"], "strategy_sizes": {"case_control": [10_000]}}, "not in its"),
        ({"params": {"thinking_mode": True}}, "advent.budget cannot price them"),
        ({"params": {"fit_mode": "fit_with_cache"}}, "advent.budget cannot price them"),
        ({"params": ["n_estimators"]}, "params must be a mapping"),
    ],
)
def test_invalid_model_options(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        config(**{"experiment.models": {"tabpfn4": options}})


def test_model_sizes_become_a_mapping_of_seeds() -> None:
    models = {
        "listed": {"sizes": [10_000, "FULL"]},
        "own": {"sizes": {"10_000": 2, "full": 1}, "strategy_sizes": {"case_control": [10_000]}},
        "tabpfn4": {"params": {"n_estimators": 1}},  # priced by advent.budget: allowed
    }
    opts = config(**{"experiment.models": models})["experiment"]["models"]
    assert opts["listed"]["sizes"] == {10_000: 3, "full": 1}  # the experiment's seeds
    assert opts["own"]["sizes"] == {10_000: 2, "full": 1}
    assert opts["own"]["strategy_sizes"] == {"case_control": [10_000]}


def test_yaml_errors_are_config_errors(tmp_path: Path) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("name: x\nexperiment: [unclosed\n")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(broken)
