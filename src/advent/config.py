"""Experiment configuration files (YAML): loading and validation.

Schema (configs/*.yaml are complete examples):

    name: flights                  # dataset name -> data/processed/<name>
    dataset:                       # passed verbatim to advent.data.<source>.download/prepare
      source: bts                  # bts | backblaze | synthetic
      ...                          # source-specific parameters (see that module's docstring)
    tasks:                         # prediction tasks on this dataset
      - {name: arr_delay, type: regression, target: arr_delay_min}
      - {name: cancelled, type: classification, target: cancelled}
    experiment:
      sizes:                       # n_train -> number of seeds; "full" = the whole task pool
        10000: 5
        100000: 5
        1000000: 2
        full: 1
      strategies: [uniform]        # see advent.sampling.STRATEGIES; default [uniform]
      strategy_sizes:              # optional: run non-uniform strategies only at these sizes
        case_control: [100000, 1000000]
      max_pos_frac: 0.5            # case_control: maximum share of positives, in (0, 1]
      bootstrap: {n_boot: 1000, alpha: 0.05}   # the defaults; a change scores the saved
                                   # predictions again (advent.run eval_hash), never re-runs
      models:                      # model name -> options (all optional)
        prior: {}
        lightgbm: {params: {}}
        tabpfn4:
          params: {}               # passed to the model; TabPFN models take TABPFN_PARAMS only
                                   # (tabpfn4_<variant>, e.g. tabpfn4_1est with n_estimators 1,
                                   # is a second series of the same model with its own runs)
          max_n: 10000000          # skip larger sizes
          max_seeds: 1             # cap the number of seeds per size
          sizes: {10000: 3, full: 1}   # only these sizes, with this model's own seeds; a list
                                   # [10000, full] keeps the seeds of experiment.sizes
          strategies: [uniform, case_control]   # only these strategies (default: all)
          strategy_sizes:          # replaces experiment.strategy_sizes for this model
            case_control: [100000]
    budget:                        # Prior Labs API tokens (metered models only)
      max_tokens_per_run: 2600000  # whole numbers or null (no limit): 38_000_000, never 38e6;
                                   # a fresh quote above it is refused before anything is bought
      max_tokens_total: 35000000

Size keys in strategy_sizes and in a model's sizes must be keys of experiment.sizes. Unknown keys
in experiment, in a model's options, in bootstrap and in budget are errors, because a typo such
as `max_seed` would otherwise be ignored silently.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .schema import TASK_TYPES

FULL = "full"
# Mirrors advent.sampling.STRATEGIES (kept here so loading a config needs no numpy import).
STRATEGY_NAMES = ("uniform", "case_control", "recent", "spread")
# What models named tabpfn* accept: exactly the parameters advent.budget prices. Others, such as
# thinking mode or fit_mode, change what a request costs or how the test set is split.
TABPFN_PARAMS = ("model_version", "n_estimators", "backend")
EXPERIMENT_KEYS = ("sizes", "strategies", "strategy_sizes", "max_pos_frac", "bootstrap", "models")
MODEL_KEYS = ("params", "max_n", "max_seeds", "sizes", "strategies", "strategy_sizes")
BOOTSTRAP_DEFAULTS = {"n_boot": 1000, "alpha": 0.05}
BUDGET_KEYS = ("max_tokens_per_run", "max_tokens_total")


class ConfigError(ValueError):
    """Raised for invalid experiment configs."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Read and validate a YAML config; adds `config_name` (the file stem) and defaults."""
    path = Path(path)
    try:
        cfg = yaml.safe_load(path.read_text())
    except yaml.YAMLError as err:
        raise ConfigError(f"{path}: not valid YAML: {err}") from None
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    cfg.setdefault("config_name", path.stem)
    return validate_config(cfg, origin=str(path))


def size_key(key: Any, origin: str = "<config>") -> int | str:
    """Normalise a size key: positive int (underscores allowed) or the string "full"."""
    if isinstance(key, str) and key.strip().lower() == FULL:
        return FULL
    try:
        n = int(str(key).replace("_", ""))
    except ValueError as err:
        raise ConfigError(f"{origin}: invalid size {key!r} (use an integer or 'full')") from err
    if n < 1:
        raise ConfigError(f"{origin}: sizes must be positive, got {n}")
    return n


def validate_config(cfg: dict[str, Any], origin: str = "<config>") -> dict[str, Any]:
    """Validate in place, normalise size keys and fill defaults; returns cfg."""
    missing = [k for k in ("name", "dataset", "tasks", "experiment") if k not in cfg]
    if missing:
        raise ConfigError(f"{origin}: missing top-level keys {missing}")
    if not isinstance(cfg["dataset"], dict) or "source" not in cfg["dataset"]:
        raise ConfigError(f"{origin}: dataset.source is required")
    _validate_tasks(cfg["tasks"], origin)

    exp = _mapping(cfg["experiment"], "experiment", origin)
    _known_keys(exp, EXPERIMENT_KEYS, "experiment", origin)
    sizes = _mapping(exp.get("sizes"), "experiment.sizes (n_train -> number of seeds)", origin)
    if not sizes:
        raise ConfigError(f"{origin}: experiment.sizes must map n_train -> number of seeds")
    exp["sizes"] = {
        size_key(key, origin): _positive_int(seeds, f"seeds for size {key!r}", origin)
        for key, seeds in sizes.items()
    }
    strategies = exp.setdefault("strategies", ["uniform"])
    _known_strategies(strategies, STRATEGY_NAMES, "experiment.strategies", origin)
    exp["strategy_sizes"] = _strategy_sizes(
        exp.get("strategy_sizes"), strategies, exp["sizes"], "experiment", origin
    )
    max_pos_frac = exp.setdefault("max_pos_frac", 0.5)
    if not (_is_number(max_pos_frac) and 0 < max_pos_frac <= 1):
        raise ConfigError(f"{origin}: max_pos_frac must lie in (0, 1], got {max_pos_frac!r}")
    exp["bootstrap"] = _bootstrap(exp.get("bootstrap"), origin)

    models = exp.get("models")
    if not isinstance(models, dict) or not models:
        raise ConfigError(f"{origin}: experiment.models must be a non-empty mapping")
    for name in list(models):
        models[name] = _model_options(name, models[name], exp, origin)

    budget = _mapping(cfg.get("budget") or {}, "budget", origin)
    _known_keys(budget, BUDGET_KEYS, "budget", origin)
    for key in BUDGET_KEYS:
        value = budget.get(key)
        if value is not None and not (_is_int(value) and value >= 0):
            raise ConfigError(
                f"{origin}: budget.{key} must be a whole number of tokens or null, got {value!r} "
                "(write 38_000_000, not 38e6)"
            )
    cfg["budget"] = budget
    return cfg


def _validate_tasks(tasks: Any, origin: str) -> None:
    if not isinstance(tasks, list) or not tasks:
        raise ConfigError(f"{origin}: tasks must be a non-empty list")
    names: set[str] = set()
    for task in tasks:
        if not isinstance(task, dict):
            raise ConfigError(f"{origin}: task {task!r} must be a mapping")
        for key in ("name", "type", "target"):
            if key not in task:
                raise ConfigError(f"{origin}: task {task!r} lacks {key!r}")
        if task["type"] not in TASK_TYPES:
            raise ConfigError(f"{origin}: task {task['name']!r} has unknown type {task['type']!r}")
        if task["name"] in names:
            raise ConfigError(f"{origin}: duplicate task name {task['name']!r}")
        names.add(task["name"])


def _model_options(name: str, options: Any, exp: dict[str, Any], origin: str) -> dict[str, Any]:
    """A model's options, validated, with `sizes` normalised to {size key: seeds}."""
    label = f"model {name!r}"
    opts = dict(_mapping(options or {}, label, origin))
    _known_keys(opts, MODEL_KEYS, label, origin)
    params = _mapping(opts.setdefault("params", {}), f"{label}: params", origin)
    if name.startswith("tabpfn"):  # the names advent.models hands to advent.models_tabpfn
        unpriced = sorted(set(params) - set(TABPFN_PARAMS))
        if unpriced:
            raise ConfigError(
                f"{origin}: {label}: params {unpriced} are not supported: advent.budget cannot "
                f"price them (allowed: {list(TABPFN_PARAMS)})"
            )
    for key in ("max_n", "max_seeds"):
        if key in opts:
            _positive_int(opts[key], f"{label}: {key}", origin)
    if "sizes" in opts:
        sizes = opts["sizes"]
        if isinstance(sizes, dict):
            seeds = {
                size_key(key, origin): _positive_int(n, f"{label}: seeds for size {key!r}", origin)
                for key, n in sizes.items()
            }
        else:
            keys = _size_list(sizes, exp["sizes"], f"{label}: sizes", origin)
            seeds = {key: exp["sizes"][key] for key in keys}
        _size_list(list(seeds), exp["sizes"], f"{label}: sizes", origin)
        opts["sizes"] = seeds
    strategies = opts.get("strategies", exp["strategies"])
    _known_strategies(strategies, exp["strategies"], f"{label}: strategies", origin)
    if "strategy_sizes" in opts:
        opts["strategy_sizes"] = _strategy_sizes(
            opts["strategy_sizes"], strategies, exp["sizes"], label, origin
        )
    return opts


def _strategy_sizes(
    value: Any, strategies: list[str], sizes: dict[Any, int], where: str, origin: str
) -> dict[str, list[int | str]]:
    """strategy -> size keys, for strategies in `strategies` and sizes in experiment.sizes."""
    mapping = _mapping(value or {}, f"{where}: strategy_sizes", origin)
    for strategy in mapping:
        if strategy not in strategies:
            raise ConfigError(
                f"{origin}: {where}: strategy_sizes names {strategy!r}, not in its strategies"
            )
    return {
        strategy: _size_list(keys, sizes, f"{where}: strategy_sizes.{strategy}", origin)
        for strategy, keys in mapping.items()
    }


def _bootstrap(value: Any, origin: str) -> dict[str, Any]:
    boot = _mapping(value or {}, "experiment.bootstrap", origin)
    _known_keys(boot, tuple(BOOTSTRAP_DEFAULTS), "experiment.bootstrap", origin)
    boot = {**BOOTSTRAP_DEFAULTS, **boot}
    _positive_int(boot["n_boot"], "bootstrap.n_boot", origin)
    if not (_is_number(boot["alpha"]) and 0 < boot["alpha"] < 1):
        raise ConfigError(f"{origin}: bootstrap.alpha must lie in (0, 1), got {boot['alpha']!r}")
    return boot


def _size_list(keys: Any, sizes: dict[Any, int], what: str, origin: str) -> list[int | str]:
    if not isinstance(keys, list):
        raise ConfigError(f"{origin}: {what} must be a list of sizes, got {keys!r}")
    normalised = [size_key(key, origin) for key in keys]
    unknown = [key for key in normalised if key not in sizes]
    if unknown:
        raise ConfigError(f"{origin}: {what} names sizes {unknown} that experiment.sizes lacks")
    return normalised


def _known_strategies(names: Any, known: Any, what: str, origin: str) -> None:
    if not isinstance(names, list):
        raise ConfigError(f"{origin}: {what} must be a list, got {names!r}")
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ConfigError(f"{origin}: {what}: unknown strategies {unknown}; known: {list(known)}")


def _mapping(value: Any, what: str, origin: str) -> dict[Any, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{origin}: {what} must be a mapping, got {value!r}")
    return value


def _known_keys(mapping: dict[Any, Any], allowed: tuple[str, ...], what: str, origin: str) -> None:
    unknown = sorted(map(str, set(mapping) - set(allowed)))
    if unknown:
        raise ConfigError(f"{origin}: unknown keys in {what}: {unknown}; known: {list(allowed)}")


def _positive_int(value: Any, what: str, origin: str) -> int:
    if not (_is_int(value) and value >= 1):
        raise ConfigError(f"{origin}: {what} must be a positive integer, got {value!r}")
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
