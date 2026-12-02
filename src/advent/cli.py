"""Command line interface (`advent`).

advent data   --config C [--no-download] [--force]
advent run    --config C [--tasks a,b] [--models m1,m2] [--sizes 10000,100000,full]
              [--strategies s1,s2] [--dry-run] [--force] [--max-tokens N]
advent plots  [--config C ...]        default: every dataset/task in results/runs.csv
advent report [--readme PATH | --no-readme]   results/summary.md + README results block
advent budget [--config C ...]        tokens spent (ledger from runs.csv) and remaining, the
                                      attempts counted at their estimate, and the account's
                                      own usage when an API key is set (a free read)

Loads .env (python-dotenv) on start, so PRIOR_LABS_API_KEY can live there; variables that are
already set in the environment win. Exit codes: 0 ok, 1 runtime error (one-line message),
2 usage error or invalid config, 3 `advent run` finished but some runs failed (status error in
runs.csv), 130 interrupted.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv

from .config import ConfigError, load_config, size_key
from .schema import FIGURES_DIR, README, ROOT

RUNS_FAILED = 3  # exit code of `advent run` when some runs ended with status "error"


def main(argv: list[str] | None = None) -> int:
    """Run one `advent` command and return its exit code."""
    load_dotenv(ROOT / ".env")
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:  # --help (0) or a usage error (2), already printed by argparse
        return int(exit_.code or 0)
    try:
        return args.handler(args)
    except ConfigError as err:
        return _fail(err, 2)
    except (OSError, RuntimeError, ValueError) as err:  # expected failures: no traceback
        return _fail(err, 1)
    except KeyboardInterrupt:
        print("advent: interrupted", file=sys.stderr)
        return 130


def build_parser() -> argparse.ArgumentParser:
    """The parser for all subcommands; each sets `handler` to the function that runs it."""
    parser = argparse.ArgumentParser(
        prog="advent",
        description="Advent of TabPFN-4, door 1: learning curves from 10k to 10M rows.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    data = _command(commands, "data", _data, "download and prepare the dataset of a config")
    data.add_argument("--config", required=True, type=_config_file, help="experiment config")
    data.add_argument(
        "--no-download", action="store_true", help="use the raw files already on disk"
    )
    data.add_argument(
        "--force", action="store_true", help="rebuild even if prepared with the same parameters"
    )

    run = _command(commands, "run", _run, "run a config's experiments (finished runs are kept)")
    run.add_argument("--config", required=True, type=_config_file, help="experiment config")
    run.add_argument("--tasks", type=_names, help="comma-separated subset of the config's tasks")
    run.add_argument("--models", type=_names, help="comma-separated subset of its models")
    run.add_argument("--sizes", type=_sizes, help="subset of experiment.sizes, e.g. 10000,full")
    run.add_argument("--strategies", type=_names, help="comma-separated subset of its strategies")
    run.add_argument(
        "--dry-run", action="store_true", help="print the plan with token estimates, run nothing"
    )
    run.add_argument(
        "--force",
        action="store_true",
        help="run again what already finished; API models only if --models names them "
        "(that buys every selected API run again: check with --dry-run first)",
    )
    run.add_argument(
        "--max-tokens",
        type=_count,
        metavar="N",
        help="total token budget, counted over runs.csv (overrides budget.max_tokens_total)",
    )

    plots = _command(commands, "plots", _plots, "draw the figures from results/runs.csv")
    plots.add_argument(
        "--config", nargs="+", default=[], type=_config_file, help="only these configs' datasets"
    )

    report = _command(
        commands, "report", _report, "write results/summary.md and the README results block"
    )
    target = report.add_mutually_exclusive_group()
    target.add_argument(
        "--readme", type=Path, default=README, help="README to update (default: README.md)"
    )
    target.add_argument(
        "--no-readme",
        dest="readme",
        action="store_const",
        const=None,
        help="write only summary.md (used by make smoke and make quick)",
    )

    budget = _command(commands, "budget", _budget, "tokens spent so far and what is left")
    budget.add_argument(
        "--config", nargs="+", default=[], type=_config_file, help="show these configs' budgets"
    )
    return parser


def _command(
    commands: argparse._SubParsersAction,
    name: str,
    handler: Callable[[argparse.Namespace], int],
    summary: str,
) -> argparse.ArgumentParser:
    parser = commands.add_parser(name, help=summary, description=summary)
    parser.set_defaults(handler=handler)
    return parser


# ---------------------------------------------------------------------------------------------
# Commands (imports are local so that `advent --help` stays fast)
# ---------------------------------------------------------------------------------------------
def _data(args: argparse.Namespace) -> int:
    from .data import dataset_dir, prepare_dataset

    meta = prepare_dataset(
        load_config(args.config), download=not args.no_download, force=args.force
    )
    print(
        f"[data] {meta.name}: {meta.train_pool_rows:,} train-pool rows, {meta.test_rows:,} "
        f"test rows in {dataset_dir(meta.name)}"
    )
    return 0


def _run(args: argparse.Namespace) -> int:
    from .ledger import RUNS_CSV
    from .run import run_experiment

    written = run_experiment(
        args.config,
        tasks=args.tasks,
        models=args.models,
        sizes=args.sizes,
        strategies=args.strategies,
        dry_run=args.dry_run,
        force=args.force,
        max_tokens=args.max_tokens,
    )
    failed = 0 if args.dry_run else int((written["status"] == "error").sum())
    if failed:
        print(f"advent: {failed} runs failed; their errors are in {RUNS_CSV}", file=sys.stderr)
        return RUNS_FAILED
    return 0


def _plots(args: argparse.Namespace) -> int:
    from .ledger import load_runs
    from .plots import make_all

    runs = None  # make_all's default: every dataset in runs.csv
    if args.config:
        names = {load_config(path)["name"] for path in args.config}
        runs = load_runs()
        runs = runs[runs["dataset"].isin(names)]
    paths = make_all(runs)
    print(f"[plots] {len(paths)} figures in {FIGURES_DIR}")
    return 0


def _report(args: argparse.Namespace) -> int:
    from .report import write_report

    summary = write_report(args.readme)
    readme = "" if args.readme is None else f" and the results block of {args.readme}"
    print(f"[report] wrote {summary}{readme}")
    return 0


def _budget(args: argparse.Namespace) -> int:
    from .budget import spent_tokens, unmeasured
    from .ledger import load_runs
    from .models_tabpfn import account_usage, api_token

    runs = load_runs()
    spent = spent_tokens(runs)
    by_model = {model: spent_tokens(group) for model, group in runs.groupby("model")}
    print("Tokens spent according to runs.csv:")
    for model, tokens in by_model.items():
        if tokens:
            print(f"  {model:<16}{tokens:>14,}")
    print(f"  {'total':<16}{spent:>14,}")
    open_attempts = unmeasured(runs)
    if len(open_attempts):
        total = int(_numeric_sum(open_attempts["est_tokens"]))
        print(
            f"Counted at their estimate, without a measurement ({total:,} tokens; an attempt "
            "that ended before its predict request was never billed):"
        )
        for row in open_attempts.itertuples():
            print(f"  {row.run_id}  {row.status}  {int(row.est_tokens):,}  ({row.timestamp_utc})")
    for path in args.config:
        limit = load_config(path)["budget"].get("max_tokens_total")
        if limit is None:
            print(f"{path}: no budget.max_tokens_total")
        else:
            print(f"{path}: budget {limit:,}, remaining {limit - spent:,}")
    if api_token() is not None:  # a free read of the account's own counters
        try:
            usage = account_usage()
        except Exception as err:
            print(f"Account usage: could not be read ({err})")
        else:
            used, limit = usage.get("monthly_tokens_used"), usage.get("monthly_token_limit")
            if used is not None:
                cap = f" of {limit:,}" if limit is not None else ""
                print(f"Account usage this month (Prior Labs): {used:,}{cap} tokens")
    return 0


def _numeric_sum(values: object) -> float:
    """Sum of a column that may hold missing values."""
    import pandas as pd

    return float(pd.to_numeric(values, errors="coerce").fillna(0).sum())


# ---------------------------------------------------------------------------------------------
# Argument types
# ---------------------------------------------------------------------------------------------
def _config_file(text: str) -> Path:
    path = Path(text)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"no such config file: {text}")
    return path


def _names(text: str) -> list[str]:
    names = [part.strip() for part in text.split(",") if part.strip()]
    if not names:
        raise argparse.ArgumentTypeError("expected a comma-separated list")
    return names


def _sizes(text: str) -> list[int | str]:
    sizes = []
    for part in _names(text):
        try:
            sizes.append(size_key(part))
        except ConfigError:
            raise argparse.ArgumentTypeError(
                f"invalid size {part!r} (use a positive integer or 'full')"
            ) from None
    return sizes


def _count(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative: {value}")
    return value


def _fail(err: BaseException, code: int) -> int:
    print(f"advent: error: {str(err) or type(err).__name__}", file=sys.stderr)
    return code
