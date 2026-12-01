"""Markdown result tables from results/runs.csv.

summary_table(runs, dataset, task) -> str
    Markdown table, model x n_train: main metric as mean ± sd over seeds (bootstrap CI for single
    runs), fit + predict seconds, tokens, and the number of seeds. Other sampling strategies get
    a table of their own (model x strategy at the sizes where they ran). A cell is bold only
    where its interval clears every other one in its column (advent.plots.clear_best).
setup_section(runs) -> str
    Experimental setup generated from the runs: sizes, seeds, hardware, package versions, git
    commit, how timings were measured.
write_report(readme_path=schema.README) -> Path
    Writes results/summary.md (one section per dataset/task, figures linked, setup section) and
    replaces the README block between schema.README_MARKERS with the headline tables.

Runs are read as advent.ledger reads them (advent.plots.reported): the row that stands for each
run, on the current version of its dataset. Tables use completed runs (status "ok"); failed,
unfinished or skipped runs are listed with their reason in results/summary.md, and so are
boosting runs that hit their round limit. Output is deterministic for a given runs.csv (no
timestamps), so an unchanged report produces no diff.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import ledger
from .budget import spent_tokens
from .plots import (
    BASELINES,
    FIGURES,
    MAIN_STRATEGY,
    clear_best,
    completed,
    figure_path,
    human_count,
    human_seconds,
    metric_label,
    model_label,
    model_order,
    positives_per_size,
    reported,
    strategy_label,
    strategy_order,
    summarize,
    task_info,
)
from .schema import HIGHER_IS_BETTER, README, README_MARKERS, RUNS_CSV, SUMMARY_MD

NONE = "–"


def summary_table(runs: pd.DataFrame, dataset: str, task: str) -> str:
    """Markdown tables for one dataset/task, rows = models, columns = training rows.

    Quality (main metric) and cost per run on uniform samples; then, if other sampling
    strategies ran, the main metric per model and strategy at the sizes where they ran.
    """
    sel = completed(runs, dataset, task)
    if sel.empty:
        return "_No completed runs yet._\n"
    task_type, target, metric = task_info(sel)
    stats = summarize(sel)
    direction = "higher" if HIGHER_IS_BETTER[metric] else "lower"
    legend = (
        "`mean ± sd` over seeds; `value [low, high]`: a single run with its bootstrap CI over the "
        "test set only (seed-to-seed variation not included); **bold**: best in its column, "
        "only where its interval (min–max over seeds, or that CI) clears every other one; "
        f"{NONE}: no completed run."
    )
    parts = []
    uniform = stats[stats["strategy"] == MAIN_STRATEGY]
    if not uniform.empty:
        sizes = sorted(uniform["n_train"].unique())
        header = ["Model", *(human_count(n) for n in sizes)]
        models = model_order(uniform["model"])
        quality = _quality_rows(uniform, [(MAIN_STRATEGY, m) for m in models], sizes, metric)
        quality = [[model_label(m), *cells] for m, cells in zip(models, quality, strict=True)]
        if task_type == "classification":
            counts = positives_per_size(sel).get(MAIN_STRATEGY, pd.Series(dtype=float))
            counts = counts.reindex(sizes)
            cells = [f"{round(c):,}" if pd.notna(c) else NONE for c in counts]
            quality.append(["_positives in training_", *cells])
        cells = {(r.model, r.n_train): r for r in uniform.itertuples()}
        cost = [
            [model_label(m), *(_cost_cell(cells[m, n]) if (m, n) in cells else NONE for n in sizes)]
            for m in models
        ]
        parts += [
            f"**{metric_label(metric, target)}** on the fixed test set, {direction} is better, "
            f"uniform random training samples. {legend}",
            "",
            _table(header, quality),
            "",
            "**Cost per run**: median wall-clock fit + predict time; tokens charged for API "
            "models (≈: pre-run estimate, no measurement); n: completed seeds.",
            "",
            _table(header, cost),
            "",
        ]
    others = stats.loc[stats["strategy"] != MAIN_STRATEGY, "n_train"].unique()
    if len(others):
        sizes = sorted(others)
        at = stats[stats["n_train"].isin(sizes) & ~stats["model"].isin(BASELINES)]
        keys = [
            (s, m)
            for m in model_order(at["model"])
            for s in strategy_order(at.loc[at["model"] == m, "strategy"])
        ]
        rows = _quality_rows(at, keys, sizes, metric)
        rows = [
            [model_label(m), strategy_label(s), *cells]
            for (s, m), cells in zip(keys, rows, strict=True)
        ]
        header = ["Model", "Sampling", *(human_count(n) for n in sizes)]
        parts += [
            f"**Sampling strategies**: {metric_label(metric, target)}, {direction} is better. "
            f"{legend}",
            "",
            _table(header, rows, text_columns=2),
            "",
        ]
    return "\n".join(parts)


def _quality_rows(
    stats: pd.DataFrame, keys: list[tuple[str, str]], sizes: list[int], metric: str
) -> list[list[str]]:
    """Main-metric cells per (strategy, model) key and size; a clear winner in bold."""
    cells = {(r.strategy, r.model, r.n_train): r for r in stats.itertuples()}
    bold = set()
    for _, group in stats.groupby("n_train"):
        winner = clear_best(group, metric)
        if winner is not None:
            bold.add((winner["strategy"], winner["model"], winner["n_train"]))
    rows = []
    for strategy, model in keys:
        found = [cells.get((strategy, model, n)) for n in sizes]
        rows.append(
            [_quality_cell(r, (strategy, model, r.n_train) in bold) if r else NONE for r in found]
        )
    return rows


def _decimals(value: float) -> int:
    """Decimals that show three significant digits of value."""
    if not np.isfinite(value) or value == 0:
        return 3
    return max(0, 2 - int(np.floor(np.log10(abs(value)))))


def _quality_cell(row, bold: bool) -> str:
    if not np.isfinite(row.mean):
        return NONE
    d = _decimals(row.mean)
    if row.seeds > 1:
        cell = f"{row.mean:.{d}f} ± {row.sd:.{d}f}"
    elif np.isfinite(row.low) and np.isfinite(row.high):
        cell = f"{row.mean:.{d}f} [{row.low:.{d}f}, {row.high:.{d}f}]"
    else:
        cell = f"{row.mean:.{d}f}"
    return f"**{cell}**" if bold else cell


def _cost_cell(row) -> str:
    parts = [human_seconds(row.seconds)] if np.isfinite(row.seconds) else []
    if row.tokens > 0:
        parts.append(f"{'' if row.measured else '≈'}{human_count(row.tokens)} tokens")
    parts.append(f"n={row.seeds}")
    return " · ".join(parts)


def _table(header: list[str], rows: list[list[str]], text_columns: int = 1) -> str:
    """A Markdown table: the first text_columns left-aligned, the (numeric) rest right-aligned."""
    align = ["---"] * text_columns + ["---:"] * (len(header) - text_columns)
    return "\n".join(f"| {' | '.join(cells)} |" for cells in [header, align, *rows])


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


def setup_section(runs: pd.DataFrame) -> str:
    """The experimental setup as Markdown, generated from the runs."""
    lines = ["## Experimental setup", ""]
    shown = reported(runs)
    if shown.empty:
        return "\n".join([*lines, "_No runs yet._", ""])
    ok = shown[shown["status"] == "ok"]
    status = shown["status"].value_counts()
    unfinished = status.get("started", 0)
    stale = set(ledger.latest(runs)["run_id"]) - set(shown["run_id"])
    lines += [
        f"Generated from `{RUNS_CSV.name}` ({len(shown)} runs: {status.get('ok', 0)} "
        f"completed, {status.get('error', 0)} failed, "
        + (f"{unfinished} unfinished, " if unfinished else "")
        + f"{status.get('skipped', 0)} skipped; the latest attempt per run counts"
        + (
            f"; {len(stale)} runs on an earlier version of their dataset are not shown"
            if stale
            else ""
        )
        + ").",
        "",
    ]
    if ok.empty:
        return "\n".join([*lines, "_No completed runs yet._", ""])
    lines += [
        "### Data and samples",
        "",
        _data_table(ok),
        "",
        "Training samples of one strategy and seed are nested: every smaller sample is a subset "
        "of the larger ones, so a learning curve varies only the size. Training rows: the sizes "
        "run, with the number of seeds per size in brackets (a range when models differ).",
        "",
        "### Hardware",
        "",
        *_hardware(ok),
        "",
        "### Software",
        "",
        *_software(ok),
        "",
        "### Measurement",
        "",
        "- **Timing**: wall-clock `time.perf_counter()` around fit and around predict, excluding "
        "data loading and sampling; the tables show the median of fit + predict over seeds. API "
        "runs include upload, queueing and network time.",
        "- **Memory**: peak resident memory of the process and its children, sampled every "
        "0.1 s; peak GPU memory where CUDA is used.",
        "- **Metrics**: every run of a task is scored on the same fixed test set, which lies "
        "after the training period; each test row is weighted by its inverse sampling "
        "probability. Single runs report a percentile bootstrap CI over the test set that "
        "resamples whole clusters (such as drives or flight days) where the dataset defines them.",
        "- **Baselines**: early stopping and the tuning holdout of the gradient-boosting models "
        "hold out whole clusters of the training sample (flight days, drives), never single "
        "rows, so they do not reward memorising a day or a drive. Samples that shift the class "
        "balance by design (all positives + random negatives, spread over groups) have their "
        "probabilities corrected back to the pool's positive rate.",
        "- **Tokens**: API models are metered in Prior Labs tokens. Before each API run the "
        "runner asks the server for its cost quote (`est_tokens`, free) and refuses runs over "
        "budget; afterwards `actual_tokens` is the change in the account's usage around fit + "
        "predict. Spent so far, counting completed and failed API runs (failed requests may "
        f"still be charged): {spent_tokens(runs):,} tokens.",
        "",
    ]
    return "\n".join(lines)


def _data_table(ok: pd.DataFrame) -> str:
    header = [
        "Dataset",
        "Task",
        "Test rows",
        "Features",
        "Positive rate (pool)",
        "Training rows (seeds)",
        "Strategies",
        "Models",
    ]
    rows = []
    for (dataset, task), group in ok.groupby(["dataset", "task"], sort=True):
        seeds = group.groupby(["model", "strategy", "n_train"])["seed"].nunique()
        sizes = []
        for n, counts in seeds.groupby(level="n_train"):
            low, high = counts.min(), counts.max()
            sizes.append(f"{human_count(n)} ({low}{'' if low == high else f'–{high}'})")
        task_type = group["task_type"].iloc[0]
        prevalence = pd.to_numeric(group["pool_prevalence"], errors="coerce").dropna()
        rate = f"{100 * prevalence.iloc[0]:.3g}%" if len(prevalence) else NONE
        rows.append(
            [
                dataset,
                f"{task} ({task_type})",
                _integer(group["n_test"].max()),
                _integer(group["n_features"].max()),
                rate if task_type == "classification" else NONE,
                " · ".join(sizes),
                ", ".join(strategy_label(s) for s in strategy_order(group["strategy"])),
                ", ".join(model_label(m) for m in model_order(group["model"])),
            ]
        )
    return _table(header, rows, text_columns=len(header))


def _integer(value: float) -> str:
    return f"{int(value):,}" if pd.notna(value) else NONE


def _hardware(ok: pd.DataFrame) -> list[str]:
    keys = ["hardware_cpu", "hardware_gpu", "hardware_ram_gb", "hardware_os"]
    lines = []
    for (cpu, gpu, ram, system), group in ok.groupby(keys, dropna=False, sort=True):
        memory = f", {ram:g} GB RAM" if pd.notna(ram) else ""
        models = ", ".join(model_label(m) for m in model_order(group["model"]))
        lines.append(f"- {cpu}, GPU: {gpu}{memory}, {system}: {len(group)} runs ({models})")
    api = ok.loc[ok["backend"] == "api", "model"]
    if len(api):
        names = [model_label(m) for m in model_order(api)]
        lines.append(
            f"- {_and(names)} ran on Prior Labs' servers through the API; the machine above only "
            "sent the data, and the server hardware is not reported."
        )
    return lines


def _and(names: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _software(ok: pd.DataFrame) -> list[str]:
    packages: dict[str, set[str]] = {}
    for text in ok["package_versions"].dropna():
        for name, version in json.loads(text).items():
            packages.setdefault(name, set()).add(str(version))
    pythons = sorted(ok["python_version"].dropna().astype(str).unique())
    lines = [f"- Python {', '.join(pythons) or NONE}"]
    if packages:
        listed = (f"{n} {' / '.join(sorted(v))}" for n, v in sorted(packages.items()))
        lines.append(f"- Packages: {' · '.join(listed)}")
    for model in model_order(ok["model"]):
        versions = sorted(ok.loc[ok["model"] == model, "model_version"].dropna().unique())
        lines.append(f"- {model_label(model)}: {'; '.join(versions) or NONE}")
    commits = ok["git_commit"].fillna("unknown").astype(str).value_counts().sort_index()
    listed = ", ".join(f"`{commit}` ({count} runs)" for commit, count in commits.items())
    dirty = (
        " (`-dirty`: uncommitted changes at run time)"
        if commits.index.str.endswith("-dirty").any()
        else ""
    )
    lines.append(f"- Code: git commit {listed}{dirty}")
    return lines


def _tasks(runs: pd.DataFrame) -> list[tuple[str, str]]:
    runs = reported(runs).dropna(subset=["dataset", "task"])
    return sorted(set(zip(runs["dataset"], runs["task"], strict=True)))


def _link(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path, base)).as_posix()


def _figures(dataset: str, task: str, base: Path) -> list[str]:
    lines = []
    for name, caption in FIGURES.items():
        path = figure_path(dataset, task, name)
        if path.exists():
            lines += [f"![{caption}]({_link(path, base)})", "", f"*{caption}*", ""]
    return lines


def _incomplete(runs: pd.DataFrame, dataset: str, task: str) -> list[str]:
    """Failed, unfinished and skipped runs of a task with their reason, grouped over seeds."""
    runs = reported(runs)
    bad = runs[(runs["dataset"] == dataset) & (runs["task"] == task) & (runs["status"] != "ok")]
    if bad.empty:
        return []
    reason = bad["error"].fillna("").str.strip().str.split("\n").str[0].str[:120]
    keys = ["model", "strategy", "n_train", "status", "reason"]
    groups = bad.assign(reason=reason).groupby(keys).size().reset_index(name="runs")
    model_ranks = {m: i for i, m in enumerate(model_order(groups["model"]))}
    strategy_ranks = {s: i for i, s in enumerate(strategy_order(groups["strategy"]))}
    groups = groups.assign(
        model_rank=groups["model"].map(model_ranks),
        strategy_rank=groups["strategy"].map(strategy_ranks),
    )
    rows = [
        [
            model_label(g.model),
            strategy_label(g.strategy),
            human_count(g.n_train),
            str(g.runs),
            g.status,
            _escape(g.reason),
        ]
        for g in groups.sort_values(["model_rank", "n_train", "strategy_rank"]).itertuples()
    ]
    header = ["Model", "Strategy", "Training rows", "Runs", "Status", "Reason"]
    return ["**Runs that did not complete**", "", _table(header, rows, len(header)), ""]


def _capped(runs: pd.DataFrame, dataset: str, task: str) -> list[str]:
    """Completed boosting runs whose early stopping never stopped them (model_info "capped")."""
    sel = completed(runs, dataset, task)
    capped = sel["model_info"].map(lambda text: isinstance(text, str) and _was_capped(text))
    if not capped.any():
        return []
    groups = sel.assign(capped=capped).groupby(["model", "strategy", "n_train"], sort=False)
    counts = groups["capped"].agg(["sum", "size"]).reset_index()
    counts = counts[counts["sum"] > 0]
    ranks = {m: i for i, m in enumerate(model_order(counts["model"]))}
    counts = counts.assign(rank=counts["model"].map(ranks)).sort_values(["rank", "n_train"])
    listed = [
        f"{model_label(c.model)} at {human_count(c.n_train)}"
        + ("" if c.strategy == MAIN_STRATEGY else f" ({strategy_label(c.strategy)})")
        + f" ({c.sum} of {c.size} runs)"
        for c in counts.itertuples()
    ]
    return [
        "**Boosting stopped at its round limit**, with the validation loss still improving, so "
        "more rounds might have helped: " + "; ".join(listed) + ".",
        "",
    ]


def _was_capped(model_info: str) -> bool:
    return json.loads(model_info).get("capped") is True


def _summary(runs: pd.DataFrame) -> str:
    parts = [
        "# Results",
        "",
        "Generated by `advent report` from `runs.csv`; do not edit by hand.",
        "",
    ]
    tasks = _tasks(runs)
    if not tasks:
        parts += ["_No runs yet._", ""]
    for dataset, task in tasks:
        parts += [f"## {dataset} · {task}", "", summary_table(runs, dataset, task)]
        parts += _figures(dataset, task, SUMMARY_MD.parent)
        parts += _incomplete(runs, dataset, task)
        parts += _capped(runs, dataset, task)
    parts.append(setup_section(runs))
    return "\n".join(parts)


def _readme_block(runs: pd.DataFrame, base: Path) -> str:
    tasks = _tasks(runs)
    if not tasks:
        return "_No runs yet._"
    parts = []
    for dataset, task in tasks:
        parts += [f"### {dataset} · {task}", ""]
        curve = figure_path(dataset, task, "learning_curve")
        if curve.exists():
            parts += [f"![{FIGURES['learning_curve']}]({_link(curve, base)})", ""]
        parts.append(summary_table(runs, dataset, task))
    summary = _link(SUMMARY_MD, base)
    parts.append(
        "All figures, the runs that failed or were skipped, and the experimental setup "
        f"(hardware, timings, versions, tokens): [{summary}]({summary})."
    )
    return "\n".join(parts)


def _replace_block(text: str, block: str) -> str:
    """Replace what lies between the README markers, keeping everything else as it is."""
    start, end = README_MARKERS
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
        raise ValueError(f"README needs exactly one block between {start} and {end}")
    head, rest = text.split(start)
    _, tail = rest.split(end)
    return f"{head}{start}\n{block.strip()}\n{end}{tail}"


def write_report(readme_path: Path | None = README) -> Path:
    """Write results/summary.md and the README results block; returns the summary's path.

    readme_path=None writes only the summary (the pipeline checks `make smoke` and `make quick`
    never touch the README). The README is checked before anything is written, so missing
    markers change nothing.
    """
    runs = ledger.load_runs()
    readme = None
    if readme_path is not None:
        readme_path = Path(readme_path)
        readme = _replace_block(readme_path.read_text(), _readme_block(runs, readme_path.parent))
    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text(_summary(runs))
    if readme is not None:
        readme_path.write_text(readme)
    return SUMMARY_MD
