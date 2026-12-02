"""Markdown result tables from results/runs.csv.

summary_table(runs, dataset, task) -> str
    Markdown table, model x n_train: main metric as mean ± sd over seeds (bootstrap CI for single
    runs), fit + predict seconds, memory, tokens, and the number of seeds. Other sampling
    strategies get a table of their own (model x strategy at the sizes where they ran). A cell
    is bold only where it beats every other one in its column beyond the test-set noise: the
    paired bootstrap of their difference excludes zero (both runs' replicates come from the
    same resamples, results/bootstrap/); without replicates, where its interval clears every
    other one (advent.plots.clear_best).
paired_table(runs, dataset, task) -> str
    Paired comparisons from the bootstrap replicates: TabPFN-4 against each other model at a
    shared size, TabPFN-4 from each size to the next (from 100k on), and other sampling
    strategies against uniform samples. Each row: the difference of the means and its 95 %
    percentile interval over the shared resamples (test-set noise only, as the CIs).
secondary_table(runs, dataset, task) -> str
    The secondary metrics of uniform samples, mean over seeds: MAE and R² (regression); ROC-AUC,
    log loss, Brier score and recall at 1 % FPR (classification).
setup_section(runs) -> str
    Experimental setup generated from the runs: sizes, seeds, hardware, package versions, git
    commit, data checks and test-set checksum, how timings and memory were measured.
write_report(readme_path=schema.README) -> Path
    Writes results/summary.md (one section per dataset/task, figures linked, setup section) and
    replaces the README block between schema.README_MARKERS with the headline tables and
    figures (learning curve, positives in the training context).

Runs are read as advent.ledger reads them (advent.plots.reported): the row that stands for each
run, on the current version of its dataset. Tables use completed runs (status "ok"); failed,
unfinished or skipped runs are listed with their reason in results/summary.md, and so are
boosting runs that hit their round limit and runs without a wall-clock time (advent.plots.timed:
fetched after their wait broke off; with the server's own predict time instead). Output is
deterministic for a given runs.csv (no timestamps), so an unchanged report produces no diff.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import ledger
from .budget import spent_tokens
from .plots import (
    BASELINES,
    FIGURES,
    HERO,
    MAIN_STRATEGY,
    METRIC_LABELS,
    REFERENCE_SIZE,
    clear_best,
    completed,
    figure_path,
    group_noun,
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
    timed,
)
from .schema import (
    BOOTSTRAP_DIR,
    HIGHER_IS_BETTER,
    README,
    README_MARKERS,
    RUNS_CSV,
    SUMMARY_MD,
)

NONE = "–"
PAIRED_CI = 0.95
SECONDARY = {
    "regression": ("mae", "r2"),
    "classification": ("roc_auc", "log_loss", "brier", "recall_at_1pct_fpr"),
}
PLUS = {"tabpfn4": "TabPFN-4-Plus", "tabpfn35": "TabPFN-3.5-Plus"}  # what the API serves
README_FIGURES = ("learning_curve", "positives_in_context")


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
    replicates = _replicates(sel)
    direction = "higher" if HIGHER_IS_BETTER[metric] else "lower"
    legend = (
        "`mean ± sd` over seeds; `value [low, high]`: a single run with its bootstrap CI over the "
        "test set only (seed-to-seed variation not included); **bold**: best in its column, "
        "only where it beats every other entry beyond the test-set noise (the paired bootstrap "
        "of the difference excludes zero; without saved replicates: its interval, min–max over "
        f"seeds or that CI, clears every other one); {NONE}: no completed run."
    )
    parts = []
    uniform = stats[stats["strategy"] == MAIN_STRATEGY]
    if not uniform.empty:
        sizes = sorted(uniform["n_train"].unique())
        header = ["Model", *(human_count(n) for n in sizes)]
        models = model_order(uniform["model"])
        keys = [(MAIN_STRATEGY, m) for m in models]
        quality = _quality_rows(uniform, keys, sizes, metric, replicates)
        quality = [[model_label(m), *cells] for m, cells in zip(models, quality, strict=True)]
        if task_type == "classification":
            counts = positives_per_size(sel).get(MAIN_STRATEGY, pd.Series(dtype=float))
            counts = counts.reindex(sizes)
            cells = [f"{round(c):,}" if pd.notna(c) else NONE for c in counts]
            quality.append(["_positives in training_", *cells])
            groups = positives_per_size(sel, "n_pos_groups").get(MAIN_STRATEGY)
            if groups is not None and groups.notna().any():
                cells = [f"{round(c):,}" if pd.notna(c) else NONE for c in groups.reindex(sizes)]
                quality.append([f"_{group_noun(dataset)} with a positive_", *cells])
        cells = {(r.model, r.n_train): r for r in uniform.itertuples()}
        cost = [
            [model_label(m), *(_cost_cell(cells[m, n]) if (m, n) in cells else NONE for n in sizes)]
            for m in models
        ]
        untimed = (
            ""
            if timed(sel[sel["strategy"] == MAIN_STRATEGY]).all()
            else f" Time {NONE}: no run of the cell has a wall-clock time. Runs without one (API "
            "runs fetched by a later `advent run` after their wait broke off; results/summary.md "
            "lists the server's own time for them) are left out of the medians."
        )
        parts += [
            f"**{metric_label(metric, target)}** on the fixed test set, {direction} is better, "
            f"uniform random training samples. {legend}",
            "",
            _table(header, quality),
            "",
            "**Cost per run**: median wall-clock fit + predict time; memory the run added at "
            "its peak (physical footprint on macOS; API models: the client side only); tokens "
            "charged for API models (≈: pre-run estimate, no measurement); n: completed seeds."
            + untimed,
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
        rows = _quality_rows(at, keys, sizes, metric, replicates)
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
    stats: pd.DataFrame,
    keys: list[tuple[str, str]],
    sizes: list[int],
    metric: str,
    replicates: dict[tuple[str, str, int], np.ndarray] | None = None,
) -> list[list[str]]:
    """Main-metric cells per (strategy, model) key and size; a clear winner in bold."""
    cells = {(r.strategy, r.model, r.n_train): r for r in stats.itertuples()}
    bold = set()
    replicates = replicates or {}
    for _, group in stats.groupby("n_train"):
        entries = [(r.strategy, r.model, int(r.n_train)) for r in group.itertuples()]
        if replicates and all(entry in replicates for entry in entries):
            winner = _paired_best(group, metric, replicates)
        else:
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


def _replicates(sel: pd.DataFrame) -> dict[tuple[str, str, int], np.ndarray]:
    """Bootstrap replicates per (strategy, model, n_train), the mean over its seeds.

    Only where every seed saved its replicates (results/bootstrap/<run_id>.npy) with the task's
    most common eval_hash: the same bootstrap settings, so the same resamples for every run.
    """
    evals = sel["eval_hash"].dropna() if "eval_hash" in sel else pd.Series(dtype=str)
    if sel.empty or evals.empty:
        return {}
    common = sorted(evals.mode())[0]
    found: dict[tuple[str, str, int], np.ndarray] = {}
    for (strategy, model, n_train), group in sel.groupby(["strategy", "model", "n_train"]):
        vectors = []
        for row in group.itertuples():
            path = BOOTSTRAP_DIR / f"{row.run_id}.npy"
            if row.eval_hash != common or not path.exists():
                break
            vectors.append(np.load(path).astype(np.float64))
        else:
            if vectors and len({v.size for v in vectors}) == 1:
                with warnings.catch_warnings():  # a resample undefined for every seed stays NaN
                    warnings.simplefilter("ignore", RuntimeWarning)
                    found[(strategy, model, int(n_train))] = np.nanmean(np.vstack(vectors), axis=0)
    return found


def _paired_interval(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Percentile interval (PAIRED_CI) of a - b over the resamples where both are defined."""
    diff = a - b
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(diff, [(1 - PAIRED_CI) / 2, (1 + PAIRED_CI) / 2])
    return float(low), float(high)


def _paired_best(
    group: pd.DataFrame, metric: str, replicates: dict[tuple[str, str, int], np.ndarray]
) -> pd.Series | None:
    """The row with the best mean if its paired difference to every other row excludes 0."""
    group = group[np.isfinite(group["mean"].to_numpy(dtype=float))]
    if len(group) < 2:
        return None
    higher = HIGHER_IS_BETTER[metric]
    best = group.loc[group["mean"].idxmax() if higher else group["mean"].idxmin()]
    mine = replicates[(best["strategy"], best["model"], int(best["n_train"]))]
    for _, other in group.drop(index=best.name).iterrows():
        theirs = replicates[(other["strategy"], other["model"], int(other["n_train"]))]
        low, high = _paired_interval(mine, theirs)
        if not (low > 0 if higher else high < 0):
            return None
    return best


def paired_table(runs: pd.DataFrame, dataset: str, task: str) -> str:
    """Paired comparisons of one dataset/task (module docstring); "" without replicates."""
    sel = completed(runs, dataset, task)
    if sel.empty:
        return ""
    replicates = _replicates(sel)
    stats = summarize(sel).set_index(["strategy", "model", "n_train"])
    _, target, metric = task_info(sel)
    pairs = _comparisons(set(replicates))
    rows = []
    for (a, b), text in pairs:
        if a not in stats.index or b not in stats.index:
            continue
        delta = stats.loc[a, "mean"] - stats.loc[b, "mean"]
        low, high = _paired_interval(replicates[a], replicates[b])
        if not np.isfinite(delta):
            continue
        better = (low > 0, high < 0) if HIGHER_IS_BETTER[metric] else (high < 0, low > 0)
        verdict = "first" if better[0] else "second" if better[1] else "no (CI includes 0)"
        interval = f"[{low:+.3g}, {high:+.3g}]" if np.isfinite(low) else NONE
        rows.append([text, f"{delta:+.3g}", interval, verdict])
    if not rows:
        return ""
    name = METRIC_LABELS[metric]
    header = ["Comparison (first vs second)", f"Δ {name}", f"{PAIRED_CI:.0%} CI", "Better"]
    direction = "higher" if HIGHER_IS_BETTER[metric] else "lower"
    return "\n".join(
        [
            f"**Paired comparisons**: Δ = first − second, {metric_label(metric, target)} "
            f"({direction} is better); means over the seeds both have. The interval comes from "
            "the differences on the same test-set resamples (seed-to-seed variation not "
            "included), so it is much narrower than two overlapping CIs suggest.",
            "",
            _table(header, rows, text_columns=1),
            "",
        ]
    )


def _comparisons(
    available: set[tuple[str, str, int]],
) -> list[tuple[tuple[tuple[str, str, int], tuple[str, str, int]], str]]:
    """The pairs paired_table reports, among the entries with replicates."""
    hero = sorted(n for s, m, n in available if s == MAIN_STRATEGY and m == HERO)
    pairs = []
    for n in hero:  # TabPFN-4 against every other model at the same size
        for model in model_order(m for s, m, k in available if s == MAIN_STRATEGY and k == n):
            if model != HERO and model not in BASELINES:
                text = f"{model_label(HERO)} vs {model_label(model)} at {human_count(n)}"
                pairs.append((((MAIN_STRATEGY, HERO, n), (MAIN_STRATEGY, model, n)), text))
    steps = [n for n in hero if n >= REFERENCE_SIZE] or hero
    for small, large in zip(steps[:-1], steps[1:], strict=True):  # what the next size buys
        text = f"{model_label(HERO)}: {human_count(large)} vs {human_count(small)} rows"
        pairs.append((((MAIN_STRATEGY, HERO, large), (MAIN_STRATEGY, HERO, small)), text))
    for strategy, model, n in sorted(available):  # other samples against uniform ones
        if strategy == MAIN_STRATEGY or model in BASELINES:
            continue
        uniform = sorted(k for s, m, k in available if s == MAIN_STRATEGY and m == model)
        for k in dict.fromkeys([n, *uniform[-1:]]):
            if k in uniform:
                text = (
                    f"{model_label(model)}: {strategy_label(strategy)} at {human_count(n)} vs "
                    f"uniform random at {human_count(k)}"
                )
                pairs.append((((strategy, model, n), (MAIN_STRATEGY, model, k)), text))
    return pairs


def secondary_table(runs: pd.DataFrame, dataset: str, task: str) -> str:
    """The secondary metrics of uniform samples (module docstring); "" without runs."""
    sel = completed(runs, dataset, task)
    sel = sel[sel["strategy"] == MAIN_STRATEGY]
    if sel.empty:
        return ""
    task_type, target, _ = task_info(sel)
    names = [name for name in SECONDARY[task_type] if name in sel]
    means = sel.groupby(["model", "n_train"])[names].mean()
    rows = []
    for model in model_order(sel["model"]):
        for n_train in sorted(sel.loc[sel["model"] == model, "n_train"].unique()):
            values = means.loc[(model, n_train)]
            cells = [f"{v:.3g}" if np.isfinite(v) else NONE for v in values.to_numpy(float)]
            rows.append([model_label(model), human_count(n_train), *cells])
    header = ["Model", "Training rows", *(metric_label(n, target) for n in names)]
    return "\n".join(
        [
            "**Secondary metrics**, uniform random training samples, mean over seeds.",
            "",
            _table(header, rows, text_columns=2),
            "",
        ]
    )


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
    parts = [human_seconds(row.seconds) if np.isfinite(row.seconds) else NONE]  # NONE: unknown
    memory = getattr(row, "memory", np.nan)
    if np.isfinite(memory):
        parts.append(f"+{memory:.2g} GB")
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
        "### Data checks",
        "",
        *_data_checks(ok),
        "",
        "### Measurement",
        "",
        "- **Timing**: wall-clock `time.perf_counter()` around fit and around predict, excluding "
        "data loading and sampling; the tables show the median of fit + predict over seeds. API "
        "runs include upload, queueing and network time; their `model_info` in runs.csv also "
        "keeps the server's own timings (queue wait, transform, fit, predict). An API run whose "
        "wait broke off and whose prediction a later `advent run` fetched has no wall-clock "
        "predict time: tables and figures leave it out of the timings, and the server's own "
        "time is listed for it instead.",
        "- **Memory**: what a run added at its peak: the physical footprint (macOS; the "
        "resident set size elsewhere) of the process and its children, sampled every 0.1 s "
        "during fit and predict, minus its value when the fit started. All runs of a config "
        "share one process, and a run can reuse memory that earlier runs freed and the "
        "allocator kept, so this is a lower bound. For API models it is the client side only. "
        "Peak GPU memory where CUDA is used. runs.csv also keeps the process's peak resident "
        "set size, which includes the loaded data.",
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
        served = [PLUS[m] for m in model_order(api) if m in PLUS]
        plus = f" (it serves the Plus variants: {_and(served)})" if served else ""
        lines.append(
            f"- {_and(names)} ran on Prior Labs' servers through the API{plus}; the machine "
            "above only sent the data, and the server hardware is not reported."
        )
    return lines


def _data_checks(ok: pd.DataFrame) -> list[str]:
    """Per dataset: its leakage checks (from the prepared meta.json, where it is prepared) and
    the sha256 of the test set its runs were scored on."""
    from .plots import _prepared

    lines = []
    for dataset in sorted(ok["dataset"].dropna().unique()):
        rows = ok[ok["dataset"] == dataset]
        shas = rows["test_sha256"].dropna().value_counts() if "test_sha256" in rows else {}
        meta = _prepared(dataset)
        if meta is None:
            checks = "not prepared on this machine"
        elif meta.leakage_checks:
            checks = ", ".join(
                f"{name} {'passed' if _passed(result) else 'FAILED'}"
                for name, result in sorted(meta.leakage_checks.items())
            )
        else:
            checks = "none recorded"
        listed = ", ".join(f"`{sha[:12]}` ({count} runs)" for sha, count in shas.items())
        test = f"; test set sha256 {listed}" if listed else ""
        lines.append(f"- {dataset}: leakage checks: {checks}{test}")
    return lines


def _passed(result: object) -> bool:
    return bool(result.get("passed")) if isinstance(result, dict) else bool(result)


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


def _untimed(runs: pd.DataFrame, dataset: str, task: str) -> list[str]:
    """Completed API runs fetched by a later call after their wait broke off (model_info
    "resumed") that have no wall-clock time (`timed`), with the server's own time for their
    prediction."""
    sel = completed(runs, dataset, task)
    sel = sel[~timed(sel) & sel["model_info"].map(_was_resumed)]
    if sel.empty:
        return []
    ranks = {m: i for i, m in enumerate(model_order(sel["model"]))}
    sel = sel.assign(rank=sel["model"].map(ranks))
    listed = []
    for row in sel.sort_values(["rank", "n_train", "strategy", "seed"]).itertuples():
        sample = "" if row.strategy == MAIN_STRATEGY else f" ({strategy_label(row.strategy)})"
        server = _server_predict_seconds(row.model_info)
        took = human_seconds(server) if server is not None else "not reported"
        listed.append(
            f"{model_label(row.model)} at {human_count(row.n_train)}{sample}, seed "
            f"{int(row.seed)}: {took}"
        )
    return [
        "**Runs without a wall-clock time**: the wait for their prediction broke off and a "
        "later `advent run` fetched it, so their predict time is unknown and the time columns "
        "and the time panel of the Pareto figure leave them out. The server's own time for the "
        "prediction (queue wait, test-set transform and predict; upload and network not "
        "included): " + "; ".join(listed) + ".",
        "",
    ]


def _info(model_info: object) -> dict:
    """A runs.csv model_info cell as a dict ({} if it is empty or not a JSON object)."""
    try:
        info = json.loads(model_info) if isinstance(model_info, str) else {}
    except ValueError:
        return {}
    return info if isinstance(info, dict) else {}


def _was_resumed(model_info: object) -> bool:
    return _info(model_info).get("resumed") is True


def _server_predict_seconds(model_info: object) -> float | None:
    """The seconds the server reports for a run's prediction (model_info server_timings), or
    None if it reports none."""
    timings = _info(model_info).get("server_timings")
    timings = timings.get("predict") if isinstance(timings, dict) else None
    if not isinstance(timings, dict):
        return None
    values = [v for v in timings.values() if isinstance(v, int | float) and np.isfinite(v)]
    return float(sum(values)) if values else None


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
        parts += [part for part in (paired_table(runs, dataset, task),) if part]
        parts += [part for part in (secondary_table(runs, dataset, task),) if part]
        parts += _figures(dataset, task, SUMMARY_MD.parent)
        parts += _incomplete(runs, dataset, task)
        parts += _capped(runs, dataset, task)
        parts += _untimed(runs, dataset, task)
    parts.append(setup_section(runs))
    return "\n".join(parts)


def _readme_block(runs: pd.DataFrame, base: Path) -> str:
    tasks = _tasks(runs)
    if not tasks:
        return "_No runs yet._"
    parts = []
    for dataset, task in tasks:
        parts += [f"### {dataset} · {task}", ""]
        for name in README_FIGURES:
            path = figure_path(dataset, task, name)
            if path.exists():
                parts += [f"![{FIGURES[name]}]({_link(path, base)})", ""]
        parts.append(summary_table(runs, dataset, task))
    summary = _link(SUMMARY_MD, base)
    parts.append(
        "TabPFN-4 and TabPFN-3.5 ran through the Prior Labs API, which serves their Plus "
        "variants. All figures, paired comparisons, secondary metrics, the runs that failed or "
        "were skipped, and the experimental setup (hardware, timings, memory, versions, data "
        f"checks, tokens): [{summary}]({summary})."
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
