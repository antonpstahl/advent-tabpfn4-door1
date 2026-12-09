"""Figures from results/runs.csv and saved predictions.

Every function reads results only (runs.csv, results/predictions/*.parquet, and for
error_by_rarity the prepared test set) and writes PNG + SVG to
FIGURES_DIR/<dataset>/<task>/<figure>.{png,svg}, returning the PNG path (None if there is
nothing to plot). Only rows with status "ok" are used, as advent.ledger reads the ledger: the
row that stands for each run, on the current version of its dataset (`reported`). Seeds are
aggregated per (model, strategy, n_train): mean with a min-max band; single runs show their
bootstrap CI, as a whisker (never joined into the seed band). A title names a winner only if
its interval clears the others (`clear_best`). learning_curve, positives_in_context,
calibration and error_by_rarity use uniform training samples; pareto marks the other samples
apart, and strategies compares them. A saved prediction counts only for the attempt that
wrote it (its stamp, advent.schema.PRED_STAMP; files without a stamp count as before).

learning_curve(runs, dataset, task)        main metric vs n_train (log x), one line per model,
                                           marker at TabPFN-3.5's largest n_train ("limit" only
                                           where that is its API limit, PREVIOUS_LIMIT)
positives_in_context(runs, dataset, task)  classification: positive rows, and the distinct groups
                                           they come from (drives, days), in training vs n_train,
                                           with the main metric of TabPFN-4 (else the best
                                           model) in an aligned panel below; one y-scale per
                                           panel, never a twin axis
pareto(runs, dataset, task)                main metric vs fit + predict seconds (and tokens if
                                           metered); samples other than uniform random as open
                                           diamonds, on the same front; runs without a
                                           wall-clock time (`timed`: fetched after their wait
                                           broke off) count in the token panel only
strategies(runs, dataset, task)            main metric per sampling strategy and size; the title
                                           compares strategies within one model only
calibration(runs, dataset, task, run_ids=None)       reliability diagram from predictions
error_by_rarity(runs, dataset, task, bucket_col, run_ids=None)
                                           error per frequency bucket of bucket_col in the test
                                           set (e.g. route_freq for flights), with paired
                                           cluster-bootstrap CIs
make_all(runs=None) -> list[Path]          every applicable figure for every dataset/task;
                                           runs=None reads runs.csv (advent.ledger.load_runs);
                                           calibration compares TabPFN-4 at 100k with its
                                           largest run; prints which runs had no
                                           saved predictions for the figures that need them

Shared with advent.report: reported, completed, task_info, timed, summarize, clear_best,
positives_per_size, group_noun, calibration_runs, FIGURES, figure_path and the label helpers.
Colours, marks and text follow the dataviz reference palette on a white surface (GitHub shows
README images on white in both themes); figures are byte-identical when redrawn.
"""

from __future__ import annotations

import json
import textwrap
import zlib
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import Bbox

from . import ledger
from .config import STRATEGY_NAMES
from .data import dataset_dir, load_meta
from .metrics import bootstrap_samples, compute_metrics
from .schema import (
    FIGURES_DIR,
    HIGHER_IS_BETTER,
    MAIN_METRIC,
    PRED_STAMP,
    PREDICTIONS_DIR,
    ROW_ID,
    TEST_FILE,
    DatasetMeta,
)

# ---------------------------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------------------------
SURFACE = "#ffffff"
INK = "#191919"  # titles and direct labels
INK_2 = "#666666"  # axis titles, ticks, legend, subtitles, notes
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#9c9c9c"  # the constant baseline
# Categorical slots in their validated order (adjacent pairs: CVD dE >= 11.8; the first three
# also pass all pairs). A colour follows the model, never its rank, in every figure. Hues below
# 3:1 contrast are backed by marker shapes, legends and the tables in results/summary.md.
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
HERO, PREVIOUS = "tabpfn4", "tabpfn35"
PREVIOUS_LIMIT = 1_000_000  # TabPFN-3.5's training-row limit on the API
BASELINES = ("prior",)
MODELS = {  # name -> (label, colour, marker), in display order
    "tabpfn4": ("TabPFN-4", SLOTS[0], "o"),
    "tabpfn35": ("TabPFN-3.5", SLOTS[1], "s"),
    "lightgbm": ("LightGBM", SLOTS[2], "D"),
    "lightgbm_tuned": ("LightGBM (tuned)", SLOTS[3], "^"),
    "catboost": ("CatBoost", SLOTS[4], "v"),
    "hgb": ("HistGradientBoosting", SLOTS[5], "P"),
    "prior": ("Constant baseline", NEUTRAL, "None"),
}
STRATEGY_LABELS = {
    "uniform": "uniform random",
    "case_control": "all positives + random negatives",
    "recent": "most recent rows",
    "spread": "spread over groups",
}
STRATEGY_SHORT = {"case_control": "all pos.", "recent": "recent", "spread": "spread"}
# What the groups of positives_in_context are, by the dataset's group (else cluster) column
GROUP_NOUNS = {"serial_number": "drives", "flight_date": "days"}
METRIC_LABELS = {
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "log_loss": "log loss",
    "brier": "Brier score",
    "recall_at_1pct_fpr": "recall at 1% FPR",
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R²",
}
TARGET_UNITS = {"arr_delay_min": "minutes"}  # unit of RMSE and MAE for regression targets
FIGURES = {  # file name -> caption, in reading order
    "learning_curve": "Test metric against training rows, one line per model.",
    "positives_in_context": "Positive examples in the training sample, and the metric they buy.",
    "pareto": "Quality against compute per run: fit + predict time, and tokens for API models.",
    "strategies": "Sampling strategies compared at the same training size.",
    "calibration": "Reliability diagram: observed against predicted positive rate.",
    "error_by_rarity": "Error by how common a test row's category is in the data.",
}
STYLE = {
    "font.family": "DejaVu Sans",  # ships with matplotlib, so figures render the same anywhere
    "font.size": 10,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "legend.labelcolor": INK_2,
    "lines.linewidth": 1.6,
    "lines.markersize": 6,
    "lines.markeredgewidth": 1.2,
    "lines.markeredgecolor": SURFACE,  # the 2 px surface ring around every marker
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "svg.hashsalt": "advent",  # stable SVG ids, so unchanged figures stay unchanged in git
}
WIDTH_IN, DPI = 8.0, 200  # 1600 px, shown at about 900 px in a GitHub README
PAD_IN, GAP_IN = 0.12, 0.08
BAND_ALPHA = 0.12
OPEN_DIAMOND = {"linestyle": "none", "marker": "D", "markerfacecolor": SURFACE}
HALO = [patheffects.withStroke(linewidth=3, foreground=SURFACE)]
# Candidate label positions (offset in points, alignment), tried in order
ABOVE_FIRST = ((0, 7, "center", "bottom"), (0, -7, "center", "top"), (-8, 0, "right", "center"))
BESIDE_FIRST = (
    (6, -4, "left", "top"),
    (6, 4, "left", "bottom"),
    (-6, -4, "right", "top"),
    (-6, 4, "right", "bottom"),
    (0, 7, "center", "bottom"),
    (0, -7, "center", "top"),
)

# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
MAIN_STRATEGY = "uniform"
REFERENCE_SIZE = 100_000  # the "typical sample" error_by_rarity compares the largest run with
RARITY_COLUMNS = ("route_freq",)  # test-set columns error_by_rarity can bucket by
RARITY_LABELS = {"route_freq": "flights on the route in the training pool"}
CALIBRATION_BINS = 10
RARITY_BUCKETS = 5
RARITY_BOOT = 500  # paired bootstrap resamples per bucket (error_by_rarity)
RARITY_CI = 0.95
SIZE_TICKS = tuple(m * 10**e for e in range(10) for m in (1, 3))
TIME_TICKS = (0.001, 0.01, 0.1, 1, 10, 60, 600, 3600, 36_000, 360_000)
PROBABILITY_TICKS = tuple(10.0**e for e in range(-7, 1))


def reported(runs: pd.DataFrame) -> pd.DataFrame:
    """The row that stands for each run, on the current version of its dataset (advent.ledger).

    Nullable integer columns, as advent.ledger.load_runs types them, become plain floats here,
    so missing values are NaN and comparisons stay boolean.
    """
    nullable = [
        column
        for column, dtype in runs.dtypes.items()
        if isinstance(dtype, pd.api.extensions.ExtensionDtype)
        and pd.api.types.is_numeric_dtype(dtype)
    ]
    rows = ledger.latest(ledger.current(runs))
    return rows.astype(dict.fromkeys(nullable, "float64"))


def completed(runs: pd.DataFrame, dataset: str, task: str) -> pd.DataFrame:
    """Reported runs with status ok of one dataset/task."""
    runs = reported(runs)
    return runs[(runs["status"] == "ok") & (runs["dataset"] == dataset) & (runs["task"] == task)]


def positives_per_size(runs: pd.DataFrame, column: str = "n_pos_train") -> pd.Series:
    """Mean positives in the training samples per (strategy, n_train), over seeds.

    A sample depends on task, strategy, size and seed only, so every model of one seed saw the
    same positives: each seed counts once, however many models ran it. column "n_pos_groups"
    counts the distinct groups (drives, days) the positive rows come from instead.
    """
    if column not in runs:
        return pd.Series(dtype=float)
    samples = runs.dropna(subset=[column]).drop_duplicates(["strategy", "n_train", "seed"])
    return samples.groupby(["strategy", "n_train"])[column].mean()


def group_noun(dataset: str) -> str:
    """What n_pos_groups counts for a dataset: "drives", "days", or "groups"."""
    meta = _prepared(dataset)
    column = None if meta is None else meta.group_col or meta.cluster_col
    return GROUP_NOUNS.get(column or "", "groups")


def task_info(runs: pd.DataFrame) -> tuple[str, str, str]:
    """(task_type, target, main metric) of a frame holding the runs of one task."""
    first = runs.iloc[0]
    return first["task_type"], first["target"], MAIN_METRIC[first["task_type"]]


def timed(runs: pd.DataFrame) -> pd.Series:
    """Whether each run has a wall-clock fit + predict time. An API run fetched by a later
    `advent run` after its wait broke off has none (advent.run: its predict time is unknown)."""
    return (runs["fit_seconds"] + runs["predict_seconds"]).notna()


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, strategy, n_train) of completed runs.

    mean/sd/min/max of the main metric over seeds; low/high = min/max over seeds, or the
    bootstrap CI of a single run; n_pos = mean positives in training; seconds = median
    fit + predict time (sampling excluded) over the runs that have one (`timed`; NaN if none
    has); tokens = median tokens (measured, else estimated); measured = every run has a
    measured token count; memory = median GB the run added at its peak (mem_peak_gb -
    mem_start_gb; API runs: the client side only).
    """
    actual = pd.to_numeric(runs["actual_tokens"], errors="coerce")
    peak = pd.to_numeric(runs.get("mem_peak_gb", np.nan), errors="coerce")
    start = pd.to_numeric(runs.get("mem_start_gb", np.nan), errors="coerce")
    frame = runs.assign(
        seconds=runs["fit_seconds"] + runs["predict_seconds"],
        tokens=actual.fillna(pd.to_numeric(runs["est_tokens"], errors="coerce")),
        measured=actual.notna(),
        memory=peak - start,
    )
    stats = (
        frame.groupby(["model", "strategy", "n_train"], sort=True)
        .agg(
            seeds=("seed", "nunique"),
            mean=("metric_main", "mean"),
            sd=("metric_main", "std"),
            min=("metric_main", "min"),
            max=("metric_main", "max"),
            ci_low=("metric_main_ci_low", "first"),
            ci_high=("metric_main_ci_high", "first"),
            n_pos=("n_pos_train", "mean"),
            seconds=("seconds", "median"),
            tokens=("tokens", "median"),
            measured=("measured", "all"),
            memory=("memory", "median"),
        )
        .reset_index()
    )
    single = stats["seeds"] == 1
    stats["low"] = stats["ci_low"].where(single, stats["min"])
    stats["high"] = stats["ci_high"].where(single, stats["max"])
    return stats


def clear_best(stats: pd.DataFrame, metric: str) -> pd.Series | None:
    """The row of summarize's stats with the best mean, if its interval clears every other's.

    Intervals as drawn: min–max over seeds, or a single run's test-set CI (the mean alone when
    a run has no CI). None when intervals overlap or fewer than two rows have a mean: a winner
    is only named where the noise cannot have picked it.
    """
    stats = stats[np.isfinite(stats["mean"].to_numpy(dtype=float))]
    if len(stats) < 2:
        return None
    low, high = stats["low"].fillna(stats["mean"]), stats["high"].fillna(stats["mean"])
    higher = HIGHER_IS_BETTER[metric]
    best = stats["mean"].idxmax() if higher else stats["mean"].idxmin()
    rest = stats.index != best
    clear = low[best] > high[rest].max() if higher else high[best] < low[rest].min()
    return stats.loc[best] if clear else None


# ---------------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------------
def model_style(model: str) -> tuple[str, str, str]:
    """(label, colour, marker); an unknown model gets one of the two spare slots by its name.

    A variant of a known model (tabpfn4_1est) is labelled after it ("TabPFN-4 (1est)").
    """
    if model in MODELS:
        return MODELS[model]
    colour = SLOTS[6 + zlib.crc32(model.encode()) % 2]
    base = next((name for name in MODELS if model.startswith(f"{name}_")), None)
    if base is not None:
        return f"{MODELS[base][0]} ({model[len(base) + 1 :]})", colour, "X"
    return model, colour, "X"


def model_label(model: str) -> str:
    return model_style(model)[0]


def model_order(models: Iterable[str]) -> list[str]:
    """Display order: known models as in MODELS, then unknown ones by name, baselines last."""
    present = set(models)
    known = [m for m in MODELS if m in present and m not in BASELINES]
    return known + sorted(present - set(MODELS)) + [m for m in BASELINES if m in present]


def strategy_label(strategy: str) -> str:
    return STRATEGY_LABELS.get(strategy, strategy)


def strategy_order(strategies: Iterable[str]) -> list[str]:
    present = set(strategies)
    return [s for s in STRATEGY_NAMES if s in present] + sorted(present - set(STRATEGY_NAMES))


def metric_label(metric: str, target: str, *, direction: bool = False) -> str:
    """'PR-AUC', 'RMSE, minutes', optionally with '(higher is better)' / '(lower is better)'."""
    label = METRIC_LABELS.get(metric, metric)
    unit = TARGET_UNITS.get(target) if metric in ("rmse", "mae") else None
    if unit:
        label += f", {unit}"
    if direction:
        label += " (higher is better)" if HIGHER_IS_BETTER[metric] else " (lower is better)"
    return label


def human_count(value: float) -> str:
    """10000 -> '10k', 2_500_000 -> '2.5M', 9_734_112 -> '9.73M' (three significant digits)."""
    value = float(f"{value:.3g}")
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            return f"{value / scale:g}{suffix}"
    return f"{value:g}"


def human_seconds(seconds: float) -> str:
    """0.012 -> '12 ms', 42.3 -> '42.3 s', 600 -> '10 min', 5400 -> '1.5 h'."""
    if seconds < 1:
        return f"{seconds * 1000:.3g} ms"
    if seconds < 60:
        return f"{seconds:.3g} s"
    if seconds < 3600:
        return f"{seconds / 60:.3g} min"
    return f"{seconds / 3600:.3g} h"


def _percent(p: float) -> str:
    return f"{100 * p:g}%"


def _value(value: float, metric: str, target: str) -> str:
    """A metric value with three significant digits and its unit, if it has one."""
    unit = TARGET_UNITS.get(target) if metric in ("rmse", "mae") else None
    return f"{value:.3g} {unit}" if unit else f"{value:.3g}"


def figure_path(dataset: str, task: str, name: str) -> Path:
    """Where a figure's PNG lives (the SVG sits next to it)."""
    return FIGURES_DIR / dataset / task / f"{name}.png"


def _context(runs: pd.DataFrame, dataset: str, task: str) -> str:
    task_type = runs["task_type"].iloc[0]
    n_test = sorted(pd.to_numeric(runs["n_test"], errors="coerce").dropna().unique())
    if len(n_test) == 1:
        test = f" · the same {int(n_test[0]):,} test rows for every run"
    elif n_test:
        test = f" · {int(n_test[0]):,} to {int(n_test[-1]):,} test rows, not the same for all runs"
    else:
        test = ""
    return f"{dataset} · {task} ({task_type}){test}"


# ---------------------------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------------------------
def _figure(height: float, nrows: int = 1, ncols: int = 1, **share: bool) -> tuple[Figure, list]:
    """A figure on an Agg canvas (no pyplot state) and its axes, flattened row by row."""
    fig = Figure(figsize=(WIDTH_IN, height), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False, **share)
    return fig, list(axes.flat)


def _finish(
    fig: Figure,
    title: str,
    subtitle: str,
    handles: Sequence[Line2D] = (),
    note: str | None = None,
) -> None:
    """Title, subtitle and legend above the panels and a note below; the panels fill the rest."""
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    width_in, height_in = fig.get_size_inches()
    left, gap = PAD_IN / width_in, GAP_IN / height_in

    def extent(artist) -> np.ndarray:  # [[x0, y0], [x1, y1]] in figure coordinates
        return to_figure.transform(artist.get_window_extent(renderer))

    top = 1 - PAD_IN / height_in
    for text, size, weight, color in ((title, 13, "bold", INK), (subtitle, 10, "normal", INK_2)):
        artist = _wrapped_text(fig, left, top, text, size=size, weight=weight, color=color)
        top = extent(artist)[0, 1] - gap
    if handles:
        top = extent(_legend(fig, handles, left, top))[0, 1] - 2 * gap
    bottom = 0.0
    if note:
        artist = _wrapped_text(
            fig, left, PAD_IN / height_in, note, size=8.5, color=INK_2, va="bottom"
        )
        bottom = extent(artist)[1, 1] + gap
    fig.get_layout_engine().set(rect=(0, bottom, 1, top - bottom))


def _wrapped_text(fig: Figure, x: float, y: float, text: str, **style) -> Text:
    """Figure text at (x, y), wrapped at word boundaries until it fits the figure width."""
    renderer = fig.canvas.get_renderer()
    max_width = fig.bbox.width * (1 - 2 * x)
    chars = len(text)
    while True:
        artist = fig.text(x, y, _fill(text, chars), **({"va": "top"} | style))
        width = artist.get_window_extent(renderer).width
        if width <= max_width or chars <= 20:
            return artist
        artist.remove()
        chars = min(chars - 1, int(chars * max_width / width))


def _fit_ylabel(fig: Figure, ax: Axes, text: str) -> None:
    """The y-axis label, wrapped at word boundaries until it is no taller than its panel.

    Runs the layout first, so the panel height is the final one; a label taller than its panel
    would run over the title and the note.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    height = ax.get_window_extent(renderer).height
    chars = len(text)
    while True:
        ax.set_ylabel(_fill(text, chars))
        extent = ax.yaxis.label.get_window_extent(renderer).height
        if extent <= height or chars <= 12:
            return
        chars = min(chars - 1, int(chars * height / extent))


def _fill(text: str, width: int) -> str:
    """Wrap at spaces only, so names such as PR-AUC and TabPFN-4 never break at the hyphen."""
    return textwrap.fill(text, width, break_on_hyphens=False)


def _legend(fig: Figure, handles: Sequence[Line2D], left: float, top: float) -> Legend:
    """A figure legend below the subtitle: one row if it fits, else as few rows as fit."""
    renderer = fig.canvas.get_renderer()
    max_width = fig.bbox.width * (1 - 2 * left)
    for ncols in range(len(handles), 0, -1):
        legend = fig.legend(
            handles=list(handles),
            loc="upper left",
            bbox_to_anchor=(left, top),
            ncols=ncols,
            borderaxespad=0,
            borderpad=0,
            handlelength=1.8,
            columnspacing=1.6,
        )
        if ncols == 1 or legend.get_window_extent(renderer).width <= max_width:
            return legend
        legend.remove()
    raise ValueError("a legend needs at least one handle")


def _place_labels(
    fig: Figure,
    labels: Iterable[tuple[Axes, float, float, str]],
    offsets: Sequence[tuple[float, float, str, str]],
    **style,
) -> None:
    """Direct labels next to their points, at the first offset that keeps a label inside its
    panel, clear of every marker and earlier label, and nearer its own point than any other.

    Runs the layout first and keeps the labels out of it, so the positions checked here are
    the final ones. A label that fits nowhere is left out; the tables carry every value.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    radius = fig.dpi / 72 * 4  # a marker of 7-8 pt with its ring
    taken = [text.get_window_extent(renderer) for ax in fig.axes for text in ax.texts]
    centres = [
        ax.transData.transform(line.get_xydata())
        for ax in fig.axes
        for line in ax.get_lines()
        if line.get_marker() not in ("None", "", " ", None)
    ]
    markers = np.concatenate([np.empty((0, 2)), *centres])
    markers = markers[np.isfinite(markers).all(axis=1)]
    for ax, x, y, text in labels:
        frame = ax.get_window_extent(renderer)
        own = ax.transData.transform((x, y))
        for dx, dy, ha, va in offsets:
            label = ax.annotate(
                text,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                path_effects=HALO,
                **style,
            )
            label.set_in_layout(False)
            box = label.get_window_extent(renderer)
            gaps = _gaps(box, markers)
            if (
                frame.contains(box.x0, box.y0)
                and frame.contains(box.x1, box.y1)
                and box.count_overlaps(taken) == 0
                and (gaps > radius).all()
                and (gaps >= _gaps(box, own[None]) - 1).all()
            ):
                taken.append(box)
                break
            label.remove()


def _gaps(box: Bbox, points: np.ndarray) -> np.ndarray:
    """Distance in pixels from each point to the box (0 inside it)."""
    dx = np.maximum(np.maximum(box.x0 - points[:, 0], 0), points[:, 0] - box.x1)
    dy = np.maximum(np.maximum(box.y0 - points[:, 1], 0), points[:, 1] - box.y1)
    return np.hypot(dx, dy)


def _log_axis(
    ax: Axes,
    which: str,
    values: Iterable[float],
    ticks: Sequence[float],
    fmt: Callable[[float], str],
    pad: float = 1.6,
) -> None:
    """Log scale from values.min() / pad to values.max() * pad, ticks at round values."""
    values = np.asarray(list(values), dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return
    lo, hi = values.min() / pad, values.max() * pad
    if sum(lo <= t <= hi for t in ticks) < 2:  # widen to the neighbouring round values
        lo = min(lo, max((t for t in ticks if t <= values.min()), default=lo))
        hi = max(hi, min((t for t in ticks if t >= values.max()), default=hi))
    getattr(ax, f"set_{which}scale")("log")
    getattr(ax, f"set_{which}lim")(lo, hi)
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    axis.set_major_formatter(FuncFormatter(lambda v, _pos: fmt(v)))
    axis.set_minor_locator(NullLocator())


def _size_axis(ax: Axes, sizes: Iterable[float]) -> None:
    _log_axis(ax, "x", sizes, SIZE_TICKS, human_count)
    ax.set_xlabel("Training rows (log scale)")


def _draw_curve(ax: Axes, model: str, points: pd.DataFrame) -> Line2D:
    """Mean over seeds with markers, and the uncertainty of each size.

    A band joins neighbouring sizes with several seeds (min-max over seeds); every other size
    gets a whisker (a single run's bootstrap CI, or min-max over seeds). A seed spread and a
    test-set CI are different things, so they are never joined into one band. Baselines are
    context and get neither.
    """
    label, color, marker = model_style(model)
    points = points.sort_values("n_train")
    x, mean = points["n_train"].to_numpy(float), points["mean"].to_numpy(float)
    low, high = points["low"].to_numpy(float), points["high"].to_numpy(float)
    if model not in BASELINES:
        several = points["seeds"].to_numpy() > 1
        banded = several & (np.r_[False, several[:-1]] | np.r_[several[1:], False])
        ax.fill_between(x, low, high, where=banded, color=color, alpha=BAND_ALPHA, linewidth=0)
        spread = np.vstack([mean - low, high - mean])[:, ~banded]
        ax.errorbar(
            x[~banded],
            mean[~banded],
            yerr=np.nan_to_num(spread.clip(min=0)),
            fmt="none",
            ecolor=color,
            elinewidth=1.2,
            capsize=0,
            zorder=2,
        )
    width = 1.2 if model in BASELINES else 2.2 if model == HERO else 1.6
    (line,) = ax.plot(
        x,
        mean,
        color=color,
        marker=marker,
        linewidth=width,
        label=label,
        zorder=3 if model == HERO else 2,
    )
    return line


def _model_handles(models: Iterable[str], **style) -> list[Line2D]:
    """Legend entries for models drawn without a line of their own (dots, error bars)."""
    return [
        Line2D([], [], color=color, marker=marker, label=label, **style)
        for label, color, marker in map(model_style, models)
    ]


def _best_row(frame: pd.DataFrame, metric: str) -> pd.Series:
    return frame.sort_values("mean", ascending=not HIGHER_IS_BETTER[metric]).iloc[0]


def _focus_model(curve: pd.DataFrame, metric: str) -> str:
    """TabPFN-4 if it is there, else the model with the best mean at the largest size."""
    if HERO in set(curve["model"]):
        return HERO
    candidates = curve[~curve["model"].isin(BASELINES)]
    candidates = curve if candidates.empty else candidates
    largest = candidates[candidates["n_train"] == candidates["n_train"].max()]
    return _best_row(largest, metric)["model"]


def _save(fig: Figure, dataset: str, task: str, name: str) -> Path:
    png = figure_path(dataset, task, name)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=DPI)
    fig.savefig(png.with_suffix(".svg"), metadata={"Date": None})
    return png


def _prediction_path(run_id: str) -> Path:
    return PREDICTIONS_DIR / f"{run_id}.parquet"


def _has_predictions(row: dict) -> bool:
    """Whether the run's predictions file exists and was written by this row's attempt."""
    path = _prediction_path(row["run_id"])
    if not path.exists():
        return False
    try:
        stamp = (pq.read_schema(path).metadata or {}).get(PRED_STAMP)
    except (OSError, ValueError):
        return False
    if stamp is None:  # written before predictions carried a stamp
        return True
    stamp = json.loads(stamp)
    return all(stamp.get(k) == row.get(k) for k in ("timestamp_utc", "run_hash"))


def _with_predictions(runs: pd.DataFrame) -> pd.DataFrame:
    """The rows whose predictions are saved (a boolean mask: an empty frame keeps its columns)."""
    keep = np.array([_has_predictions(row) for row in runs.to_dict("records")], dtype=bool)
    return runs[keep]


def _first_seed(runs: pd.DataFrame, model: str, n_train: int) -> pd.Series:
    rows = runs[(runs["model"] == model) & (runs["n_train"] == n_train)]
    return rows.sort_values("seed").iloc[0]


def _uniform_models(runs: pd.DataFrame) -> pd.DataFrame:
    """Uniform-sample runs of real models (no baselines) that saved their predictions."""
    keep = (runs["strategy"] == MAIN_STRATEGY) & ~runs["model"].isin(BASELINES)
    return _with_predictions(runs[keep])


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------
def learning_curve(runs: pd.DataFrame, dataset: str, task: str) -> Path | None:
    """Main metric against training rows (log x), one line per model, uniform samples."""
    sel = completed(runs, dataset, task)
    curve = summarize(sel[sel["strategy"] == MAIN_STRATEGY]).dropna(subset=["mean"])
    if curve.empty:
        return None
    _, target, metric = task_info(sel)
    focus = _focus_model(curve, metric)
    points = curve[curve["model"] == focus].sort_values("n_train")
    first, last = points.iloc[0], points.iloc[-1]
    title = f"{model_label(focus)}: {METRIC_LABELS[metric]} "
    if len(points) > 1:
        title += (
            f"{first['mean']:.3g} → {_value(last['mean'], metric, target)} from "
            f"{human_count(first['n_train'])} to {human_count(last['n_train'])} training rows"
        )
    else:
        title += f"{_value(last['mean'], metric, target)} at {human_count(last['n_train'])} rows"
    note = (
        "Lines: mean over seeds. Bands and whiskers: min–max over seeds, or a single run's "
        "bootstrap CI. Uniform random training samples."
    )

    with mpl.rc_context(STYLE):
        fig, (ax,) = _figure(4.8)
        handles = [
            _draw_curve(ax, model, curve[curve["model"] == model])
            for model in model_order(curve["model"])
        ]
        _size_axis(ax, curve["n_train"])
        ax.set_ylabel(metric_label(metric, target, direction=True))
        limit = curve.loc[curve["model"] == PREVIOUS, "n_train"].max()
        if limit < curve.loc[curve["model"] != PREVIOUS, "n_train"].max():
            ax.axvline(limit, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            # its API limit only where its largest run reached it, never a failed run's place
            marker = "limit" if limit >= PREVIOUS_LIMIT else "largest run"
            ax.annotate(
                f"{model_label(PREVIOUS)} {marker}",
                (limit, 1),
                xytext=(-5, -2),
                xycoords=("data", "axes fraction"),
                textcoords="offset points",
                ha="right",
                va="top",
                size=8.5,
                color=INK_2,
            )
        _finish(fig, title, _context(sel, dataset, task), handles, note)
        end = (ax, last["n_train"], last["mean"], f"{last['mean']:.3g}")
        _place_labels(fig, [end], ABOVE_FIRST, size=9, weight="bold", color=INK)
        return _save(fig, dataset, task, "learning_curve")


def positives_in_context(runs: pd.DataFrame, dataset: str, task: str) -> Path | None:
    """Classification: positives in the training sample per size, and the metric they buy.

    Two aligned panels share the size axis, one y-scale each: positives (top) and the main
    metric of TabPFN-4, or of the best model without TabPFN-4 (bottom). Case-control samples,
    if any, appear as open diamonds in both panels.
    """
    sel = completed(runs, dataset, task)
    if sel.empty or sel["task_type"].iloc[0] != "classification":
        return None
    positives = positives_per_size(sel).reset_index()
    uniform = positives[positives["strategy"] == MAIN_STRATEGY].sort_values("n_train")
    if uniform.empty:
        return None
    control = positives[positives["strategy"] == "case_control"]
    groups = positives_per_size(sel, "n_pos_groups").rename("n_pos_groups")
    groups = groups.get(MAIN_STRATEGY, pd.Series(dtype=float)).reindex(uniform["n_train"])
    noun = group_noun(dataset)
    stats = summarize(sel).dropna(subset=["mean"])
    _, target, metric = task_info(sel)
    focus = _focus_model(stats[stats["strategy"] == MAIN_STRATEGY], metric)
    label, color, _ = model_style(focus)
    ends = uniform.iloc[[0, -1]].drop_duplicates()
    counts = []
    for r in ends.itertuples():
        found = groups.get(r.n_train, np.nan)
        source = f" from {round(found):,} {noun}" if pd.notna(found) else ""
        counts.append(f"{round(r.n_pos_train):,} rows{source} at {human_count(r.n_train)}")
    title = f"Positives in the training context: {' → '.join(counts)}"
    note = (
        f"{METRIC_LABELS[metric]} line: mean over seeds; bands and whiskers: min–max over seeds, "
        "or a single run's bootstrap CI."
    )
    if groups.notna().any():
        note += (
            f" Dashed: distinct {noun} with a positive row; rows of one of them are near-copies, "
            "so they, not the rows, are the effective sample."
        )

    with mpl.rc_context(STYLE):
        fig, (top, bottom) = _figure(6.2, nrows=2, sharex=True)
        top.plot(uniform["n_train"], uniform["n_pos_train"], color=INK_2, marker="o", clip_on=False)
        if groups.notna().any():
            top.plot(
                groups.index,
                groups.to_numpy(),
                color=INK_2,
                marker="s",
                linestyle=(0, (4, 3)),
                linewidth=1.2,
                clip_on=False,
            )
        peak = max(positives["n_pos_train"].max(), 1)
        top.set_yscale("symlog", linthresh=1, linscale=0.5)
        top.set_ylim(0, peak * 6)
        decades = [10.0**e for e in range(int(np.log10(peak)) + 2)]
        top.yaxis.set_major_locator(FixedLocator([0, *decades]))
        top.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: human_count(v)))
        top.yaxis.set_minor_locator(NullLocator())
        top.set_ylabel("Positives (log scale)")
        heading = "Positive rows in the training sample"
        if groups.notna().any():
            heading += f" and the {noun} they come from (dashed)"
        top.set_title(f"{heading}, mean over seeds")

        _draw_curve(
            bottom, focus, stats[(stats["strategy"] == MAIN_STRATEGY) & (stats["model"] == focus)]
        )
        bottom.set_ylabel(metric_label(metric, target, direction=True))
        bottom.set_title(f"{label} on the test set")
        _size_axis(bottom, positives["n_train"])

        handles = []
        if not control.empty:
            top.plot(
                control["n_train"], control["n_pos_train"], markeredgecolor=INK_2, **OPEN_DIAMOND
            )
            own = stats[(stats["strategy"] == "case_control") & (stats["model"] == focus)]
            bottom.plot(own["n_train"], own["mean"], markeredgecolor=color, **OPEN_DIAMOND)
            handles = [
                Line2D([], [], color=INK_2, marker="o", label="uniform random sample"),
                Line2D(
                    [],
                    [],
                    markeredgecolor=INK_2,
                    label=strategy_label("case_control"),
                    **OPEN_DIAMOND,
                ),
            ]
        _finish(fig, title, _context(sel, dataset, task), handles, note)
        # the smallest and largest uniform sample, and case-control samples at other sizes
        labelled = pd.concat([ends, control[~control["n_train"].isin(ends["n_train"])]])
        labels = [
            (top, row.n_train, row.n_pos_train, f"{round(row.n_pos_train):,}")
            for row in labelled.itertuples()
        ]
        _place_labels(fig, labels, ABOVE_FIRST, size=9, color=INK)
        return _save(fig, dataset, task, "positives_in_context")


def _pareto_front(cost: np.ndarray, quality: np.ndarray, higher: bool) -> np.ndarray:
    """Indices of the points that no cheaper point beats, ordered by cost."""
    score = quality if higher else -quality
    front, best = [], -np.inf
    for i in np.argsort(cost, kind="stable"):
        if score[i] > best:
            front.append(i)
            best = score[i]
    return np.asarray(front, dtype=int)


def pareto(runs: pd.DataFrame, dataset: str, task: str) -> Path | None:
    """Main metric against fit + predict seconds (log x), and against tokens for API models.

    One marker per (model, strategy, n_train) (mean metric, median cost). Uniform samples are
    joined in order of size and labelled with the size where there is room (TabPFN-4 first,
    then the ends of the other lines); other samples (all positives + random negatives, ...)
    are open diamonds labelled with size and strategy. The grey step is the Pareto front over
    all of them: no cheaper run is better. Runs without a wall-clock time (`timed`) are left
    out of the time panel and its medians; an API size none of whose runs has one is drawn in
    the token panel only.
    """
    sel = completed(runs, dataset, task)
    sel = sel[~sel["model"].isin(BASELINES)]
    points = summarize(sel).dropna(subset=["mean"])
    points = points[(points["seconds"] > 0) | (points["tokens"] > 0)]
    if points.empty:
        return None
    _, target, metric = task_info(sel)
    panels = []
    if (points["seconds"] > 0).any():
        time_axis = ("seconds", "Fit + predict time per run (log scale)", TIME_TICKS)
        panels.append((*time_axis, human_seconds))
    if (points["tokens"] > 0).any():
        panels.append(("tokens", "Tokens per run (log scale)", SIZE_TICKS, human_count))
    models = model_order(points["model"])
    best = _best_row(points, metric)
    sample = "" if best["strategy"] == MAIN_STRATEGY else f" ({strategy_label(best['strategy'])})"
    seconds = float(best["seconds"])
    title = (
        f"Highest mean {METRIC_LABELS[metric]}: {model_label(best['model'])} at "
        f"{human_count(best['n_train'])} rows{sample}, {_value(best['mean'], metric, target)}"
        + (f" in {human_seconds(seconds)} per run" if np.isfinite(seconds) else "")
    )
    others = points["strategy"] != MAIN_STRATEGY
    untimed = (
        "; runs fetched after their wait broke off have no wall-clock time and are left out of "
        "the time panel"
        if not timed(sel).all()
        else ""
    )
    note = (
        "Mean metric over seeds, median cost per run. Time: wall-clock fit + predict; API runs "
        f"include upload, queueing and network{untimed}. Marker labels: training rows"
        + ("; open diamonds: samples other than uniform random." if others.any() else ".")
    )

    with mpl.rc_context(STYLE):
        fig, axes = _figure(4.8, ncols=len(panels), sharey=True)
        sizes = []
        for ax, (column, xlabel, ticks, fmt) in zip(axes, panels, strict=True):
            data = points[points[column] > 0]
            higher = HIGHER_IS_BETTER[metric]
            front = data.iloc[
                _pareto_front(data[column].to_numpy(), data["mean"].to_numpy(), higher)
            ]
            ax.plot(
                front[column],
                front["mean"],
                drawstyle="steps-post",
                color=GRID,
                linewidth=6,
                solid_capstyle="butt",
                zorder=1,
            )
            for model in model_order(data["model"]):
                mine = data[data["model"] == model]
                own = mine[mine["strategy"] == MAIN_STRATEGY].sort_values("n_train")
                _, color, marker = model_style(model)
                if not own.empty:
                    ax.plot(
                        own[column],
                        own["mean"],
                        color=color,
                        marker=marker,
                        markersize=7,
                        linewidth=1,
                        zorder=3,
                    )
                    shown = own if model == HERO else own.iloc[[0, -1]].drop_duplicates()
                    labels = zip(shown[column], shown["mean"], shown["n_train"], strict=True)
                    sizes += [(ax, x, y, human_count(n)) for x, y, n in labels]
                rest = mine[mine["strategy"] != MAIN_STRATEGY].sort_values("n_train")
                if not rest.empty:
                    ax.plot(
                        rest[column],
                        rest["mean"],
                        markeredgecolor=color,
                        markersize=7,
                        zorder=3,
                        **OPEN_DIAMOND,
                    )
                    sizes += [
                        (ax, x, y, f"{human_count(n)} {STRATEGY_SHORT.get(s, s)}")
                        for x, y, n, s in zip(
                            rest[column],
                            rest["mean"],
                            rest["n_train"],
                            rest["strategy"],
                            strict=True,
                        )
                    ]
            _log_axis(ax, "x", data[column], ticks, fmt, pad=2.5)  # room for the size labels
            ax.margins(y=0.08)
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel(metric_label(metric, target, direction=True))
        handles = _model_handles(models, linewidth=1, markersize=7)
        if others.any():
            handles.append(
                Line2D([], [], markeredgecolor=INK_2, label="other samples", **OPEN_DIAMOND)
            )
        handles.append(Line2D([], [], color=GRID, linewidth=6, label="Pareto front"))
        _finish(fig, title, _context(sel, dataset, task), handles, note)
        _place_labels(fig, sizes, BESIDE_FIRST, size=8.5, color=INK_2)
        return _save(fig, dataset, task, "pareto")


def strategies(runs: pd.DataFrame, dataset: str, task: str) -> Path | None:
    """Main metric per sampling strategy: a dot plot per size with at least two strategies."""
    sel = completed(runs, dataset, task)
    stats = summarize(sel[~sel["model"].isin(BASELINES)]).dropna(subset=["mean"])
    counts = stats.groupby("n_train")["strategy"].nunique()
    sizes = sorted(counts.index[counts >= 2])
    if not sizes:
        return None
    stats = stats[stats["n_train"].isin(sizes)]
    _, target, metric = task_info(sel)
    names = strategy_order(stats["strategy"])
    models = model_order(stats["model"])
    dodge = min(0.16, 0.7 / len(models))
    largest = stats[stats["n_train"] == sizes[-1]]
    # Strategies are ranked within one model, so that no strategy takes credit for a model: the
    # model that ran the most strategies at this size (the first in display order on a tie).
    ran = largest.groupby("model")["strategy"].nunique()
    judge = max(model_order(ran.index), key=lambda m: ran[m])
    rivals = largest[largest["model"] == judge]
    top = _best_row(rivals, metric)
    winner = clear_best(rivals, metric)
    if winner is not None:
        title = (
            f"At {human_count(sizes[-1])} rows, “{strategy_label(winner['strategy'])}” scores "
            f"best for {model_label(judge)}: {METRIC_LABELS[metric]} "
            f"{_value(winner['mean'], metric, target)}"
        )
    elif len(rivals) > 1:
        title = (
            f"At {human_count(sizes[-1])} rows, no sampling strategy is ahead beyond the noise "
            f"for {model_label(judge)} (highest mean: “{strategy_label(top['strategy'])}”)"
        )
    else:
        title = f"Sampling strategies at {human_count(sizes[-1])} rows"
    note = (
        "Dots: mean over seeds; whiskers: min–max over seeds, or a single run's bootstrap CI. "
        f"{metric_label(metric, target, direction=True)}. The title compares the strategies of "
        f"{model_label(judge)}, the model that ran the most of them; other models are shown "
        "for reference."
    )
    corrected = [strategy_label(s) for s in ("case_control", "spread") if s in names]
    if corrected:
        note += (
            f" Predictions of “{'” and “'.join(corrected)}” are corrected back to the pool's "
            "positive rate."
        )

    with mpl.rc_context(STYLE):
        fig, axes = _figure(2.4 + 0.5 * len(names), ncols=len(sizes), sharey=True)
        for ax, n_train in zip(axes, sizes, strict=True):
            for j, model in enumerate(models):
                rows = stats[(stats["n_train"] == n_train) & (stats["model"] == model)]
                if rows.empty:
                    continue
                _, color, marker = model_style(model)
                mean = rows["mean"].to_numpy()
                y = [names.index(s) + (j - (len(models) - 1) / 2) * dodge for s in rows["strategy"]]
                spread = np.vstack([mean - rows["low"].to_numpy(), rows["high"].to_numpy() - mean])
                ax.errorbar(
                    mean,
                    y,
                    xerr=np.nan_to_num(spread.clip(min=0)),
                    fmt=marker,
                    color=color,
                    elinewidth=1.4,
                    capsize=0,
                    markersize=7,
                )
            ax.set_title(f"{human_count(n_train)} training rows")
            ax.set_xlabel(metric_label(metric, target))
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(range(len(names)), [_fill(strategy_label(s), 18) for s in names])
        axes[0].set_ylim(len(names) - 0.5, -0.5)
        handles = _model_handles(models, linestyle="none", markersize=7)
        _finish(fig, title, _context(sel, dataset, task), handles, note)
        return _save(fig, dataset, task, "strategies")


def _reliability(pred: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted mean prediction and observed rate per quantile bin of the predictions; ECE."""
    p = pred["y_pred"].to_numpy(dtype=float)
    y = pred["y_true"].to_numpy(dtype=float)
    w = pred["weight"].to_numpy(dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, CALIBRATION_BINS + 1)))
    n_bins = max(len(edges) - 1, 1)
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    mass = np.bincount(bins, weights=w, minlength=n_bins)
    keep = mass > 0
    predicted = np.bincount(bins, weights=w * p, minlength=n_bins)[keep] / mass[keep]
    observed = np.bincount(bins, weights=w * y, minlength=n_bins)[keep] / mass[keep]
    ece = float(np.sum(mass[keep] * np.abs(predicted - observed)) / mass[keep].sum())
    return predicted, observed, ece


def calibration(
    runs: pd.DataFrame, dataset: str, task: str, run_ids: Sequence[str] | None = None
) -> Path | None:
    """Reliability diagram (weighted, quantile bins of the predictions, log-log), with diagonal.

    Default runs: per model (baselines excluded) the uniform run with the largest n_train,
    lowest seed; make_all passes TabPFN-4 at 100k and at its largest size instead
    (calibration_runs). Runs of one model at smaller sizes are drawn dashed with open markers.
    Bins without observed positives cannot be drawn on log axes and are left out. The title
    states the ECEs and names no winner: at a positive rate of 0.1 % they differ in the
    fourth decimal, within the noise.
    """
    sel = completed(runs, dataset, task)
    if sel.empty or sel["task_type"].iloc[0] != "classification":
        return None
    if run_ids is None:
        pool = _uniform_models(sel)
        chosen = [
            _first_seed(pool, model, pool.loc[pool["model"] == model, "n_train"].max())
            for model in model_order(pool["model"])
        ]
    else:
        picked = _with_predictions(sel[sel["run_id"].isin(run_ids)])
        chosen = [row for _, row in picked.sort_values(["model", "n_train", "seed"]).iterrows()]
    curves = []
    for run in chosen:
        columns = ["y_true", "y_pred", "weight"]
        predicted, observed, ece = _reliability(
            pd.read_parquet(_prediction_path(run["run_id"]), columns=columns)
        )
        drawn = (predicted > 0) & (observed > 0)
        curves.append(
            {
                "run": run,
                "x": predicted[drawn],
                "y": observed[drawn],
                "ece": ece,
                "complete": drawn.all(),
            }
        )
    values = np.concatenate([[], *(np.r_[c["x"], c["y"]] for c in curves)])
    if values.size == 0:
        return None
    names = [model_label(c["run"]["model"]) for c in curves]
    eces = " and ".join(f"{c['ece']:.2g}" for c in curves)
    sizes = " and ".join(human_count(c["run"]["n_train"]) for c in curves)
    if len(set(names)) == 1:
        title = f"Calibration of {names[0]} at {sizes} training rows (ECE {eces})"
    else:
        title = f"Calibration: {', '.join(names)} (ECE {eces})"
    note = (
        f"{CALIBRATION_BINS} quantile bins of the predictions, test weights applied. Dashed: "
        "perfect calibration. ECE: weighted mean |observed − predicted| over the bins."
    )
    if not all(c["complete"] for c in curves):
        note += " Bins without positives are not drawn (log axes)."

    with mpl.rc_context(STYLE):
        fig, (ax,) = _figure(5.4)
        handles = []
        largest = {}
        for curve in curves:
            model = curve["run"]["model"]
            largest[model] = max(largest.get(model, 0), curve["run"]["n_train"])
        for curve in curves:
            run = curve["run"]
            label, color, marker = model_style(run["model"])
            text = f"{label}, {human_count(run['n_train'])} rows, ECE {curve['ece']:.2g}"
            smaller = run["n_train"] < largest[run["model"]]
            (line,) = ax.plot(
                curve["x"],
                curve["y"],
                color=color,
                marker=marker,
                label=text,
                zorder=3,
                linestyle=(0, (4, 3)) if smaller else "-",
                markerfacecolor=SURFACE if smaller else color,
                markeredgecolor=color if smaller else SURFACE,
            )
            handles.append(line)
        _log_axis(ax, "x", values, PROBABILITY_TICKS, _percent)
        _log_axis(ax, "y", values, PROBABILITY_TICKS, _percent)
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        ax.set_xlabel("Mean predicted probability per bin (log scale)")
        ax.set_ylabel("Observed positive rate (log scale)")
        _finish(fig, title, _context(sel, dataset, task), handles, note)
        return _save(fig, dataset, task, "calibration")


def rarity_column(dataset: str) -> str | None:
    """The first of RARITY_COLUMNS in the dataset's prepared test set, if it is there."""
    path = dataset_dir(dataset) / TEST_FILE
    if not path.exists():
        return None
    names = set(pq.read_schema(path).names)
    return next((c for c in RARITY_COLUMNS if c in names), None)


def _quantile_buckets(values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Bucket edges at quantiles of the values (duplicate edges merged) and bucket labels."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, RARITY_BUCKETS + 1)))
    if len(edges) == 1:
        return np.repeat(edges, 2), [f"all {human_count(edges[0])}"]
    last = len(edges) - 2
    labels = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        if i == 0:
            labels.append(f"≤ {human_count(hi)}")
        elif i == last:
            labels.append(f"> {human_count(lo)}")
        else:
            labels.append(f"{human_count(lo)}–{human_count(hi)}")
    return edges, labels


def _bucket_stats(
    y_true: np.ndarray,
    weight: np.ndarray,
    clusters: np.ndarray | None,
    bucket: np.ndarray,
    n_buckets: int,
    preds: dict[int, list[np.ndarray]],
    task_type: str,
    metric: str,
) -> dict[int, dict[str, np.ndarray]]:
    """Per training size: the metric per bucket, as the mean over seeds ("point"), its
    bootstrap samples ("boot", buckets x RARITY_BOOT) and their interval ("low", "high").

    preds maps n_train to the prediction vectors of its seeds. Within a bucket, every vector is
    scored on the same cluster resamples, so differences between sizes are paired.
    """
    flat = [(n, pred) for n in sorted(preds) for pred in preds[n]]
    stats = {
        n: {"point": np.full(n_buckets, np.nan), "boot": np.full((n_buckets, RARITY_BOOT), np.nan)}
        for n in preds
    }
    for b in range(n_buckets):
        rows = bucket == b
        if not rows.any():
            continue
        y, w = y_true[rows], weight[rows]
        vectors = [pred[rows] for _, pred in flat]
        groups = None if clusters is None else clusters[rows]
        samples = bootstrap_samples(task_type, metric, y, vectors, w, groups, RARITY_BOOT, seed=0)
        for n in preds:
            mine = [k for k, (size, _) in enumerate(flat) if size == n]
            scores = [
                compute_metrics(task_type, y, vectors[k], sample_weight=w)[metric] for k in mine
            ]
            stats[n]["point"][b] = np.mean(scores)
            stats[n]["boot"][b] = samples[mine].mean(axis=0)  # undefined for all seeds at once
    for n in preds:
        stats[n]["low"], stats[n]["high"] = _interval(stats[n]["boot"])
    return stats


def _interval(samples: np.ndarray, level: float = RARITY_CI) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval of each row, ignoring NaN; NaN where all are NaN."""
    low, high = np.full(len(samples), np.nan), np.full(len(samples), np.nan)
    for i, row in enumerate(samples):
        row = row[~np.isnan(row)]
        if row.size:
            low[i], high[i] = np.quantile(row, [(1 - level) / 2, (1 + level) / 2])
    return low, high


def _rarity_title(
    model: str,
    sizes: tuple[int, int],
    small: dict[str, np.ndarray],
    large: dict[str, np.ndarray],
    labels: list[str],
    metric: str,
) -> str:
    """Names a bucket only if the paired CI of its change from small to large excludes 0.

    The CI is Bonferroni-adjusted for the number of buckets: picking the best of several noisy
    changes must not turn noise into a headline.
    """
    before, after = small["point"], large["point"]
    level = 1 - (1 - RARITY_CI) / len(labels)
    low, high = _interval(large["boot"] - small["boot"], level)
    higher = HIGHER_IS_BETTER[metric]
    better, worse = (low > 0, high < 0) if higher else (high < 0, low > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        change = (after - before) / np.abs(before)
    gain = change if higher else -change
    name = METRIC_LABELS[metric]
    head = f"{model_label(model)}, {human_count(sizes[0])} → {human_count(sizes[1])} rows: "

    def where(b: int) -> str:
        return {0: "rarest", len(labels) - 1: "most common"}.get(b, labels[b])

    if better.any():
        b = int(np.nanargmax(np.where(better, gain, -np.inf)))
        return head + f"the {where(b)} bucket gains most ({change[b]:+.0%} {name})"
    if worse.any():
        b = int(np.nanargmin(np.where(worse, gain, np.inf)))
        return head + f"the {where(b)} bucket gets worse ({change[b]:+.0%} {name})"
    return head + f"no bucket's {name} changes beyond the noise"


def _prepared(dataset: str) -> DatasetMeta | None:
    try:
        return load_meta(dataset)
    except FileNotFoundError:
        return None


def error_by_rarity(
    runs: pd.DataFrame,
    dataset: str,
    task: str,
    bucket_col: str,
    run_ids: Sequence[str] | None = None,
) -> Path | None:
    """Main metric per quantile bucket of bucket_col in the test set, one panel per model.

    Default runs: for the first three models (baselines excluded), the uniform runs at 100k rows
    (the smallest size if 100k is missing or the largest) and at the model's largest size, with
    every seed that saved its predictions; the seeds of a size are averaged. Open markers:
    smaller training samples; filled: the largest; a line joins smallest and largest. Whiskers:
    bootstrap CIs over the test set's clusters (DatasetMeta.cluster_col), from the same
    resamples for every run, so that a change between sizes is a paired comparison; the title
    names a bucket only if the CI of its change (adjusted for the number of buckets) excludes
    0. None unless the prepared test set is the data_version the runs used (row ids would point
    to other rows).
    """
    sel = completed(runs, dataset, task)
    meta = _prepared(dataset)
    if sel.empty or meta is None or not (dataset_dir(dataset) / TEST_FILE).exists():
        return None
    if set(sel["data_version"].dropna()) - {meta.version()}:
        return None
    if run_ids is None:
        pool = _uniform_models(sel)
        parts = []
        for model in model_order(pool["model"])[:3]:
            own = pool[pool["model"] == model]
            sizes = sorted(own["n_train"].unique())
            small = REFERENCE_SIZE if REFERENCE_SIZE in sizes[:-1] else sizes[0]
            parts.append(own[own["n_train"].isin([small, sizes[-1]])])
        chosen = pd.concat(parts) if parts else sel.iloc[:0]
    else:
        chosen = _with_predictions(sel[sel["run_id"].isin(run_ids)])
    if chosen.empty:
        return None
    chosen = chosen.sort_values(["model", "n_train", "seed"])
    task_type, target, metric = task_info(sel)
    columns = [ROW_ID, bucket_col, *([meta.cluster_col] if meta.cluster_col else [])]
    test = pd.read_parquet(dataset_dir(dataset) / TEST_FILE, columns=list(dict.fromkeys(columns)))
    frames = [
        pd.read_parquet(_prediction_path(run_id)).merge(
            test, on=ROW_ID, how="inner", validate="one_to_one"
        )
        for run_id in chosen["run_id"]
    ]
    first = frames[0]
    if any(not np.array_equal(f[ROW_ID].to_numpy(), first[ROW_ID].to_numpy()) for f in frames):
        raise ValueError(f"{dataset}/{task}: the saved predictions cover different test rows")
    keep = np.isfinite(first[bucket_col].to_numpy(dtype=float))
    values = first[bucket_col].to_numpy(dtype=float)[keep]
    edges, labels = _quantile_buckets(values)
    bucket = np.clip(np.searchsorted(edges, values, side="left") - 1, 0, len(labels) - 1)
    preds: dict[str, dict[int, list[np.ndarray]]] = {}
    for run, frame in zip(chosen.itertuples(), frames, strict=True):
        vector = frame["y_pred"].to_numpy(dtype=float)[keep]
        preds.setdefault(run.model, {}).setdefault(int(run.n_train), []).append(vector)
    y_true = first["y_true"].to_numpy(dtype=float)[keep]
    weight = first["weight"].to_numpy(dtype=float)[keep]
    clusters = first[meta.cluster_col].to_numpy()[keep] if meta.cluster_col else None
    models = model_order(preds)
    results = {
        model: _bucket_stats(
            y_true, weight, clusters, bucket, len(labels), preds[model], task_type, metric
        )
        for model in models
    }
    name = METRIC_LABELS[metric]
    lead = sorted(results[models[0]])
    if len(lead) > 1:
        small, large = results[models[0]][lead[0]], results[models[0]][lead[-1]]
        title = _rarity_title(models[0], (lead[0], lead[-1]), small, large, labels, metric)
    else:
        title = f"{name} by {bucket_col} bucket"
    unit = f"{meta.cluster_col} clusters" if meta.cluster_col else "test rows"
    note = (
        f"Test rows split into quantile buckets of {RARITY_LABELS.get(bucket_col, bucket_col)} "
        f"({bucket_col}); "
        f"{metric_label(metric, target, direction=True)}, per bucket with the test weights, "
        f"mean over seeds. Whiskers: {RARITY_CI:.0%} bootstrap CIs resampling {unit}, the same "
        "resamples for every run. The title names a bucket only if the CI of its change, "
        "adjusted for the number of buckets, excludes no change."
    )

    with mpl.rc_context(STYLE):
        height = 2.6 + 0.45 * len(labels)
        fig, axes = _figure(height, ncols=len(models), sharex=True, sharey=True)
        y = np.arange(len(labels))
        for ax, model in zip(axes, models, strict=True):
            label, color, marker = model_style(model)
            sizes = sorted(results[model])
            stats = [results[model][n] for n in sizes]
            if len(stats) > 1:
                ax.hlines(
                    y,
                    stats[0]["point"],
                    stats[-1]["point"],
                    color=color,
                    linewidth=1.6,
                    alpha=0.6,
                    zorder=2,
                )
            offsets = np.linspace(-0.15, 0.15, len(stats)) if len(stats) > 1 else [0.0]
            for i, (offset, stat) in enumerate(zip(offsets, stats, strict=True)):
                filled = i == len(stats) - 1
                spread = np.vstack([stat["point"] - stat["low"], stat["high"] - stat["point"]])
                ax.errorbar(
                    stat["point"],
                    y + offset,
                    xerr=np.nan_to_num(spread.clip(min=0)),
                    fmt=marker,
                    markersize=7,
                    markerfacecolor=color if filled else SURFACE,
                    markeredgecolor=SURFACE if filled else color,
                    markeredgewidth=1.2 if filled else 1.6,
                    ecolor=color,
                    elinewidth=1.2,
                    capsize=0,
                    zorder=3,
                )
            # model and sizes on two lines: one would be wider than a third of the figure
            ax.set_title(f"{label}\n{' → '.join(human_count(n) for n in sizes)} rows")
            ax.set_xlabel(metric_label(metric, target))
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(y, labels)
        axes[0].set_ylim(len(labels) - 0.5, -0.5)
        what = RARITY_LABELS.get(bucket_col, bucket_col)
        ylabel = f"{what} (quantile buckets, rarest on top)"
        axes[0].set_ylabel(ylabel)
        handles = []
        if any(len(results[m]) > 1 for m in models):
            ring = {"linestyle": "none", "marker": "o", "markersize": 7}
            handles = [
                Line2D(
                    [],
                    [],
                    markerfacecolor=SURFACE,
                    markeredgecolor=INK_2,
                    markeredgewidth=1.6,
                    label="smaller training sample",
                    **ring,
                ),
                Line2D([], [], markerfacecolor=INK_2, label="largest training sample", **ring),
            ]
        _finish(fig, title, _context(sel, dataset, task), handles, note)
        _fit_ylabel(fig, axes[0], ylabel)
        return _save(fig, dataset, task, "error_by_rarity")


def calibration_runs(runs: pd.DataFrame, dataset: str, task: str) -> list[str] | None:
    """TabPFN-4 (lowest seed) at 100k rows (else its smallest size) and at its
    largest size, if both saved their predictions; None otherwise (calibration's default)."""
    pool = _uniform_models(completed(runs, dataset, task))
    hero = pool[pool["model"] == HERO]
    sizes = sorted(hero["n_train"].unique())
    if len(sizes) < 2:
        return None
    small = REFERENCE_SIZE if REFERENCE_SIZE in sizes[:-1] else sizes[0]
    return [_first_seed(hero, HERO, n)["run_id"] for n in (small, sizes[-1])]


def make_all(runs: pd.DataFrame | None = None) -> list[Path]:
    """Every applicable figure for every dataset/task with completed runs; returns PNG paths.

    Prints which runs lack saved predictions (results/predictions/ is not committed), since
    calibration and error_by_rarity leave them out, or are not drawn at all without them.
    """
    if runs is None:
        runs = ledger.load_runs()
    done = reported(runs)
    done = done[done["status"] == "ok"]
    paths = []
    for dataset, task in sorted(set(zip(done["dataset"], done["task"], strict=True))):
        figures = [
            make(runs, dataset, task)
            for make in (learning_curve, positives_in_context, pareto, strategies)
        ]
        figures.append(calibration(runs, dataset, task, calibration_runs(runs, dataset, task)))
        bucket_col = rarity_column(dataset)
        if bucket_col is not None:
            figures.append(error_by_rarity(runs, dataset, task, bucket_col))
        paths += [path for path in figures if path is not None]
        sel = completed(runs, dataset, task)
        needed = sel[(sel["strategy"] == MAIN_STRATEGY) & ~sel["model"].isin(BASELINES)]
        missing = len(needed) - len(_with_predictions(needed))
        if missing:
            print(
                f"[plots] {dataset}/{task}: {missing} of {len(needed)} runs have no saved "
                "predictions, so calibration and error_by_rarity leave them out (or are not "
                "drawn): results/predictions/ is not committed"
            )
    return paths
