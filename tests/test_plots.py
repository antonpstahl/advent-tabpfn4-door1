"""Figures from a synthetic runs.csv, predictions and prepared test sets (all in tmp_path)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import advent.data
from advent import ledger, plots
from advent.schema import MAIN_METRIC, ROW_ID, RUN_COLUMNS, TEST_WEIGHT, DatasetMeta, RunSpec

SIZES = (1_000, 3_000, 10_000)
N_TEST = 2_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def run_row(dataset, task, model, n_train, seed, metric, *, strategy="uniform", **fields) -> dict:
    """One runs.csv row with plausible defaults; fields override any column."""
    task_type, target = {
        "fails": ("classification", "failure"),
        "delay": ("regression", "arr_delay_min"),
    }[task]
    spec = RunSpec(dataset, dataset, task, task_type, target, model, strategy, n_train, seed)
    row = dict.fromkeys(RUN_COLUMNS, np.nan) | {
        "run_id": spec.run_id,
        "dataset": dataset,
        "task": task,
        "task_type": task_type,
        "target": target,
        "model": model,
        "backend": "api" if model.startswith("tabpfn") else "local",
        "strategy": strategy,
        "n_train": n_train,
        "seed": seed,
        "n_test": N_TEST,
        "n_pos_train": n_train // 100 if task_type == "classification" else np.nan,
        "metric_main_name": MAIN_METRIC[task_type],
        "metric_main": metric,
        "metric_main_ci_low": metric - 0.01,
        "metric_main_ci_high": metric + 0.01,
        "fit_seconds": n_train / 1_000,
        "predict_seconds": 0.05,
        "total_seconds": n_train / 1_000 + 1,  # sampling included: not what the figures show
        "est_tokens": n_train * 2 if model.startswith("tabpfn") else 0,
        "status": "ok",
    }
    return row | fields


def synthetic_runs() -> list[dict]:
    rows = []
    for n in SIZES:
        seeds = range(3) if n < 10_000 else range(1)
        gain = np.log10(n) / 20
        for s in seeds:
            rows += [
                run_row("drives", "fails", "tabpfn4", n, s, 0.20 + gain + s / 1000),
                run_row("drives", "fails", "lightgbm", n, s, 0.18 + gain + s / 1000),
                run_row("drives", "fails", "prior", n, s, 0.01),
            ]
            if n < 10_000:
                rows.append(run_row("drives", "fails", "tabpfn35", n, s, 0.19 + gain))
    rows += [
        run_row("drives", "fails", m, 3_000, 0, 0.40, strategy="case_control", n_pos_train=1_000)
        for m in ("tabpfn4", "lightgbm")
    ]
    rows += [
        run_row("drives", "fails", "tabpfn35", 10_000, 0, np.nan, status="error", error="OOM"),
        run_row("drives", "fails", "tabpfn4", 10_000, 1, np.nan, status="skipped", error="budget"),
    ]
    for n in (1_000, 10_000):
        for s in range(2 if n < 10_000 else 1):
            rows += [
                run_row("flights", "delay", "tabpfn4", n, s, 40.0 - np.log10(n) + s / 10),
                run_row("flights", "delay", "lightgbm", n, s, 41.0 - np.log10(n) + s / 10),
                run_row("flights", "delay", "prior", n, s, 45.0),
            ]
    return rows


def fake_metrics(task_type, y_true, y_pred, sample_weight=None) -> dict[str, float]:
    """Stands in for advent.metrics.compute_metrics: deterministic and cheap."""
    if task_type == "regression":
        return {"rmse": float(np.sqrt(np.average((y_true - y_pred) ** 2, weights=sample_weight)))}
    return {"pr_auc": float(np.average(y_pred[y_true == 1]))}


def write_predictions(runs: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    row_id = np.arange(N_TEST, dtype=np.int64) + 1_000_000
    y_cls = (rng.random(N_TEST) < 0.05).astype(np.int8)
    y_reg = rng.normal(5, 30, N_TEST).astype(np.float32)
    plots.PREDICTIONS_DIR.mkdir(parents=True)
    for r in runs[(runs["status"] == "ok") & (runs["strategy"] == "uniform")].itertuples():
        if r.task == "fails":
            logit = -3 + 2 * y_cls + rng.normal(0, 1, N_TEST)
            y_true, y_pred = y_cls, 1 / (1 + np.exp(-logit))
        else:
            y_true, y_pred = y_reg, y_reg + rng.normal(0, 20 - np.log10(r.n_train), N_TEST)
        weight = np.ones(N_TEST, dtype=np.float32)
        frame = pd.DataFrame({ROW_ID: row_id, "y_true": y_true, "y_pred": y_pred, "weight": weight})
        frame.to_parquet(plots.PREDICTIONS_DIR / f"{r.run_id}.parquet")
    flights = {"route_freq": rng.lognormal(6, 1.5, N_TEST), "day": np.arange(N_TEST) % 31}
    for name, extra in (("flights", flights), ("drives", {})):
        directory = advent.data.PROCESSED_DIR / name
        directory.mkdir(parents=True)
        test = pd.DataFrame({ROW_ID: row_id, TEST_WEIGHT: np.float32(1.0), **extra})
        test.to_parquet(directory / "test.parquet")
        flights_meta(name).save(directory / "meta.json")


def flights_meta(name: str = "flights") -> DatasetMeta:
    """The meta.json error_by_rarity reads: test rows cluster by day."""
    return DatasetMeta(
        name=name,
        source="synthetic",
        features=[],
        categorical=[],
        targets={"arr_delay_min": "regression"},
        time_col=None,
        group_col=None,
        cluster_col="day",
        train_pool_rows=0,
        test_rows=N_TEST,
        train_period=[],
        test_period=[],
    )


@pytest.fixture
def results(tmp_path, monkeypatch) -> pd.DataFrame:
    """Synthetic results in tmp_path, written and read back by the runner's own functions."""
    monkeypatch.setattr(ledger, "RUNS_CSV", tmp_path / "results" / "runs.csv")
    monkeypatch.setattr(plots, "PREDICTIONS_DIR", tmp_path / "results" / "predictions")
    monkeypatch.setattr(plots, "FIGURES_DIR", tmp_path / "results" / "figures")
    monkeypatch.setattr(advent.data, "PROCESSED_DIR", tmp_path / "data" / "processed")
    monkeypatch.setattr(plots, "compute_metrics", fake_metrics)
    for row in synthetic_runs():
        ledger.append_run(row)
    runs = ledger.load_runs()  # nullable integer columns, as the CLI passes them
    write_predictions(runs)
    return runs


def svg_text(png) -> str:
    return png.with_suffix(".svg").read_text()


def test_make_all_draws_every_applicable_figure(results):
    paths = plots.make_all()  # reads the runs.csv written by the fixture

    drives = ["learning_curve", "positives_in_context", "pareto", "strategies", "calibration"]
    flights = ["learning_curve", "pareto", "error_by_rarity"]
    expected = [f"drives/fails/{n}.png" for n in drives] + [
        f"flights/delay/{n}.png" for n in flights
    ]
    assert [p.relative_to(plots.FIGURES_DIR).as_posix() for p in paths] == expected
    for png in paths:
        assert png.read_bytes()[:8] == PNG_SIGNATURE
        assert png.stat().st_size > 20_000
        assert svg_text(png).lstrip().startswith("<?xml")


def test_figures_carry_their_labels(results):
    curve = plots.learning_curve(results, "drives", "fails")
    # TabPFN-3.5's 10k run failed: the marker says where its largest run is, not its limit
    assert "TabPFN-3.5 largest run" in svg_text(curve)
    assert "TabPFN-3.5 limit" not in svg_text(curve)
    assert "PR-AUC (higher is better)" in svg_text(curve)
    assert "Training rows (log scale)" in svg_text(curve)
    regression = plots.learning_curve(results, "flights", "delay")
    assert "RMSE, minutes (lower is better)" in svg_text(regression)
    assert "TabPFN-3.5" not in svg_text(regression)
    pareto = plots.pareto(results, "drives", "fails")
    assert "Tokens per run (log scale)" in svg_text(pareto)  # TabPFN runs have tokens
    assert "Constant baseline" not in svg_text(pareto)


def test_figures_are_byte_identical_when_redrawn(results):
    first = plots.pareto(results, "drives", "fails")
    png, svg = first.read_bytes(), svg_text(first)
    second = plots.pareto(results, "drives", "fails")
    assert second.read_bytes() == png
    assert svg_text(second) == svg


def test_figures_are_skipped_quietly_without_data(results):
    assert plots.make_all(pd.DataFrame(columns=RUN_COLUMNS)) == []
    assert plots.make_all(results.assign(status="error")) == []
    assert plots.learning_curve(results, "drives", "unknown task") is None
    assert plots.positives_in_context(results, "flights", "delay") is None  # regression
    assert plots.calibration(results, "flights", "delay") is None
    assert plots.strategies(results, "flights", "delay") is None  # one strategy only
    assert plots.rarity_column("drives") is None  # no frequency column in its test set
    assert plots.rarity_column("not prepared") is None
    for path in plots.PREDICTIONS_DIR.iterdir():
        path.unlink()
    assert plots.calibration(results, "drives", "fails") is None
    assert plots.error_by_rarity(results, "flights", "delay", "route_freq") is None
    assert not plots.FIGURES_DIR.exists()


def test_selected_runs_are_drawn(results):
    ok = results[(results["status"] == "ok") & (results["seed"] == 0)]
    fails = ok[
        (ok["task"] == "fails") & (ok["model"] == "lightgbm") & (ok["strategy"] == "uniform")
    ]
    path = plots.calibration(results, "drives", "fails", run_ids=list(fails["run_id"]))
    assert "LightGBM, 1k rows" in svg_text(path)
    assert "TabPFN-4" not in svg_text(path)
    delay = ok[(ok["task"] == "delay") & (ok["model"] == "tabpfn4")]
    path = plots.error_by_rarity(results, "flights", "delay", "route_freq", list(delay["run_id"]))
    assert "<!-- TabPFN-4 -->" in svg_text(path)  # the panel title, model and sizes on two lines
    assert "<!-- 1k → 10k rows -->" in svg_text(path)
    assert "LightGBM" not in svg_text(path)


def test_summarize_aggregates_seeds_and_keeps_single_run_cis():
    rows = [run_row("d", "fails", "m", 1_000, s, v) for s, v in enumerate((0.30, 0.31, 0.35))]
    rows.append(run_row("d", "fails", "m", 10_000, 0, 0.40, actual_tokens=5.0, est_tokens=9.0))
    stats = plots.summarize(pd.DataFrame(rows)).set_index("n_train")

    assert stats.loc[1_000, "seeds"] == 3
    assert stats.loc[1_000, "mean"] == pytest.approx(0.32)
    assert stats.loc[1_000, ["low", "high"]].tolist() == pytest.approx([0.30, 0.35])  # min-max
    assert stats.loc[10_000, ["low", "high"]].tolist() == pytest.approx([0.39, 0.41])  # its CI
    assert stats.loc[10_000, "tokens"] == 5.0  # measured beats estimated
    assert stats.loc[10_000, "measured"]
    assert not stats.loc[1_000, "measured"]


def test_positives_count_each_seed_once():
    rows = [run_row("d", "fails", m, 1_000, 0, 0.3) | {"n_pos_train": 10} for m in ("a", "b", "c")]
    rows += [run_row("d", "fails", m, 1_000, 1, 0.3) | {"n_pos_train": 20} for m in ("a", "b")]
    counts = plots.positives_per_size(pd.DataFrame(rows))
    assert counts[("uniform", 1_000)] == 15  # mean over the two seeds, not over the five runs


def test_only_the_latest_attempt_of_a_run_counts():
    ok = run_row("d", "fails", "m", 1_000, 0, 0.3)
    failed = ok | {"status": "error", "metric_main": np.nan}
    assert len(plots.completed(pd.DataFrame([failed, ok]), "d", "fails")) == 1
    assert plots.completed(pd.DataFrame([ok, failed]), "d", "fails").empty


def test_nullable_integer_columns_become_floats(results):
    assert results["est_tokens"].dtype == "Int64"  # as advent.ledger.load_runs types it
    assert plots.reported(results)["est_tokens"].dtype == np.float64


@pytest.mark.parametrize(
    ("value", "label"),
    [
        (500, "500"),
        (10_000, "10k"),
        (30_000, "30k"),
        (999_999, "1M"),
        (1_500_000, "1.5M"),
        (9_734_112, "9.73M"),
        (10_000_000, "10M"),
    ],
)
def test_human_count(value, label):
    assert plots.human_count(value) == label


def test_text_wraps_at_spaces_only():
    text = "the rarest bucket gains most (+177% PR-AUC)"
    assert plots._fill(text, 40) == "the rarest bucket gains most (+177%\nPR-AUC)"


def test_human_seconds():
    labels = [plots.human_seconds(s) for s in (0.012, 42.3, 600, 5_400)]
    assert labels == ["12 ms", "42.3 s", "10 min", "1.5 h"]


def test_models_keep_their_colour_and_order():
    assert plots.model_style("tabpfn4")[1] == plots.SLOTS[0]  # the hero colour
    assert plots.model_style("brand_new") == plots.model_style("brand_new")
    assert plots.model_style("brand_new")[1] in plots.SLOTS[6:]
    order = plots.model_order(["prior", "zeta", "lightgbm", "tabpfn35", "tabpfn4"])
    assert order == ["tabpfn4", "tabpfn35", "lightgbm", "zeta", "prior"]


def test_pareto_front_keeps_points_no_cheaper_point_beats():
    cost = np.array([1.0, 2.0, 3.0, 4.0])
    quality = np.array([0.10, 0.05, 0.20, 0.15])
    assert plots._pareto_front(cost, quality, higher=True).tolist() == [0, 2]
    assert plots._pareto_front(cost, quality, higher=False).tolist() == [0, 1]


def test_reliability_bins_use_the_test_weights():
    pred = pd.DataFrame(
        {
            "y_pred": [0.1] * 10 + [0.9] * 10,
            "y_true": [1] + [0] * 9 + [1] * 9 + [0],
            "weight": 1.0,
        }
    )
    predicted, observed, ece = plots._reliability(pred)
    assert predicted.tolist() == pytest.approx([0.1, 0.9])
    assert observed.tolist() == pytest.approx([0.1, 0.9])
    assert ece == pytest.approx(0.0)
    pred.loc[0, "weight"] = 9.0  # the one positive among the low predictions now counts 9 times
    _, observed, ece = plots._reliability(pred)
    assert observed[0] == pytest.approx(0.5)
    assert ece == pytest.approx(18 * 0.4 / 28)


def test_quantile_buckets_are_labelled_by_their_ranges():
    edges, labels = plots._quantile_buckets(np.arange(1, 101, dtype=float))
    assert len(edges) == 6
    assert labels == ["≤ 20.8", "20.8–40.6", "40.6–60.4", "60.4–80.2", "> 80.2"]
    edges, labels = plots._quantile_buckets(np.full(10, 7.0))
    assert labels == ["all 7"]


def stats_rows(*cells: tuple[str, float, float, float]) -> pd.DataFrame:
    """summarize-like rows from (model, mean, low, high)."""
    return pd.DataFrame(
        [{"model": m, "mean": mean, "low": lo, "high": hi} for m, mean, lo, hi in cells]
    )


def test_clear_best_needs_an_interval_that_clears_all_others():
    clear = stats_rows(("a", 0.30, 0.28, 0.32), ("b", 0.25, 0.22, 0.27), ("c", 0.1, 0.1, 0.1))
    assert plots.clear_best(clear, "pr_auc")["model"] == "a"
    overlap = stats_rows(("a", 0.30, 0.26, 0.34), ("b", 0.25, 0.20, 0.27))
    assert plots.clear_best(overlap, "pr_auc") is None  # a higher mean alone names no winner
    lower = stats_rows(("a", 40.0, 39.0, 41.0), ("b", 45.0, 44.0, 46.0))
    assert plots.clear_best(lower, "rmse")["model"] == "a"
    no_ci = stats_rows(("a", 0.30, np.nan, np.nan), ("b", 0.25, np.nan, np.nan))
    assert plots.clear_best(no_ci, "pr_auc")["model"] == "a"  # the mean alone, as drawn
    assert plots.clear_best(clear.iloc[:1], "pr_auc") is None


def test_rarity_title_names_a_bucket_only_beyond_the_noise():
    labels = ["≤ 10", "10–100", "> 100"]
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, (3, plots.RARITY_BOOT))  # shared: the comparison is paired

    def stats(point: list[float], extra_noise: float = 0.0) -> dict[str, np.ndarray]:
        own = rng.normal(0, extra_noise, noise.shape) if extra_noise else 0.0
        return {"point": np.array(point), "boot": np.array(point)[:, None] + noise + own}

    small = stats([0.10, 0.20, 0.30])
    gains = stats([0.20, 0.21, 0.30])  # the rarest bucket doubles, far beyond the noise
    title = plots._rarity_title("tabpfn4", (1_000, 10_000), small, gains, labels, "pr_auc")
    assert title == "TabPFN-4, 1k → 10k rows: the rarest bucket gains most (+100% PR-AUC)"

    noisy = stats([0.20, 0.22, 0.30], extra_noise=0.2)  # same means, but the change is noise
    title = plots._rarity_title("tabpfn4", (1_000, 10_000), small, noisy, labels, "pr_auc")
    assert title.endswith("no bucket's PR-AUC changes beyond the noise")

    worse = stats([0.10, 0.10, 0.30])  # the middle bucket halves
    title = plots._rarity_title("lightgbm", (1_000, 10_000), small, worse, labels, "pr_auc")
    assert title == "LightGBM, 1k → 10k rows: the 10–100 bucket gets worse (-50% PR-AUC)"


def test_error_by_rarity_draws_paired_cis_on_the_runs_test_set(results):
    path = plots.error_by_rarity(results, "flights", "delay", "route_freq")
    assert "bootstrap CIs resampling day clusters" in svg_text(path)
    assert "TabPFN-4, 1k → 10k rows: " in svg_text(path)
    other = results.assign(data_version="another preparation")  # row ids would point elsewhere
    assert plots.error_by_rarity(other, "flights", "delay", "route_freq") is None


def test_context_says_when_runs_used_different_test_sets(results):
    sel = plots.completed(results, "flights", "delay")
    assert plots._context(sel, "flights", "delay").endswith(
        "the same 2,000 test rows for every run"
    )
    mixed = sel.assign(n_test=[2_000] * (len(sel) - 1) + [1_500])
    assert "1,500 to 2,000 test rows, not the same for all runs" in plots._context(
        mixed, "flights", "delay"
    )


def test_strategies_title_compares_strategies_not_models(results):
    # at 3k rows both models' "all positives" runs (0.40 ± 0.01) clear every uniform sample
    path = plots.strategies(results, "drives", "fails")
    text = " ".join(svg_text(path).split())
    assert "At 3k rows, “all positives + random negatives” scores" in text
    assert "ahead beyond the noise" not in text


def text_of(png) -> str:
    """The SVG's text with whitespace normalised (titles wrap)."""
    return " ".join(svg_text(png).split())


def test_the_tabpfn35_marker_says_limit_only_at_its_api_limit(results):
    rows = [run_row("big", "fails", "tabpfn35", plots.PREVIOUS_LIMIT, 0, 0.3)]
    rows += [run_row("big", "fails", "tabpfn4", n, 0, 0.35) for n in (1_000_000, 3_000_000)]
    curve = plots.learning_curve(pd.DataFrame(rows), "big", "fails")
    assert "TabPFN-3.5 limit" in svg_text(curve)


def test_figures_survive_a_task_with_only_the_baseline_completed(results):
    rows = [run_row("lone", "fails", "prior", n, 0, 0.01) for n in SIZES]
    rows += [run_row("lone", "fails", "lightgbm", 1_000, 0, np.nan, status="error")]
    paths = plots.make_all(pd.DataFrame(rows))  # no KeyError from an empty selection
    assert {p.stem for p in paths} <= {"learning_curve", "positives_in_context"}
    assert plots._with_predictions(pd.DataFrame(rows).iloc[:0]).columns.tolist() == RUN_COLUMNS


def test_strategies_are_compared_within_one_model(results):
    rows = [run_row("bb", "fails", "tabpfn4", 10_000, 0, 0.95)]  # uniform only, the best value
    for strategy, value in (("uniform", 0.6), ("case_control", 0.8), ("recent", 0.5)):
        row = run_row("bb", "fails", "lightgbm", 10_000, 0, value, strategy=strategy)
        rows.append(row | {"metric_main_ci_low": value - 0.02, "metric_main_ci_high": value + 0.02})
    text = text_of(plots.strategies(pd.DataFrame(rows), "bb", "fails"))
    assert "“all positives + random negatives” scores best for LightGBM" in text
    assert "“uniform random” scores best" not in text  # TabPFN-4's lead is not a strategy's


def test_pareto_marks_other_samples_on_the_same_front(results):
    text = text_of(plots.pareto(results, "drives", "fails"))
    assert "other samples" in text and "open diamonds" in text


def test_calibration_compares_tabpfn4_at_two_sizes_and_names_no_winner(results):
    plots.make_all()
    text = text_of(plots.figure_path("drives", "fails", "calibration"))
    assert "Calibration of TabPFN-4 at 1k and 10k training rows" in text
    assert "closest to the diagonal" not in text


def test_error_by_rarity_says_what_its_buckets_count(results):
    text = text_of(plots.error_by_rarity(results, "flights", "delay", "route_freq"))
    assert "flights on the route in the training pool" in text


def test_a_long_y_label_wraps_to_its_panel_height():
    fig, (ax,) = plots._figure(3.0)
    text = "flights on the route in the training pool (quantile buckets, rarest on top)"
    plots._fit_ylabel(fig, ax, text)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert "\n" in ax.get_ylabel()
    assert ax.get_ylabel().split() == text.split()
    label = ax.yaxis.label.get_window_extent(renderer)
    assert label.height <= ax.get_window_extent(renderer).height


def test_positives_in_context_counts_the_groups_behind_the_rows(results):
    runs = results.assign(n_pos_groups=results["n_pos_train"] // 4)
    text = text_of(plots.positives_in_context(runs, "drives", "fails"))
    assert "Positives in the training context: 10 rows from 2 groups at 1k" in text
    assert "Dashed: distinct groups" in text  # the note, whose lines the SVG keeps apart


def test_make_all_says_which_runs_have_no_saved_predictions(results, capsys):
    for path in plots.PREDICTIONS_DIR.glob("*tabpfn4*"):
        path.unlink()
    plots.make_all()
    assert "runs have no saved predictions" in capsys.readouterr().out


def test_predictions_of_another_attempt_do_not_count(results):
    import pyarrow as pa
    import pyarrow.parquet as pq

    row = results[(results["status"] == "ok") & (results["strategy"] == "uniform")].iloc[0]
    path = plots._prediction_path(row["run_id"])
    table = pq.read_table(path)
    stamp = b'{"timestamp_utc": "another attempt", "run_hash": "x"}'
    pq.write_table(table.replace_schema_metadata({plots.PRED_STAMP: stamp}), path)
    assert row["run_id"] not in set(plots._with_predictions(results)["run_id"])
    assert pa  # imported for the table above
