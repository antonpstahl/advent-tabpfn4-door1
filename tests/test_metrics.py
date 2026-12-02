import numpy as np
import pytest
from sklearn import metrics as skm

from advent.metrics import (
    PROBA_CLIP,
    bootstrap_ci,
    bootstrap_interval,
    bootstrap_samples,
    compute_metrics,
    prior_correction,
)
from advent.schema import CLASSIFICATION_METRICS, REGRESSION_METRICS


def classification_data(n: int = 3_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(np.int8)
    score = 1 / (1 + np.exp(-(rng.normal(size=n) + 1.5 * y - 2.5)))
    score[:20] = [0.0, 1.0] * 10  # extreme probabilities exercise the log-loss clipping
    return y, np.round(score, 2)  # rounding creates many tied scores


def regression_data(n: int = 3_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.normal(10, 5, n).astype(np.float32)
    return y, y + rng.normal(0, 2, n)


def sklearn_classification(y, p, w=None) -> dict[str, float]:
    fpr, tpr, _ = skm.roc_curve(y, p, sample_weight=w, drop_intermediate=False)
    return {
        "pr_auc": skm.average_precision_score(y, p, sample_weight=w),
        "roc_auc": skm.roc_auc_score(y, p, sample_weight=w),
        "log_loss": skm.log_loss(y, np.clip(p, PROBA_CLIP, 1 - PROBA_CLIP), sample_weight=w),
        "brier": skm.brier_score_loss(y, p, sample_weight=w),
        "recall_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
    }


def sklearn_regression(y, p, w=None) -> dict[str, float]:
    return {
        "rmse": skm.root_mean_squared_error(y, p, sample_weight=w),
        "mae": skm.mean_absolute_error(y, p, sample_weight=w),
        "r2": skm.r2_score(y, p, sample_weight=w),
    }


@pytest.mark.parametrize("weighted", [False, True])
def test_classification_matches_sklearn(weighted):
    y, p = classification_data()
    w = np.random.default_rng(1).uniform(0.1, 3, len(y)) if weighted else None
    ours = compute_metrics("classification", y, p, sample_weight=w)
    assert tuple(ours) == CLASSIFICATION_METRICS
    expected = sklearn_classification(y, p, w)
    for name in CLASSIFICATION_METRICS:
        assert ours[name] == pytest.approx(expected[name], rel=1e-10), name


@pytest.mark.parametrize("weighted", [False, True])
def test_regression_matches_sklearn(weighted):
    y, p = regression_data()
    w = np.random.default_rng(1).uniform(0.1, 3, len(y)) if weighted else None
    ours = compute_metrics("regression", y, p, sample_weight=w)
    assert tuple(ours) == REGRESSION_METRICS
    expected = sklearn_regression(y, p, w)
    for name in REGRESSION_METRICS:
        assert ours[name] == pytest.approx(expected[name], rel=1e-10), name


@pytest.mark.parametrize(
    ("task_type", "data"),
    [("classification", classification_data), ("regression", regression_data)],
)
def test_integer_weights_equal_duplicated_rows(task_type, data):
    y, p = data(n=2_000, seed=3)
    counts = np.random.default_rng(4).integers(0, 4, len(y))  # zeros drop rows
    weighted = compute_metrics(task_type, y, p, sample_weight=counts)
    duplicated = compute_metrics(task_type, np.repeat(y, counts), np.repeat(p, counts))
    for name, value in duplicated.items():
        assert weighted[name] == pytest.approx(value, rel=1e-10), name


def test_recall_at_fpr_takes_the_top_of_a_vertical_roc_segment():
    # 100 negatives: the one above 0.5 is exactly FPR 0.01; then a tie block of positives only.
    y = np.r_[np.zeros(100), np.ones(10)].astype(np.int8)
    p = np.r_[0.9, np.full(99, 0.1), np.full(10, 0.5)]
    assert compute_metrics("classification", y, p)["recall_at_1pct_fpr"] == 1.0


@pytest.mark.parametrize("label", [0, 1])
def test_one_class_targets_give_nan_ranking_metrics(label):
    y = np.full(50, label, dtype=np.int8)
    result = compute_metrics("classification", y, np.linspace(0.01, 0.99, 50))
    for name in ("pr_auc", "roc_auc", "recall_at_1pct_fpr"):
        assert np.isnan(result[name])
    assert np.isfinite(result["log_loss"]) and np.isfinite(result["brier"])


def test_constant_regression_target_gives_nan_r2():
    result = compute_metrics("regression", np.ones(10), np.linspace(0, 2, 10))
    assert np.isnan(result["r2"]) and result["rmse"] > 0


@pytest.mark.parametrize(
    ("task_type", "y", "p", "w", "message"),
    [
        ("classification", [0, 2, 1], [0.1, 0.2, 0.3], None, "y_true in"),
        ("classification", [0, 1, 1], [0.1, 1.2, 0.3], None, "probabilities"),
        ("regression", [0.0, 1.0], [0.0], None, "same length"),
        ("regression", [0.0, np.nan], [0.0, 1.0], None, "NaN"),
        ("regression", [0.0, 1.0], [0.0, 1.0], [1.0, -1.0], "non-negative"),
        ("ranking", [0.0, 1.0], [0.0, 1.0], None, "task type"),
    ],
)
def test_invalid_inputs(task_type, y, p, w, message):
    with pytest.raises(ValueError, match=message):
        compute_metrics(task_type, np.array(y), np.array(p), sample_weight=w)


def clustered(task_type: str, n_clusters: int = 60, size: int = 50, seed: int = 0):
    """Rows of a cluster share a random effect that the predictions do not know."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_clusters), size)
    signal = rng.normal(size=groups.size)
    shared = 2.5 * rng.normal(size=n_clusters)[groups]
    if task_type == "regression":
        return signal + shared + rng.normal(size=groups.size), signal, groups
    y = (rng.random(groups.size) < 1 / (1 + np.exp(-(signal + shared - 2)))).astype(np.int8)
    return y, 1 / (1 + np.exp(-(signal - 2))), groups


@pytest.mark.parametrize(
    ("task_type", "metric"),
    [("classification", "pr_auc"), ("classification", "log_loss"), ("regression", "rmse")],
)
def test_cluster_bootstrap_contains_estimate_and_is_wider(task_type, metric):
    y, p, groups = clustered(task_type)
    point = compute_metrics(task_type, y, p)[metric]
    iid = bootstrap_ci(task_type, metric, y, p, n_boot=400, seed=1)
    cluster = bootstrap_ci(task_type, metric, y, p, groups=groups, n_boot=400, seed=1)
    assert iid[0] <= point <= iid[1]
    assert cluster[0] <= point <= cluster[1]
    assert cluster[1] - cluster[0] > 1.5 * (iid[1] - iid[0])


def test_bootstrap_regression_with_weights_and_string_groups():
    y, p = regression_data(n=1_000)
    w = np.random.default_rng(2).uniform(0.5, 2, len(y))
    groups = np.array([f"day-{i % 31}" for i in range(len(y))], dtype=object)
    point = compute_metrics("regression", y, p, sample_weight=w)["rmse"]
    low, high = bootstrap_ci("regression", "rmse", y, p, sample_weight=w, groups=groups, n_boot=300)
    assert low < point < high
    again = bootstrap_ci("regression", "rmse", y, p, sample_weight=w, groups=groups, n_boot=300)
    assert (low, high) == again


def test_bootstrap_alpha_narrows_the_interval():
    y, p = classification_data(n=2_000)
    wide = bootstrap_ci("classification", "roc_auc", y, p, n_boot=300, alpha=0.05)
    narrow = bootstrap_ci("classification", "roc_auc", y, p, n_boot=300, alpha=0.5)
    assert wide[0] < narrow[0] < narrow[1] < wide[1]


def test_bootstrap_ignores_resamples_without_both_classes():
    y = np.r_[1, np.zeros(39)].astype(np.int8)  # a resample misses the positive ~37% of the time
    p = np.linspace(0.9, 0.1, 40)
    low, high = bootstrap_ci("classification", "pr_auc", y, p, n_boot=200)
    assert low == high == 1.0
    assert np.isnan(bootstrap_ci("classification", "pr_auc", np.zeros(5), np.ones(5) / 2)[0])


def test_bootstrap_rejects_bad_arguments():
    y, p = classification_data(n=100)
    with pytest.raises(ValueError, match="Unknown classification metric"):
        bootstrap_ci("classification", "rmse", y, p)
    with pytest.raises(ValueError, match="alpha"):
        bootstrap_ci("classification", "pr_auc", y, p, alpha=1.0)
    with pytest.raises(ValueError, match="groups"):
        bootstrap_ci("classification", "pr_auc", y, p, groups=np.arange(99))


def test_prior_correction_identity_known_value_and_round_trip():
    p = np.linspace(0, 1, 101)
    np.testing.assert_array_equal(prior_correction(p, 0.2, 0.2), p)
    # A model trained on a 50/50 sample says 0.5 where the pool prevalence (1%) is the truth.
    assert prior_correction(np.array([0.5]), 0.01, 0.5)[0] == pytest.approx(0.01)
    corrected = prior_correction(p, 0.003, 0.4)
    assert np.all(np.diff(corrected) > 0) and corrected[0] == 0 and corrected[-1] == 1
    np.testing.assert_allclose(prior_correction(corrected, 0.4, 0.003), p, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(("pool", "sample"), [(0.0, 0.5), (0.1, 1.0), (-0.1, 0.5)])
def test_prior_correction_rejects_degenerate_prevalences(pool, sample):
    with pytest.raises(ValueError, match="Prevalences"):
        prior_correction(np.array([0.5]), pool, sample)


def test_bootstrap_samples_are_paired_and_match_bootstrap_ci():
    y, p, groups = clustered("regression")
    worse = p + np.random.default_rng(5).normal(0, 1, len(p))
    samples = bootstrap_samples("regression", "rmse", y, [p, worse, p], groups=groups, n_boot=300)
    assert samples.shape == (3, 300)
    np.testing.assert_array_equal(samples[0], samples[2])  # same resamples for every vector
    ci = bootstrap_ci("regression", "rmse", y, p, groups=groups, n_boot=300, alpha=0.1)
    assert ci == tuple(np.quantile(samples[0], [0.05, 0.95]))
    differences = samples[1] - samples[0]  # paired: much tighter than the two intervals
    assert np.ptp(differences) < 0.5 * (np.ptp(samples[0]) + np.ptp(samples[1]))
    assert (differences > 0).all()


def test_bootstrap_samples_mark_undefined_resamples_nan():
    y = np.r_[1, np.zeros(39)].astype(np.int8)
    samples = bootstrap_samples("classification", "pr_auc", y, [np.linspace(0.9, 0.1, 40)])
    assert np.isnan(samples).any() and (samples[~np.isnan(samples)] == 1.0).all()
    with pytest.raises(ValueError, match="at least one"):
        bootstrap_samples("classification", "pr_auc", y, [])


def test_bootstrap_interval_returns_the_ci_and_the_replicates_behind_it():
    y, p, groups = clustered("classification")
    low, high, samples = bootstrap_interval(
        "classification", "pr_auc", y, p, groups=groups, n_boot=200, alpha=0.1, seed=3
    )
    assert (low, high) == bootstrap_ci(
        "classification", "pr_auc", y, p, groups=groups, n_boot=200, alpha=0.1, seed=3
    )
    expected = bootstrap_samples(
        "classification", "pr_auc", y, [p], groups=groups, n_boot=200, seed=3
    )
    np.testing.assert_array_equal(samples, expected[0])  # saved per run: paired comparisons
    with pytest.raises(ValueError, match="alpha"):
        bootstrap_interval("classification", "pr_auc", y, p, alpha=1.5)
