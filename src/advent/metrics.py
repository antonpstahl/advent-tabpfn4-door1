"""Metrics, (cluster) bootstrap confidence intervals and prior correction.

compute_metrics(task_type, y_true, y_pred, sample_weight=None) -> dict[str, float]
    classification (y_pred = P(y=1)): pr_auc (weighted average precision), roc_auc, log_loss
        (probabilities clipped to [1e-7, 1 - 1e-7]), brier, recall_at_1pct_fpr (weighted ROC
        curve, interpolated at FPR = 0.01). Metrics undefined for one-class y_true are NaN.
    regression: rmse, mae, r2 (all weighted).
    Keys: exactly schema.CLASSIFICATION_METRICS or schema.REGRESSION_METRICS.

bootstrap_ci(task_type, metric, y_true, y_pred, sample_weight=None, groups=None, n_boot=1000,
             alpha=0.05, seed=0) -> tuple[float, float]
    Percentile interval. With `groups`, whole groups are resampled (cluster bootstrap): group
    multiplicities become row weights, so rows are never duplicated and 1e5-1e6 test rows stay
    fast.
bootstrap_interval(... same arguments ...) -> tuple[float, float, np.ndarray]
    bootstrap_ci's interval and the n_boot replicates behind it.
bootstrap_samples(task_type, metric, y_true, preds, sample_weight=None, groups=None,
                  n_boot=1000, seed=0) -> np.ndarray (len(preds), n_boot)
    The metric of several prediction vectors on the same resamples (NaN where undefined), for
    paired comparisons: the CI of a difference comes from the differences per resample.

prior_correction(p, pool_prevalence, sample_prevalence) -> np.ndarray
    Bayes correction of probabilities from a model trained at sample_prevalence back to
    pool_prevalence (identity if both are equal).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .schema import CLASSIFICATION_METRICS, REGRESSION_METRICS, TASK_TYPES

PROBA_CLIP = 1e-7  # log_loss clips probabilities to [PROBA_CLIP, 1 - PROBA_CLIP]
TARGET_FPR = 0.01  # recall_at_1pct_fpr


def compute_metrics(
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """All metrics of the task type, weighted by sample_weight (default: 1 per row)."""
    scorer = _make_scorer(task_type, y_true, y_pred)
    weight = scorer.align(_weights(sample_weight, scorer.size))
    return {metric: scorer(metric, weight) for metric in scorer.metrics}


def bootstrap_ci(
    task_type: str,
    metric: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval of one metric; resamples rows, or whole groups if given.

    A resample draws as many units (rows or groups) with replacement as there are; a unit drawn
    k times gets k times its sample weight. Resamples in which the metric is undefined (one
    class only) are left out; (nan, nan) if that is all of them.
    """
    low, high, _ = bootstrap_interval(
        task_type, metric, y_true, y_pred, sample_weight, groups, n_boot, alpha, seed
    )
    return low, high


def bootstrap_interval(
    task_type: str,
    metric: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    """bootstrap_ci's (low, high) and the n_boot replicates it came from (NaN: undefined)."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    (samples,) = bootstrap_samples(
        task_type, metric, y_true, [y_pred], sample_weight, groups, n_boot, seed
    )
    stats = samples[~np.isnan(samples)]
    if stats.size == 0:
        return float("nan"), float("nan"), samples
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high), samples


def bootstrap_samples(
    task_type: str,
    metric: str,
    y_true: np.ndarray,
    preds: Sequence[np.ndarray],
    sample_weight: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """The metric of each prediction vector in preds on the same n_boot resamples.

    Returns shape (len(preds), n_boot), NaN where the metric is undefined. Resamples as in
    bootstrap_ci (the same ones for the same seed), shared by all predictions, so that the
    differences between two rows are a paired bootstrap of the difference.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    scorers = [_make_scorer(task_type, y_true, pred) for pred in preds]
    if not scorers:
        raise ValueError("preds must hold at least one prediction vector")
    if metric not in scorers[0].metrics:
        known = list(scorers[0].metrics)
        raise ValueError(f"Unknown {task_type} metric {metric!r}; known: {known}")
    size = scorers[0].size
    weight = _weights(sample_weight, size)
    if groups is None:
        units, n_units = np.arange(size), size
    else:
        units, n_units = _group_codes(groups, size)
    aligned = [(scorer, scorer.align(units), scorer.align(weight)) for scorer in scorers]
    rng = np.random.default_rng(seed)
    stats = np.empty((len(scorers), n_boot))
    for b in range(n_boot):
        multiplicity = np.bincount(rng.integers(n_units, size=n_units), minlength=n_units)
        for k, (scorer, unit, w) in enumerate(aligned):
            stats[k, b] = scorer(metric, multiplicity[unit] * w)
    return stats


def prior_correction(p: np.ndarray, pool_prevalence: float, sample_prevalence: float) -> np.ndarray:
    """p' = p*a / (p*a + (1-p)*b) with a = pool/sample and b = (1-pool)/(1-sample) prevalence."""
    if not (0 < pool_prevalence < 1 and 0 < sample_prevalence < 1):
        raise ValueError(
            f"Prevalences must be in (0, 1), got pool {pool_prevalence} and sample "
            f"{sample_prevalence}"
        )
    p = np.asarray(p, dtype=np.float64)
    if pool_prevalence == sample_prevalence:
        return p.copy()
    a = pool_prevalence / sample_prevalence
    b = (1 - pool_prevalence) / (1 - sample_prevalence)
    return p * a / (p * a + (1 - p) * b)


# ---------------------------------------------------------------------------------------------
# Weighted metrics for fixed predictions and varying weights
#
# Everything that does not depend on the weights is computed once per (y_true, y_pred), so a
# bootstrap resample costs a few O(n) passes instead of a sort. Weight vectors must be in the
# scorer's row order: scorer.align(values) reorders any per-row array.
# ---------------------------------------------------------------------------------------------
class _RegressionScorer:
    metrics = REGRESSION_METRICS

    def __init__(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        self.size = y_true.size
        self._y = y_true
        self._sq_err = (y_pred - y_true) ** 2
        self._abs_err = np.abs(y_pred - y_true)

    def align(self, values: np.ndarray) -> np.ndarray:
        return values

    def __call__(self, metric: str, w: np.ndarray) -> float:
        total = w.sum()
        if metric == "rmse":
            return float(np.sqrt(np.dot(w, self._sq_err) / total))
        if metric == "mae":
            return float(np.dot(w, self._abs_err) / total)
        # r2; undefined for a constant target
        mean = np.dot(w, self._y) / total
        ss_tot = np.dot(w, (self._y - mean) ** 2)
        return float(1 - np.dot(w, self._sq_err) / ss_tot) if ss_tot > 0 else float("nan")


class _ClassificationScorer:
    """Rows sorted by descending score; tied scores form one threshold of the ROC/PR curves."""

    metrics = CLASSIFICATION_METRICS

    def __init__(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        self.size = y_true.size
        self._order = np.argsort(y_pred, kind="stable")[::-1]
        score = y_pred[self._order]
        self._y = y_true[self._order]
        self._last_of_tie = np.flatnonzero(np.append(score[1:] != score[:-1], True))
        p = np.clip(score, PROBA_CLIP, 1 - PROBA_CLIP)
        self._log_loss = -(self._y * np.log(p) + (1 - self._y) * np.log1p(-p))
        self._sq_err = (score - self._y) ** 2

    def align(self, values: np.ndarray) -> np.ndarray:
        return values[self._order]

    def __call__(self, metric: str, w: np.ndarray) -> float:
        if metric == "log_loss":
            return float(np.dot(w, self._log_loss) / w.sum())
        if metric == "brier":
            return float(np.dot(w, self._sq_err) / w.sum())
        # Weighted true and false positives above each threshold, highest threshold first.
        w_pos = w * self._y
        tp = np.cumsum(w_pos)[self._last_of_tie]
        fp = np.cumsum(w - w_pos)[self._last_of_tie]
        if tp[-1] <= 0 or fp[-1] <= 0:
            return float("nan")  # one class only: ranking metrics are undefined
        if metric == "pr_auc":  # sum over thresholds of (recall gain) * precision, like sklearn
            flagged = tp + fp
            precision = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
            return float(np.dot(np.diff(tp, prepend=0.0), precision) / tp[-1])
        tpr = np.append(0.0, tp / tp[-1])
        fpr = np.append(0.0, fp / fp[-1])
        if metric == "roc_auc":  # trapezoidal area, so tied scores count half
            return float(np.dot(np.diff(fpr), tpr[1:] + tpr[:-1]) / 2)
        # recall_at_1pct_fpr: linear interpolation on the ROC curve; where the curve is vertical
        # at exactly TARGET_FPR, its top. fpr[-1] == 1 > TARGET_FPR, so j + 1 exists.
        j = np.searchsorted(fpr, TARGET_FPR, side="right") - 1
        if fpr[j] == TARGET_FPR:
            return float(tpr[j])
        step = (TARGET_FPR - fpr[j]) / (fpr[j + 1] - fpr[j])
        return float(tpr[j] + step * (tpr[j + 1] - tpr[j]))


def _make_scorer(
    task_type: str, y_true: np.ndarray, y_pred: np.ndarray
) -> _RegressionScorer | _ClassificationScorer:
    if task_type not in TASK_TYPES:
        raise ValueError(f"Unknown task type {task_type!r}; known: {list(TASK_TYPES)}")
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1-d arrays of the same length")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("y_true and y_pred must not contain NaN or infinite values")
    if task_type == "regression":
        return _RegressionScorer(y_true, y_pred)
    if not np.isin(y_true, (0.0, 1.0)).all():
        raise ValueError("classification metrics need y_true in {0, 1}")
    if ((y_pred < 0) | (y_pred > 1)).any():
        raise ValueError("classification metrics need probabilities y_pred in [0, 1]")
    return _ClassificationScorer(y_true, y_pred)


def _weights(sample_weight: np.ndarray | None, size: int) -> np.ndarray:
    if sample_weight is None:
        return np.ones(size)
    weight = np.asarray(sample_weight, dtype=np.float64)
    if weight.shape != (size,):
        raise ValueError(f"sample_weight must have {size:,} entries, got shape {weight.shape}")
    if not np.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0:
        raise ValueError("sample_weight must be finite and non-negative with a positive sum")
    return weight


def _group_codes(groups: np.ndarray, size: int) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(groups)
    if len(codes) != size:
        raise ValueError(f"groups must have {size:,} entries, got {len(codes):,}")
    if (codes < 0).any():
        raise ValueError("groups must not contain missing values")
    return codes, len(uniques)
