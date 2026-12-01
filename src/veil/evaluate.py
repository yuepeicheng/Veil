"""Metrics, threshold choice, and calibration (M3).

Accuracy is reported only for contrast: about 26% of reviews are spoilers, so a
model that blurs nothing is already ~74% accurate. The headline numbers are
precision-recall AUC and F1 at a threshold chosen on the validation set.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Threshold that maximises F1 on the given (validation) data."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # precision/recall have one more entry than thresholds (the final point).
    p, r = precision[:-1], recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return float(thresholds[int(np.argmax(f1))])


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """Weighted mean |observed rate - mean predicted| over equal-width bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(proba, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - proba[mask].mean())
    return float(ece)


def reliability_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(proba, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        rows.append({
            "bin_low": float(edges[b]),
            "bin_high": float(edges[b + 1]),
            "n": int(mask.sum()),
            "mean_predicted": float(proba[mask].mean()) if mask.any() else float("nan"),
            "observed_rate": float(y_true[mask].mean()) if mask.any() else float("nan"),
        })
    return rows


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    """All headline metrics at one threshold."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    return {
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float((pred == y_true).mean()),
        "blur_rate": float(pred.mean()),
        "brier": float(brier_score_loss(y_true, proba)),
        "ece": expected_calibration_error(y_true, proba),
    }


def trivial_baselines(y_true: np.ndarray) -> dict[str, float]:
    """What you get without a model: useful context for every other number."""
    y_true = np.asarray(y_true).astype(int)
    prevalence = float(y_true.mean())
    return {
        "accuracy_blur_nothing": 1.0 - prevalence,
        "pr_auc_random": prevalence,
        "f1_blur_everything": 2 * prevalence / (1 + prevalence),
    }
