"""Metrics computation for classification and regression."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import label_binarize

from app.core.config import get_settings

settings = get_settings()


def _is_classification(task_type: str) -> bool:
    return "classification" in task_type


def compute_metrics(
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    model: Any = None,
    X: np.ndarray | None = None,
    cv_folds: int | None = None,
) -> dict[str, Any]:
    """Compute all metrics for a model run."""
    cv_folds = cv_folds or settings.default_cv_folds
    metrics: dict[str, Any] = {"task_type": task_type}

    if _is_classification(task_type):
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        metrics["precision"] = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
        metrics["f1"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
        metrics["classification_report"] = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

        if y_proba is not None:
            try:
                classes = np.unique(y_true)
                if len(classes) == 2:
                    metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
                else:
                    y_bin = label_binarize(y_true, classes=classes)
                    metrics["roc_auc"] = float(roc_auc_score(y_bin, y_proba, multi_class="ovr", average="weighted"))
                metrics["log_loss"] = float(log_loss(y_true, y_proba))
            except Exception:
                pass

        primary = metrics["f1"]
    else:
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["mse"] = float(mean_squared_error(y_true, y_pred))
        metrics["rmse"] = float(np.sqrt(metrics["mse"]))
        metrics["r2"] = float(r2_score(y_true, y_pred))
        n, p = len(y_true), X.shape[1] if X is not None else 1
        metrics["adjusted_r2"] = float(1 - (1 - metrics["r2"]) * (n - 1) / max(n - p - 1, 1))
        metrics["mape"] = float(mean_absolute_percentage_error(y_true, y_pred))
        metrics["median_ae"] = float(median_absolute_error(y_true, y_pred))
        metrics["explained_variance"] = float(explained_variance_score(y_true, y_pred))
        primary = metrics["r2"]

    metrics["primary_metric"] = primary
    metrics["primary_metric_name"] = "f1" if _is_classification(task_type) else "r2"

    if model is not None and X is not None:
        try:
            cv_scores = cross_val_score(model, X, y_true, cv=min(cv_folds, len(y_true)), n_jobs=-1)
            metrics["cv_mean"] = float(cv_scores.mean())
            metrics["cv_std"] = float(cv_scores.std())
        except Exception:
            pass

    return metrics


def measure_inference_time(model: Any, X: np.ndarray, n_runs: int = 100) -> float:
    """Measure average inference latency in milliseconds."""
    if len(X) == 0:
        return 0.0
    sample = X[: min(100, len(X))]
    # Warmup
    model.predict(sample)
    start = time.perf_counter()
    for _ in range(n_runs):
        model.predict(sample)
    elapsed_ms = (time.perf_counter() - start) / n_runs * 1000
    return round(elapsed_ms, 4)


def get_memory_usage_mb() -> float:
    """Current process memory usage in MB."""
    process = psutil.Process()
    return round(process.memory_info().rss / (1024 * 1024), 2)
