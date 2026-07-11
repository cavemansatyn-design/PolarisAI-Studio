"""Dataset profiling service — automatic EDA and health scoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.core.logging import get_logger

logger = get_logger(__name__)

def infer_column_type(series: pd.Series) -> str:
    """Classify a column as id, datetime, text, categorical, or continuous."""
    if series.isna().all():
        return "unknown"
    if series.nunique() == len(series) and series.nunique() > 10:
        return "id"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_string_dtype(series) and series.astype(str).str.len().mean() > 20:
        return "text"
    if pd.api.types.is_numeric_dtype(series):
        cardinality_ratio = series.nunique() / max(len(series), 1)
        if pd.api.types.is_integer_dtype(series) and series.nunique() <= 20 and cardinality_ratio < 0.05:
            return "categorical"
        return "continuous"
    return "categorical"


def infer_task_type(df: pd.DataFrame, target: str) -> str:
    """Infer classification (binary/multiclass) or regression from target column."""
    y = df[target]
    n_unique = y.nunique()
    if not pd.api.types.is_numeric_dtype(y):
        return "binary_classification" if n_unique == 2 else "multiclass_classification"
    if n_unique == 2:
        return "binary_classification"
    if n_unique <= 20:
        return "multiclass_classification"
    return "regression"


def compute_health_score(df: pd.DataFrame) -> tuple[float, float, list[str]]:
    """Compute dataset health and quality scores with recommendations."""
    recommendations: list[str] = []
    score = 100.0

    missing_pct = df.isnull().mean().mean() * 100
    if missing_pct > 0:
        score -= min(missing_pct * 2, 30)
        recommendations.append(f"Missing values detected ({missing_pct:.1f}% overall). Consider imputation.")

    dup_pct = df.duplicated().mean() * 100
    if dup_pct > 0:
        score -= min(dup_pct, 15)
        recommendations.append(f"Duplicate rows found ({dup_pct:.1f}%). Consider deduplication.")

    if len(df) < 100:
        score -= 10
        recommendations.append("Small dataset (<100 rows). Results may not generalize well.")

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        score -= len(constant_cols) * 3
        recommendations.append(f"Constant columns detected: {', '.join(constant_cols)}.")

    quality = max(0, min(100, score))
    health = quality * 0.9 + (10 if len(df.columns) >= 3 else 0)
    health = max(0, min(100, health))

    if not recommendations:
        recommendations.append("Dataset looks healthy. Ready for modeling.")

    return round(health, 2), round(quality, 2), recommendations


class DatasetProfiler:
    """Profiles uploaded datasets with automatic column and task detection."""

    def profile(self, df: pd.DataFrame, target_column: str | None = None) -> dict[str, Any]:
        """Generate a full dataset profile."""
        logger.info("Profiling dataset: %d rows, %d columns", len(df), len(df.columns))

        columns = []
        for col in df.columns:
            series = df[col]
            col_type = infer_column_type(series)
            columns.append(
                {
                    "name": col,
                    "dtype": str(series.dtype),
                    "column_type": col_type,
                    "missing_count": int(series.isnull().sum()),
                    "missing_pct": round(float(series.isnull().mean() * 100), 2),
                    "unique_count": int(series.nunique(dropna=True)),
                    "sample_values": series.dropna().head(5).tolist(),
                    "skewness": round(float(series.skew()), 4) if pd.api.types.is_numeric_dtype(series) else None,
                    "kurtosis": round(float(series.kurtosis()), 4) if pd.api.types.is_numeric_dtype(series) else None,
                    "variance": round(float(series.var()), 4) if pd.api.types.is_numeric_dtype(series) else None,
                }
            )

        task_type = None
        if target_column and target_column in df.columns:
            task_type = infer_task_type(df, target_column)

        health_score, quality_score, recommendations = compute_health_score(df)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        correlations = None
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            correlations = {
                "columns": numeric_cols,
                "matrix": corr.round(4).values.tolist(),
            }

        return {
            "row_count": len(df),
            "column_count": len(df.columns),
            "health_score": health_score,
            "quality_score": quality_score,
            "task_type": task_type,
            "target_column": target_column,
            "columns": columns,
            "recommendations": recommendations,
            "correlations": correlations,
            "duplicate_count": int(df.duplicated().sum()),
            "missing_total": int(df.isnull().sum().sum()),
        }
