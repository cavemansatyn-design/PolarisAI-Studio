"""Model training engine with pipeline persistence."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.metrics_service import compute_metrics, get_memory_usage_mb, measure_inference_time
from app.services.model_registry import get_model_registry, list_available_models
from app.services.preprocessing_service import PreprocessingPipelineBuilder

logger = get_logger(__name__)
settings = get_settings()


class TrainingEngine:
    """Trains ML models with preprocessing pipelines and persists artifacts."""

    def __init__(self) -> None:
        self.preprocessor_builder = PreprocessingPipelineBuilder()
        self.models_dir = settings.resolve_path(settings.models_dir)

    def train_single(
        self,
        df: pd.DataFrame,
        target: str,
        task_type: str,
        model_name: str,
        experiment_id: str,
        test_size: float = 0.2,
        hyperparams: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Train a single model and return run metadata."""
        logger.info("Training %s for experiment %s", model_name, experiment_id)

        registry = get_model_registry(task_type)
        if model_name not in registry:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(registry.keys())}")

        X_raw, y, _ = self.preprocessor_builder.prepare_xy(df, target)
        X_train, X_test, y_train, y_test = train_test_split(
            X_raw, y, test_size=test_size, random_state=settings.random_state,
            stratify=y if "classification" in task_type else None,
        )

        preprocessor, prep_meta = self.preprocessor_builder.build(df, target)
        estimator = registry[model_name]()
        if hyperparams:
            estimator.set_params(**hyperparams)

        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])

        mem_before = get_memory_usage_mb()
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_time = round(time.perf_counter() - start, 4)
        mem_after = get_memory_usage_mb()

        X_test_transformed = pipeline.named_steps["preprocessor"].transform(X_test)
        y_pred = pipeline.predict(X_test)
        y_proba = None
        if hasattr(pipeline.named_steps["model"], "predict_proba"):
            try:
                y_proba = pipeline.named_steps["model"].predict_proba(X_test_transformed)
            except Exception:
                pass

        metrics = compute_metrics(
            task_type, np.array(y_test), y_pred, y_proba,
            model=pipeline, X=X_test_transformed,
        )
        metrics["training_time_sec"] = training_time
        metrics["inference_time_ms"] = measure_inference_time(pipeline, X_test)
        metrics["memory_usage_mb"] = round(mem_after - mem_before, 2)
        metrics["feature_count"] = X_test_transformed.shape[1]
        metrics["dataset_size"] = len(df)

        run_id = str(uuid4())
        artifact_path = self.models_dir / experiment_id / f"{run_id}_{model_name}.joblib"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": pipeline, "metadata": prep_meta, "task_type": task_type, "target": target}, artifact_path)
        model_size = artifact_path.stat().st_size

        param_count = sum(
            np.prod(v.shape) for v in pipeline.named_steps["model"].__dict__.get("coef_", [[]])
            if hasattr(v, "shape")
        ) or getattr(pipeline.named_steps["model"], "n_features_in_", 0)

        return {
            "run_id": run_id,
            "model_name": model_name,
            "model_type": task_type,
            "status": "completed",
            "metrics": metrics,
            "hyperparams": hyperparams or {},
            "artifact_path": str(artifact_path),
            "training_time_sec": training_time,
            "inference_time_ms": metrics["inference_time_ms"],
            "model_size_bytes": model_size,
            "param_count": param_count,
        }

    def train_all(
        self,
        df: pd.DataFrame,
        target: str,
        task_type: str,
        experiment_id: str,
        models: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Train all (or selected) models for an experiment."""
        available = models or list_available_models(task_type)
        results = []
        for name in available:
            try:
                result = self.train_single(df, target, task_type, name, experiment_id)
                results.append(result)
            except Exception as exc:
                logger.error("Failed to train %s: %s", name, exc)
                results.append({
                    "run_id": str(uuid4()),
                    "model_name": name,
                    "model_type": task_type,
                    "status": "failed",
                    "metrics": {"error": str(exc)},
                    "hyperparams": {},
                    "artifact_path": None,
                    "training_time_sec": None,
                    "inference_time_ms": None,
                    "model_size_bytes": None,
                })
        return results
