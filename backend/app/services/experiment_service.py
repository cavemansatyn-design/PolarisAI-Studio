"""Experiment orchestration service."""

from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.models.db_models import Experiment, ModelRun
from app.repositories.experiment_repository import ExperimentRepository
from app.services.benchmark_service import BenchmarkEngine
from app.services.dataset_service import DatasetService
from app.services.training_service import TrainingEngine
from app.services.tuning_service import TuningService

logger = get_logger(__name__)


class ExperimentService:
    """Orchestrates ML experiments end-to-end."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = ExperimentRepository(db)
        self.dataset_service = DatasetService(db)
        self.training_engine = TrainingEngine()
        self.benchmark_engine = BenchmarkEngine()
        self.tuning_service = TuningService()

    def create(
        self,
        name: str,
        dataset_id: str,
        target_column: str,
        description: str | None = None,
        models: list[str] | None = None,
        enable_tuning: bool = False,
        tuning_trials: int = 50,
    ) -> Experiment:
        dataset = self.dataset_service.get(dataset_id)
        profile = dataset.profile_json or {}
        task_type = profile.get("task_type") or "classification"

        experiment = Experiment(
            name=name,
            description=description,
            dataset_id=dataset_id,
            status="pending",
            config_json={
                "target_column": target_column,
                "task_type": task_type,
                "models": models,
                "enable_tuning": enable_tuning,
                "tuning_trials": tuning_trials,
            },
        )
        return self.repo.create(experiment)

    def get(self, experiment_id: str) -> Experiment:
        exp = self.repo.get_by_id(experiment_id)
        if not exp:
            raise NotFoundError(f"Experiment '{experiment_id}' not found")
        return exp

    def list_experiments(self) -> list[Experiment]:
        return self.repo.list_all()

    async def run_experiment(self, experiment_id: str) -> Experiment:
        """Execute training pipeline for an experiment."""
        experiment = self.get(experiment_id)
        config = experiment.config_json or {}
        target = config["target_column"]
        task_type = config.get("task_type", "classification")
        models = config.get("models")
        enable_tuning = config.get("enable_tuning", False)

        experiment.status = "running"
        self.repo.update(experiment)

        df = self.dataset_service.get_dataframe(experiment.dataset_id)

        try:
            if enable_tuning and models and len(models) == 1:
                from app.services.preprocessing_service import PreprocessingPipelineBuilder
                builder = PreprocessingPipelineBuilder()
                X, y, _ = builder.prepare_xy(df, target)
                preprocessor, _ = builder.build(df, target)
                X_transformed = preprocessor.fit_transform(X)
                tune_result = self.tuning_service.tune(
                    models[0], task_type, X_transformed, y,
                    n_trials=config.get("tuning_trials", 50),
                )
                results = [
                    self.training_engine.train_single(
                        df, target, task_type, models[0], experiment_id,
                        hyperparams=tune_result["best_params"],
                    )
                ]
            else:
                results = self.training_engine.train_all(
                    df, target, task_type, experiment_id, models,
                )

            benchmark = self.benchmark_engine.benchmark(results, task_type)

            for run_data in benchmark["runs"]:
                run = ModelRun(
                    id=run_data.get("run_id", run_data.get("id")),
                    experiment_id=experiment_id,
                    model_name=run_data["model_name"],
                    model_type=run_data.get("model_type", task_type),
                    status=run_data["status"],
                    metrics_json=run_data.get("metrics"),
                    hyperparams_json=run_data.get("hyperparams"),
                    artifact_path=run_data.get("artifact_path"),
                    training_time_sec=run_data.get("training_time_sec"),
                    inference_time_ms=run_data.get("inference_time_ms"),
                    model_size_bytes=run_data.get("model_size_bytes"),
                    rank=run_data.get("rank"),
                    medal=run_data.get("medal"),
                )
                self.repo.add_run(run)

            experiment.status = "completed"
            if experiment.config_json:
                experiment.config_json["benchmark"] = {
                    "highlights": benchmark["highlights"],
                    "leaderboard": benchmark["leaderboard"],
                }
        except Exception as exc:
            logger.error("Experiment failed: %s", exc)
            experiment.status = "failed"
            if experiment.config_json:
                experiment.config_json["error"] = str(exc)

        return self.repo.update(experiment)

    def get_runs(self, experiment_id: str) -> list[ModelRun]:
        self.get(experiment_id)
        return self.repo.get_runs(experiment_id)

    def get_benchmark(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        runs = self.get_runs(experiment_id)
        config = experiment.config_json or {}
        task_type = config.get("task_type", "classification")

        run_dicts = [
            {
                "run_id": r.id,
                "model_name": r.model_name,
                "status": r.status,
                "metrics": r.metrics_json,
                "training_time_sec": r.training_time_sec,
                "inference_time_ms": r.inference_time_ms,
                "model_size_bytes": r.model_size_bytes,
                "rank": r.rank,
                "medal": r.medal,
            }
            for r in runs
        ]
        return self.benchmark_engine.benchmark(run_dicts, task_type)
