"""Model deployment service — REST endpoint management."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import pandas as pd
from sqlalchemy.orm import Session

from app.core.exceptions import DeploymentError, NotFoundError
from app.core.logging import get_logger
from app.models.db_models import Deployment
from app.repositories.deployment_repository import DeploymentRepository
from app.repositories.experiment_repository import ExperimentRepository

logger = get_logger(__name__)

# In-memory model cache for deployed endpoints
_deployed_models: dict[str, dict[str, Any]] = {}


class DeploymentService:
    """Manages one-click model deployment as REST endpoints."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = DeploymentRepository(db)
        self.experiment_repo = ExperimentRepository(db)

    def deploy(self, name: str, model_run_id: str) -> Deployment:
        """Deploy a trained model as a REST endpoint."""
        run = self.experiment_repo.get_run_by_id(model_run_id)
        if not run:
            raise NotFoundError(f"Model run '{model_run_id}' not found")
        if not run.artifact_path or not Path(run.artifact_path).exists():
            raise DeploymentError("Model artifact not found")

        existing = self.repo.get_by_name(name)
        if existing:
            raise DeploymentError(f"Deployment name '{name}' already exists")

        artifact = joblib.load(run.artifact_path)
        endpoint_path = f"/predict/{name}"

        deployment = Deployment(
            id=str(uuid4()),
            name=name,
            model_run_id=model_run_id,
            endpoint_path=endpoint_path,
            status="active",
            version="1.0.0",
        )
        deployment = self.repo.create(deployment)

        _deployed_models[name] = {
            "pipeline": artifact["pipeline"],
            "metadata": artifact.get("metadata", {}),
            "task_type": artifact.get("task_type"),
            "target": artifact.get("target"),
            "model_name": run.model_name,
            "deployment_id": deployment.id,
            "version": deployment.version,
        }

        logger.info("Deployed model '%s' at %s", name, endpoint_path)
        return deployment

    def predict(self, name: str, features: dict[str, Any]) -> dict[str, Any]:
        """Run inference on a deployed model."""
        if name not in _deployed_models:
            deployment = self.repo.get_by_name(name)
            if not deployment:
                raise NotFoundError(f"Deployment '{name}' not found")
            run = self.experiment_repo.get_run_by_id(deployment.model_run_id)
            if run and run.artifact_path:
                artifact = joblib.load(run.artifact_path)
                _deployed_models[name] = {
                    "pipeline": artifact["pipeline"],
                    "model_name": run.model_name,
                    "deployment_id": deployment.id,
                    "version": deployment.version,
                }
            else:
                raise DeploymentError(f"Model for deployment '{name}' not loaded")

        cached = _deployed_models[name]
        pipeline = cached["pipeline"]

        start = time.perf_counter()
        df = pd.DataFrame([features])
        prediction = pipeline.predict(df)[0]
        latency_ms = round((time.perf_counter() - start) * 1000, 4)

        probabilities = None
        confidence = None
        if hasattr(pipeline.named_steps["model"], "predict_proba"):
            try:
                proba = pipeline.named_steps["model"].predict_proba(
                    pipeline.named_steps["preprocessor"].transform(df)
                )[0]
                classes = pipeline.named_steps["model"].classes_
                probabilities = {str(c): round(float(p), 4) for c, p in zip(classes, proba, strict=False)}
                confidence = round(float(max(proba)), 4)
            except Exception:
                pass

        # Update stats
        deployment = self.repo.get_by_name(name)
        if deployment:
            n = deployment.request_count + 1
            prev_avg = deployment.avg_latency_ms or latency_ms
            deployment.request_count = n
            deployment.avg_latency_ms = round((prev_avg * (n - 1) + latency_ms) / n, 4)
            self.repo.update(deployment)

        return {
            "prediction": _serialize(prediction),
            "probabilities": probabilities,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "version": cached.get("version", "1.0.0"),
            "model_name": cached.get("model_name", "unknown"),
        }

    def list_deployments(self) -> list[Deployment]:
        return self.repo.list_all()

    def get(self, deployment_id: str) -> Deployment:
        d = self.repo.get_by_id(deployment_id)
        if not d:
            raise NotFoundError(f"Deployment '{deployment_id}' not found")
        return d

    def undeploy(self, name: str) -> None:
        deployment = self.repo.get_by_name(name)
        if not deployment:
            raise NotFoundError(f"Deployment '{name}' not found")
        _deployed_models.pop(name, None)
        deployment.status = "inactive"
        self.repo.update(deployment)


def _serialize(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value
