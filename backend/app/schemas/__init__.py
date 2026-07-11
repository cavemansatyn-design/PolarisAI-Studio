"""Pydantic request/response schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MessageResponse(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str


# --- Auth (scaffold) ---


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserCreate(BaseModel):
    email: str
    password: str = Field(min_length=8)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    is_active: bool
    created_at: datetime


# --- Datasets ---


class DatasetCreate(BaseModel):
    name: str
    target_column: str | None = None


class DatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    filename: str
    row_count: int
    column_count: int
    file_size_bytes: int
    task_type: str | None
    target_column: str | None
    health_score: float | None
    created_at: datetime
    updated_at: datetime


class DatasetDetailResponse(DatasetResponse):
    profile_json: dict[str, Any] | None = None


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    column_type: str
    missing_count: int
    missing_pct: float
    unique_count: int
    sample_values: list[Any] = []


class DatasetProfileResponse(BaseModel):
    dataset_id: str
    row_count: int
    column_count: int
    health_score: float
    quality_score: float
    task_type: str | None
    columns: list[ColumnProfile]
    recommendations: list[str]
    correlations: dict[str, Any] | None = None


# --- Experiments ---


class ExperimentCreate(BaseModel):
    name: str
    dataset_id: str
    description: str | None = None
    target_column: str
    models: list[str] | None = None
    enable_tuning: bool = False
    tuning_trials: int = 50


class ExperimentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str | None
    dataset_id: str
    status: str
    config_json: dict[str, Any] | None
    created_at: datetime


class ModelRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    experiment_id: str
    model_name: str
    model_type: str
    status: str
    metrics_json: dict[str, Any] | None
    training_time_sec: float | None
    inference_time_ms: float | None
    model_size_bytes: int | None
    rank: int | None
    medal: str | None


class BenchmarkResponse(BaseModel):
    experiment_id: str
    runs: list[ModelRunResponse]
    highlights: dict[str, str]
    leaderboard: list[dict[str, Any]]


# --- Deployments ---


class DeploymentCreate(BaseModel):
    name: str
    model_run_id: str


class DeploymentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    model_run_id: str
    endpoint_path: str
    status: str
    version: str
    request_count: int
    avg_latency_ms: float | None
    created_at: datetime


class PredictionRequest(BaseModel):
    features: dict[str, Any]


class PredictionResponse(BaseModel):
    prediction: Any
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    latency_ms: float
    version: str
    model_name: str


# --- Reports ---


class ReportCreate(BaseModel):
    experiment_id: str
    title: str | None = None


class ReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    experiment_id: str
    title: str
    file_path: str
    status: str
    created_at: datetime
