"""Additional backend tests for dataset and ML services."""

import pandas as pd
import pytest

from app.services.profiling_service import DatasetProfiler, infer_task_type
from app.services.benchmark_service import BenchmarkEngine
from app.services.preprocessing_service import PreprocessingPipelineBuilder


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [25, 30, 35, 40, 45],
        "income": [50000, 60000, 70000, 80000, 90000],
        "city": ["NYC", "LA", "NYC", "Chicago", "LA"],
        "churn": [0, 1, 0, 1, 0],
    })


def test_infer_task_type_binary(sample_df):
    assert infer_task_type(sample_df, "churn") == "binary_classification"


def test_profile_dataset(sample_df):
    profiler = DatasetProfiler()
    profile = profiler.profile(sample_df, "churn")
    assert profile["row_count"] == 5
    assert profile["column_count"] == 4
    assert profile["health_score"] > 0
    assert len(profile["columns"]) == 4


def test_preprocessing_builder(sample_df):
    builder = PreprocessingPipelineBuilder()
    groups = builder.detect_columns(sample_df, "churn")
    assert "age" in groups["continuous"]
    assert "city" in groups["categorical"]


def test_benchmark_ranking():
    engine = BenchmarkEngine()
    runs = [
        {"model_name": "a", "status": "completed", "metrics": {"primary_metric": 0.9}, "training_time_sec": 1.0, "inference_time_ms": 5, "model_size_bytes": 1000},
        {"model_name": "b", "status": "completed", "metrics": {"primary_metric": 0.95}, "training_time_sec": 2.0, "inference_time_ms": 3, "model_size_bytes": 2000},
    ]
    result = engine.benchmark(runs, "binary_classification")
    assert len(result["leaderboard"]) == 2
    assert result["highlights"]["most_accurate"] == "b"
