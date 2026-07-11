"""Experiment API routes."""

import joblib

from fastapi import APIRouter, BackgroundTasks, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas import BenchmarkResponse, ExperimentCreate, ExperimentResponse, MessageResponse, ModelRunResponse
from app.services.dataset_service import DatasetService
from app.services.explainability_service import ExplainabilityService
from app.services.experiment_service import ExperimentService

router = APIRouter()


async def _run_experiment_task(experiment_id: str, db_url: str) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    try:
        service = ExperimentService(db)
        await service.run_experiment(experiment_id)
    finally:
        db.close()


@router.post("", response_model=ExperimentResponse)
async def create_experiment(
    payload: ExperimentCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> ExperimentResponse:
    service = ExperimentService(db)
    experiment = service.create(
        name=payload.name,
        dataset_id=payload.dataset_id,
        target_column=payload.target_column,
        description=payload.description,
        models=payload.models,
        enable_tuning=payload.enable_tuning,
        tuning_trials=payload.tuning_trials,
    )
    from app.core.config import get_settings
    settings = get_settings()
    background_tasks.add_task(_run_experiment_task, experiment.id, settings.resolved_database_url)
    return ExperimentResponse.model_validate(experiment)


@router.get("", response_model=list[ExperimentResponse])
def list_experiments(db: Session = Depends(get_db)) -> list[ExperimentResponse]:
    service = ExperimentService(db)
    return [ExperimentResponse.model_validate(e) for e in service.list_experiments()]


@router.get("/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(experiment_id: str, db: Session = Depends(get_db)) -> ExperimentResponse:
    service = ExperimentService(db)
    return ExperimentResponse.model_validate(service.get(experiment_id))


@router.get("/{experiment_id}/runs", response_model=list[ModelRunResponse])
def get_runs(experiment_id: str, db: Session = Depends(get_db)) -> list[ModelRunResponse]:
    service = ExperimentService(db)
    return [ModelRunResponse.model_validate(r) for r in service.get_runs(experiment_id)]


@router.get("/{experiment_id}/benchmark", response_model=BenchmarkResponse)
def get_benchmark(experiment_id: str, db: Session = Depends(get_db)) -> BenchmarkResponse:
    service = ExperimentService(db)
    result = service.get_benchmark(experiment_id)
    return BenchmarkResponse(
        experiment_id=experiment_id,
        runs=[ModelRunResponse.model_validate(r) for r in service.get_runs(experiment_id)],
        highlights=result["highlights"],
        leaderboard=result["leaderboard"],
    )


@router.get("/{experiment_id}/explain/{run_id}")
def explain_run(
    experiment_id: str,
    run_id: str,
    sample_index: int = 0,
    db: Session = Depends(get_db),
) -> dict:
    service = ExperimentService(db)
    runs = service.get_runs(experiment_id)
    run = next((r for r in runs if r.id == run_id), None)
    if not run or not run.artifact_path:
        from app.core.exceptions import NotFoundError
        raise NotFoundError(f"Run '{run_id}' not found or has no artifact")

    artifact = joblib.load(run.artifact_path)
    experiment = service.get(experiment_id)
    dataset_service = DatasetService(db)
    df = dataset_service.get_dataframe(experiment.dataset_id)
    target = (experiment.config_json or {}).get("target_column")
    if target:
        df = df.drop(columns=[target], errors="ignore")

    explainer = ExplainabilityService()
    return explainer.explain(artifact["pipeline"], df, sample_index)
