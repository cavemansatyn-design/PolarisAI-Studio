"""Report API routes."""

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import Report
from app.schemas import ReportCreate, ReportResponse
from app.services.dataset_service import DatasetService
from app.services.experiment_service import ExperimentService
from app.services.report_service import ReportService

router = APIRouter()


@router.post("/generate", response_model=ReportResponse)
def generate_report(payload: ReportCreate, db: Session = Depends(get_db)) -> ReportResponse:
    exp_service = ExperimentService(db)
    dataset_service = DatasetService(db)
    report_service = ReportService()

    experiment = exp_service.get(payload.experiment_id)
    dataset = dataset_service.get(experiment.dataset_id)
    benchmark = exp_service.get_benchmark(payload.experiment_id)
    profile = dataset.profile_json

    title = payload.title or f"Experiment Report — {experiment.name}"
    filepath = report_service.generate(
        experiment_id=experiment.id,
        title=title,
        dataset_summary={
            "row_count": dataset.row_count,
            "column_count": dataset.column_count,
            "health_score": dataset.health_score,
            "task_type": dataset.task_type,
        },
        benchmark=benchmark,
        profile=profile,
    )

    report = Report(
        experiment_id=experiment.id,
        title=title,
        file_path=filepath,
        status="completed",
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return ReportResponse.model_validate(report)


@router.get("/{report_id}/download")
def download_report(report_id: str, db: Session = Depends(get_db)) -> FileResponse:
    report = db.query(Report).filter(Report.id == report_id).first()
    if not report:
        from app.core.exceptions import NotFoundError
        raise NotFoundError(f"Report '{report_id}' not found")
    return FileResponse(report.file_path, filename=f"{report.title}.pdf", media_type="application/pdf")
