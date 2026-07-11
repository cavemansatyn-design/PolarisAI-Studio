"""Dataset API routes."""

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas import DatasetDetailResponse, DatasetProfileResponse, DatasetResponse, MessageResponse
from app.services.dataset_service import DatasetService

router = APIRouter()


@router.post("/upload", response_model=DatasetResponse)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(...),
    target_column: str | None = Form(None),
    db: Session = Depends(get_db),
) -> DatasetResponse:
    service = DatasetService(db)
    dataset = await service.upload(file, name, target_column)
    return DatasetResponse.model_validate(dataset)


@router.get("", response_model=list[DatasetResponse])
def list_datasets(db: Session = Depends(get_db)) -> list[DatasetResponse]:
    service = DatasetService(db)
    return [DatasetResponse.model_validate(d) for d in service.list_datasets()]


@router.get("/{dataset_id}", response_model=DatasetDetailResponse)
def get_dataset(dataset_id: str, db: Session = Depends(get_db)) -> DatasetDetailResponse:
    service = DatasetService(db)
    dataset = service.get(dataset_id)
    return DatasetDetailResponse.model_validate(dataset)


@router.get("/{dataset_id}/profile", response_model=DatasetProfileResponse)
def get_profile(dataset_id: str, db: Session = Depends(get_db)) -> DatasetProfileResponse:
    service = DatasetService(db)
    profile = service.get_profile(dataset_id)
    return DatasetProfileResponse(dataset_id=dataset_id, **profile)


@router.delete("/{dataset_id}", response_model=MessageResponse)
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)) -> MessageResponse:
    service = DatasetService(db)
    service.delete(dataset_id)
    return MessageResponse(message=f"Dataset {dataset_id} deleted")
