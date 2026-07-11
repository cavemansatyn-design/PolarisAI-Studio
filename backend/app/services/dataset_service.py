"""Dataset upload and management service."""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

import pandas as pd
from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import DatasetError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.models.db_models import Dataset
from app.repositories.dataset_repository import DatasetRepository
from app.services.profiling_service import DatasetProfiler

logger = get_logger(__name__)

ALLOWED_EXTENSIONS = {".csv", ".json", ".parquet", ".xlsx"}


class DatasetService:
    """Handles dataset upload, storage, and profiling."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = DatasetRepository(db)
        self.profiler = DatasetProfiler()
        self.settings = get_settings()

    def _load_dataframe(self, path: Path) -> pd.DataFrame:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix == ".json":
            return pd.read_json(path)
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".xlsx":
            return pd.read_excel(path)
        raise DatasetError(f"Unsupported file format: {suffix}")

    async def upload(
        self,
        file: UploadFile,
        name: str,
        target_column: str | None = None,
    ) -> Dataset:
        """Upload and persist a dataset with automatic profiling."""
        if not file.filename:
            raise ValidationError("Filename is required")

        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValidationError(
                f"Unsupported format '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )

        dataset_id = str(uuid4())
        datasets_dir = self.settings.resolve_path(self.settings.datasets_dir)
        dest = datasets_dir / f"{dataset_id}{ext}"

        try:
            with dest.open("wb") as f:
                shutil.copyfileobj(file.file, f)
        except Exception as exc:
            raise DatasetError(f"Failed to save file: {exc}") from exc

        try:
            df = self._load_dataframe(dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise DatasetError(f"Failed to parse dataset: {exc}") from exc

        if df.empty:
            dest.unlink(missing_ok=True)
            raise ValidationError("Dataset is empty")

        if target_column and target_column not in df.columns:
            raise ValidationError(f"Target column '{target_column}' not found in dataset")

        profile = self.profiler.profile(df, target_column)

        dataset = Dataset(
            id=dataset_id,
            name=name,
            filename=file.filename,
            file_path=str(dest),
            row_count=len(df),
            column_count=len(df.columns),
            file_size_bytes=dest.stat().st_size,
            task_type=profile.get("task_type"),
            target_column=target_column,
            profile_json=profile,
            health_score=profile.get("health_score"),
        )

        logger.info("Dataset uploaded: %s (%d rows)", name, len(df))
        return self.repo.create(dataset)

    def get(self, dataset_id: str) -> Dataset:
        dataset = self.repo.get_by_id(dataset_id)
        if not dataset:
            raise NotFoundError(f"Dataset '{dataset_id}' not found")
        return dataset

    def list_datasets(self) -> list[Dataset]:
        return self.repo.list_all()

    def get_dataframe(self, dataset_id: str) -> pd.DataFrame:
        dataset = self.get(dataset_id)
        return self._load_dataframe(Path(dataset.file_path))

    def delete(self, dataset_id: str) -> None:
        dataset = self.get(dataset_id)
        Path(dataset.file_path).unlink(missing_ok=True)
        self.repo.delete(dataset)

    def get_profile(self, dataset_id: str) -> dict:
        dataset = self.get(dataset_id)
        if dataset.profile_json:
            return dataset.profile_json
        df = self.get_dataframe(dataset_id)
        profile = self.profiler.profile(df, dataset.target_column)
        dataset.profile_json = profile
        dataset.health_score = profile.get("health_score")
        self.repo.update(dataset)
        return profile
