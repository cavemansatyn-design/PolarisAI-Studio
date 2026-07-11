"""Dataset repository — data access layer."""

from sqlalchemy.orm import Session

from app.models.db_models import Dataset


class DatasetRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, dataset: Dataset) -> Dataset:
        self.db.add(dataset)
        self.db.commit()
        self.db.refresh(dataset)
        return dataset

    def get_by_id(self, dataset_id: str) -> Dataset | None:
        return self.db.query(Dataset).filter(Dataset.id == dataset_id).first()

    def list_all(self, skip: int = 0, limit: int = 100) -> list[Dataset]:
        return self.db.query(Dataset).order_by(Dataset.created_at.desc()).offset(skip).limit(limit).all()

    def update(self, dataset: Dataset) -> Dataset:
        self.db.commit()
        self.db.refresh(dataset)
        return dataset

    def delete(self, dataset: Dataset) -> None:
        self.db.delete(dataset)
        self.db.commit()
