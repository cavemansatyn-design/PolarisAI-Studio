"""Deployment repository."""

from sqlalchemy.orm import Session

from app.models.db_models import Deployment


class DeploymentRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, deployment: Deployment) -> Deployment:
        self.db.add(deployment)
        self.db.commit()
        self.db.refresh(deployment)
        return deployment

    def get_by_name(self, name: str) -> Deployment | None:
        return self.db.query(Deployment).filter(Deployment.name == name).first()

    def get_by_id(self, deployment_id: str) -> Deployment | None:
        return self.db.query(Deployment).filter(Deployment.id == deployment_id).first()

    def list_all(self) -> list[Deployment]:
        return self.db.query(Deployment).order_by(Deployment.created_at.desc()).all()

    def update(self, deployment: Deployment) -> Deployment:
        self.db.commit()
        self.db.refresh(deployment)
        return deployment
