"""Experiment repository."""

from sqlalchemy.orm import Session

from app.models.db_models import Experiment, ModelRun


class ExperimentRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, experiment: Experiment) -> Experiment:
        self.db.add(experiment)
        self.db.commit()
        self.db.refresh(experiment)
        return experiment

    def get_by_id(self, experiment_id: str) -> Experiment | None:
        return self.db.query(Experiment).filter(Experiment.id == experiment_id).first()

    def list_all(self, skip: int = 0, limit: int = 100) -> list[Experiment]:
        return (
            self.db.query(Experiment)
            .order_by(Experiment.created_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )

    def update(self, experiment: Experiment) -> Experiment:
        self.db.commit()
        self.db.refresh(experiment)
        return experiment

    def add_run(self, run: ModelRun) -> ModelRun:
        self.db.add(run)
        self.db.commit()
        self.db.refresh(run)
        return run

    def get_runs(self, experiment_id: str) -> list[ModelRun]:
        return (
            self.db.query(ModelRun)
            .filter(ModelRun.experiment_id == experiment_id)
            .order_by(ModelRun.rank.asc().nullslast())
            .all()
        )

    def get_run_by_id(self, run_id: str) -> ModelRun | None:
        return self.db.query(ModelRun).filter(ModelRun.id == run_id).first()
