"""Deployment API routes."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas import DeploymentCreate, DeploymentResponse, MessageResponse, PredictionRequest, PredictionResponse
from app.services.deployment_service import DeploymentService

router = APIRouter()


@router.post("", response_model=DeploymentResponse)
def create_deployment(payload: DeploymentCreate, db: Session = Depends(get_db)) -> DeploymentResponse:
    service = DeploymentService(db)
    deployment = service.deploy(payload.name, payload.model_run_id)
    return DeploymentResponse.model_validate(deployment)


@router.get("", response_model=list[DeploymentResponse])
def list_deployments(db: Session = Depends(get_db)) -> list[DeploymentResponse]:
    service = DeploymentService(db)
    return [DeploymentResponse.model_validate(d) for d in service.list_deployments()]


@router.get("/{deployment_id}", response_model=DeploymentResponse)
def get_deployment(deployment_id: str, db: Session = Depends(get_db)) -> DeploymentResponse:
    service = DeploymentService(db)
    return DeploymentResponse.model_validate(service.get(deployment_id))


@router.post("/predict/{name}", response_model=PredictionResponse)
def predict(name: str, payload: PredictionRequest, db: Session = Depends(get_db)) -> PredictionResponse:
    service = DeploymentService(db)
    result = service.predict(name, payload.features)
    return PredictionResponse(**result)


@router.delete("/{name}", response_model=MessageResponse)
def undeploy(name: str, db: Session = Depends(get_db)) -> MessageResponse:
    service = DeploymentService(db)
    service.undeploy(name)
    return MessageResponse(message=f"Deployment '{name}' deactivated")
