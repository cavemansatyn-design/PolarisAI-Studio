"""Health check endpoints."""

from fastapi import APIRouter

from app import __version__
from app.core.config import get_settings
from app.schemas import HealthResponse

router = APIRouter()
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        version=__version__,
        environment=settings.env,
    )
