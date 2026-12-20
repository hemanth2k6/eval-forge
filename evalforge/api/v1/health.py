"""Health and readiness endpoints."""

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from evalforge.api.v1.deps import AppSettings, DbSession
from evalforge.schemas.common import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def liveness(settings: AppSettings) -> HealthResponse:
    """Process liveness check."""
    return HealthResponse(status="ok", service=settings.app_name.lower())


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness(db: DbSession) -> ReadinessResponse:
    """Database connectivity readiness check."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is unavailable.",
        ) from exc
    return ReadinessResponse(status="ready", database="ok")
