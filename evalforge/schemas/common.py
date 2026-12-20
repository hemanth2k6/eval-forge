"""Shared Pydantic response schemas."""

import uuid
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel

T = TypeVar("T")

DatasetImportFormat = Literal["auto", "csv", "jsonl"]


class PaginatedResponse(BaseModel, Generic[T]):
    """Standard paginated list envelope."""

    items: list[T]
    total: int
    limit: int
    offset: int


class HealthResponse(BaseModel):
    """Liveness endpoint response."""

    status: Literal["ok"]
    service: str


class ReadinessResponse(BaseModel):
    """Readiness endpoint response."""

    status: Literal["ready"]
    database: Literal["ok"]


class DatasetImportResponse(BaseModel):
    """Summary returned after a CSV/JSONL dataset import."""

    dataset_id: uuid.UUID
    format: Literal["csv", "jsonl"]
    imported_count: int
    skipped_blank_rows: int
