"""Pydantic schemas for Run, RunProgress, RunResult, and Resume endpoints."""

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalforge.models.run import RunResultStatus, RunStatus
from evalforge.services.prompt_template import PromptTemplateError, validate_template


class RunCreate(BaseModel):
    """Payload to start a new experiment run."""

    model: str | None = Field(default=None, min_length=1, max_length=255)
    prompt_template: str | None = Field(default=None, min_length=1)
    params: dict[str, Any] | None = None
    concurrency: int | None = Field(default=None, ge=1)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=255)

    @model_validator(mode="after")
    def strip_strings(self) -> "RunCreate":
        if self.model is not None:
            stripped = self.model.strip()
            if not stripped:
                raise ValueError("model must not be blank")
            self.model = stripped
        if self.prompt_template is not None:
            try:
                validate_template(self.prompt_template)
            except PromptTemplateError as exc:
                raise ValueError(str(exc)) from exc
        if self.idempotency_key is not None:
            stripped = self.idempotency_key.strip()
            if not stripped:
                raise ValueError("idempotency_key must not be blank")
            self.idempotency_key = stripped
        return self


class RunRead(BaseModel):
    """Serialized Run representation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    experiment_id: uuid.UUID
    idempotency_key: str | None
    status: RunStatus
    model: str | None
    prompt_template: str
    params: dict[str, Any]
    concurrency: int | None
    total_items: int
    config: dict[str, Any]
    summary: dict[str, Any]
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class RunProgressRead(BaseModel):
    """Live progress and aggregate telemetry for a run."""

    model_config = ConfigDict(from_attributes=True)

    run_id: uuid.UUID
    status: RunStatus
    total_items: int
    pending_items: int
    running_items: int
    completed_items: int
    failed_items: int
    progress_pct: float
    cache_hits: int
    cache_hit_rate: float
    avg_latency_ms: float | None
    total_cost: Decimal
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    started_at: datetime | None
    completed_at: datetime | None
    error_message: str | None


class RunResultRead(BaseModel):
    """Serialized per-item execution result."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_id: uuid.UUID
    dataset_item_id: uuid.UUID | None
    status: RunResultStatus
    attempts: int
    locked_at: datetime | None
    output: Any | None
    scores: dict[str, Any]
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cost: Decimal | None
    cache_hit: bool
    error: str | None
    created_at: datetime
    updated_at: datetime


class RunResumeRequest(BaseModel):
    """Options for resuming an interrupted or partially failed run."""

    retry_failed: bool = True
    stale_after_seconds: int | None = Field(default=None, ge=1)


class RunResumeResponse(BaseModel):
    """Summary returned after queueing remaining items for a resumed run."""

    run_id: uuid.UUID
    status: RunStatus
    requeued_count: int
    stale_recovered_count: int
    skipped_completed_count: int
