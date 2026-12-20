"""Pydantic schemas for Project endpoints."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalforge.schemas.comparison import ProjectThresholds


class ProjectCreate(BaseModel):
    """Payload to create a project."""

    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    thresholds: ProjectThresholds = Field(default_factory=ProjectThresholds)

    @model_validator(mode="after")
    def strip_name(self) -> "ProjectCreate":
        stripped = self.name.strip()
        if not stripped:
            raise ValueError("name must not be blank")
        self.name = stripped
        return self


class ProjectUpdate(BaseModel):
    """Payload to partially update a project."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    thresholds: ProjectThresholds | None = None

    @model_validator(mode="after")
    def validate_non_null_fields(self) -> "ProjectUpdate":
        if "name" in self.model_fields_set:
            if self.name is None:
                raise ValueError("name cannot be null")
            stripped = self.name.strip()
            if not stripped:
                raise ValueError("name must not be blank")
            self.name = stripped
        if "thresholds" in self.model_fields_set and self.thresholds is None:
            raise ValueError("thresholds cannot be null")
        return self


class ProjectRead(BaseModel):
    """Serialized Project representation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    thresholds: ProjectThresholds = Field(default_factory=ProjectThresholds)
    created_at: datetime
    updated_at: datetime
