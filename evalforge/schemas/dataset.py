"""Pydantic schemas for Dataset and DatasetItem endpoints."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class DatasetCreate(BaseModel):
    """Payload to create a dataset."""

    project_id: uuid.UUID
    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def strip_name(self) -> "DatasetCreate":
        stripped = self.name.strip()
        if not stripped:
            raise ValueError("name must not be blank")
        self.name = stripped
        return self


class DatasetUpdate(BaseModel):
    """Payload to partially update a dataset."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_non_null_fields(self) -> "DatasetUpdate":
        if "name" in self.model_fields_set:
            if self.name is None:
                raise ValueError("name cannot be null")
            stripped = self.name.strip()
            if not stripped:
                raise ValueError("name must not be blank")
            self.name = stripped
        if "metadata" in self.model_fields_set and self.metadata is None:
            raise ValueError("metadata cannot be null")
        return self


class DatasetRead(BaseModel):
    """Serialized Dataset representation."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("metadata_", "metadata"),
    )
    item_count: int = 0
    created_at: datetime
    updated_at: datetime


class DatasetItemCreate(BaseModel):
    """Payload to create a single dataset item."""

    input: Any
    expected_output: Any | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_input(self) -> "DatasetItemCreate":
        if self.input is None:
            raise ValueError("input cannot be null")
        if isinstance(self.input, str) and not self.input.strip():
            raise ValueError("input must not be blank")
        return self


class DatasetItemUpdate(BaseModel):
    """Payload to partially update a dataset item."""

    input: Any | None = None
    expected_output: Any | None = None
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_non_null_fields(self) -> "DatasetItemUpdate":
        if "input" in self.model_fields_set:
            if self.input is None:
                raise ValueError("input cannot be null")
            if isinstance(self.input, str) and not self.input.strip():
                raise ValueError("input must not be blank")
        if "metadata" in self.model_fields_set and self.metadata is None:
            raise ValueError("metadata cannot be null")
        return self


class DatasetItemRead(BaseModel):
    """Serialized DatasetItem representation."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: uuid.UUID
    dataset_id: uuid.UUID
    input: Any
    expected_output: Any | None
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("metadata_", "metadata"),
    )
    created_at: datetime
    updated_at: datetime
