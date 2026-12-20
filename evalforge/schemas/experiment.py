"""Pydantic schemas for Experiment endpoints."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from evalforge.services.prompt_template import PromptTemplateError, validate_template


class ExperimentCreate(BaseModel):
    """Payload to create an experiment."""

    project_id: uuid.UUID
    dataset_id: uuid.UUID
    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    prompt_template: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1, max_length=255)
    params: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_fields(self) -> "ExperimentCreate":
        stripped_name = self.name.strip()
        if not stripped_name:
            raise ValueError("name must not be blank")
        self.name = stripped_name

        stripped_model = self.model.strip()
        if not stripped_model:
            raise ValueError("model must not be blank")
        self.model = stripped_model

        try:
            validate_template(self.prompt_template)
        except PromptTemplateError as exc:
            raise ValueError(str(exc)) from exc
        return self


class ExperimentUpdate(BaseModel):
    """Payload to partially update an experiment."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    prompt_template: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1, max_length=255)
    params: dict[str, Any] | None = None
    config: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_fields(self) -> "ExperimentUpdate":
        if "name" in self.model_fields_set:
            if self.name is None:
                raise ValueError("name cannot be null")
            stripped_name = self.name.strip()
            if not stripped_name:
                raise ValueError("name must not be blank")
            self.name = stripped_name

        if "model" in self.model_fields_set:
            if self.model is None:
                raise ValueError("model cannot be null")
            stripped_model = self.model.strip()
            if not stripped_model:
                raise ValueError("model must not be blank")
            self.model = stripped_model

        if "prompt_template" in self.model_fields_set:
            if self.prompt_template is None:
                raise ValueError("prompt_template cannot be null")
            try:
                validate_template(self.prompt_template)
            except PromptTemplateError as exc:
                raise ValueError(str(exc)) from exc

        if "params" in self.model_fields_set and self.params is None:
            raise ValueError("params cannot be null")

        if "config" in self.model_fields_set and self.config is None:
            raise ValueError("config cannot be null")
        return self


class ExperimentRead(BaseModel):
    """Serialized Experiment representation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    dataset_id: uuid.UUID
    name: str
    description: str | None
    prompt_template: str
    model: str
    params: dict[str, Any]
    config: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    @computed_field
    @property
    def variables(self) -> list[str]:
        if not self.prompt_template:
            return []
        try:
            return validate_template(self.prompt_template)
        except PromptTemplateError:
            return []
