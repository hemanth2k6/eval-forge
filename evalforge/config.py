"""Environment-driven application configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "EvalForge"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # Database
    database_url: str = "postgresql+psycopg://evalforge:evalforge@localhost:5432/evalforge"
    db_echo: bool = False
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)

    # Existing LLM Gateway (OpenAI-compatible API; no provider code lives in this repo)
    llm_gateway_base_url: str = ""
    llm_gateway_api_key: str = ""
    llm_gateway_default_model: str = ""
    llm_gateway_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_gateway_max_retries: int = Field(default=2, ge=0)

    # API limits
    max_import_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    default_page_limit: int = Field(default=50, ge=1, le=500)
    max_page_limit: int = Field(default=200, ge=1, le=1000)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
