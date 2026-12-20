"""Shared FastAPI route dependencies and helpers."""

from typing import Annotated

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from evalforge.config import Settings, get_settings
from evalforge.db.session import get_db

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]


def resolve_page_limit(limit: int | None, settings: Settings) -> int:
    """Resolve optional pagination limit and enforce the configured ceiling."""
    resolved = settings.default_page_limit if limit is None else limit
    if resolved > settings.max_page_limit:
        raise HTTPException(
            status_code=422,
            detail=f"limit must be <= {settings.max_page_limit}.",
        )
    return resolved
