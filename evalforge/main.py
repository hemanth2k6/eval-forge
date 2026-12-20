"""FastAPI application entrypoint."""

from fastapi import FastAPI

from evalforge import __version__
from evalforge.api.router import api_v1_router
from evalforge.api.v1 import health
from evalforge.config import get_settings


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        debug=settings.debug,
        description="LLM evaluation platform powered by an OpenAI-compatible LLM Gateway.",
    )
    app.include_router(health.router)
    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
