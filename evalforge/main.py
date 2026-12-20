"""FastAPI application entrypoint."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from evalforge import __version__
from evalforge.api.router import api_v1_router
from evalforge.api.v1 import health
from evalforge.config import get_settings

DASHBOARD_DIR = Path(__file__).resolve().parent / "static" / "dashboard"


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
    app.mount(
        "/dashboard/static",
        StaticFiles(directory=str(DASHBOARD_DIR)),
        name="dashboard-static",
    )

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/dashboard")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard_index() -> FileResponse:
        return FileResponse(DASHBOARD_DIR / "index.html")

    return app


app = create_app()
