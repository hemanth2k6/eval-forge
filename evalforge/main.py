"""FastAPI application entrypoint."""

import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from evalforge import __version__
from evalforge.api.router import api_v1_router
from evalforge.api.v1 import health
from evalforge.api.v1.deps import DbSession
from evalforge.config import get_settings
from evalforge.logging_config import configure_logging, request_id_var
from evalforge.observability import PROMETHEUS_CONTENT_TYPE, metrics_registry

DASHBOARD_DIR = Path(__file__).resolve().parent / "static" / "dashboard"
_PARAM_RE = re.compile(r"\{[^/]+\}")
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
logger = logging.getLogger("evalforge.http")


def _build_route_matchers(app: FastAPI) -> list[tuple[re.Pattern[str], str]]:
    matchers: list[tuple[re.Pattern[str], str]] = []
    paths = sorted(app.openapi().get("paths", {}).keys(), key=lambda p: (p.count("{"), -len(p)))
    for template in paths:
        escaped = re.escape(template)
        pattern = _PARAM_RE.sub(r"[^/]+", escaped.replace(r"\{", "{").replace(r"\}", "}"))
        matchers.append((re.compile(f"^{pattern}$"), template))
    for literal in ("/", "/dashboard", "/metrics"):
        matchers.append((re.compile(f"^{re.escape(literal)}$"), literal))
    return matchers


def _resolve_route_label(
    request: Request,
    matchers: list[tuple[re.Pattern[str], str]],
) -> str:
    raw_path = request.url.path
    if raw_path.startswith("/dashboard/static/"):
        return "/dashboard/static/{asset}"
    for pattern, template in matchers:
        if pattern.match(raw_path):
            return template
    return _UUID_RE.sub("{id}", raw_path)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(
        level=settings.log_level,
        log_format=settings.log_format,
        service=settings.app_name.lower(),
        env=settings.app_env,
    )

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        debug=settings.debug,
        description="LLM evaluation platform powered by an OpenAI-compatible LLM Gateway.",
    )
    route_matchers: list[tuple[re.Pattern[str], str]] | None = None

    @app.middleware("http")
    async def observability_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        nonlocal route_matchers
        if route_matchers is None:
            route_matchers = _build_route_matchers(app)

        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_var.set(req_id)
        start = time.perf_counter()
        metrics_registry.inc_in_flight()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            duration = time.perf_counter() - start
            metrics_registry.dec_in_flight()
            route_path = _resolve_route_label(request, route_matchers)
            if route_path != "/metrics":
                metrics_registry.observe_http_request(
                    method=request.method,
                    path=route_path,
                    status_code=status_code,
                    duration_seconds=duration,
                )
            logger.info(
                "http.request",
                extra={
                    "method": request.method,
                    "path": route_path,
                    "status_code": status_code,
                    "duration_ms": round(duration * 1000.0, 2),
                },
            )
            request_id_var.reset(token)

    app.include_router(health.router)
    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)
    app.mount(
        "/dashboard/static",
        StaticFiles(directory=str(DASHBOARD_DIR)),
        name="dashboard-static",
    )

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics(db: DbSession) -> Response:
        return Response(
            content=metrics_registry.render_prometheus(db),
            media_type=PROMETHEUS_CONTENT_TYPE,
        )

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/dashboard")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard_index() -> FileResponse:
        return FileResponse(DASHBOARD_DIR / "index.html")

    return app


app = create_app()
