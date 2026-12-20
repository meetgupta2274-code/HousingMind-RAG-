"""FastAPI application factory.

Run locally:  uv run uvicorn app.main:app --reload
"""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import health
from app.api.v1 import router as v1_router
from app.core.config import Settings, get_settings
from app.core.errors import register_error_handlers
from app.core.guards import QueryGate, RateLimiter
from app.core.logging import configure_logging
from app.core.middleware import (
    REQUEST_ID_HEADER,
    BodySizeLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from app.core.readiness import Readiness
from app.schemas.common import ErrorResponse
from app.services.container import Services, build_services, register_checks

logger = logging.getLogger(__name__)


ServicesFactory = Callable[[Settings], Awaitable[Services]]


def create_app(
    settings: Settings | None = None,
    services_factory: ServicesFactory | None = build_services,
) -> FastAPI:
    """`services_factory=None` starts only the infra endpoints (used by some tests)."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "starting",
            extra={"version": __version__, "environment": settings.environment},
        )
        services: Services | None = None
        if services_factory is not None:
            error = None
            try:
                services = await services_factory(settings)
            except Exception as exc:
                # keep serving /health and /ready; /ready reports the cause
                error = f"{type(exc).__name__}: {exc}"[:300]
                logger.exception("services failed to start")
            register_checks(app.state.readiness, services, error)
        app.state.services = services
        try:
            yield
        finally:
            if services is not None:
                await services.aclose()
            logger.info("stopped")

    docs = settings.enable_docs
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
        responses={
            422: {"model": ErrorResponse, "description": "Invalid request"},
            500: {"model": ErrorResponse, "description": "Server error"},
        },
    )
    app.state.settings = settings
    app.state.readiness = Readiness()
    app.state.services = None
    app.state.rate_limiter = RateLimiter(
        settings.rate_limit_per_minute,
        settings.rate_limit_burst,
        settings.global_rate_limit_per_minute,
    )
    app.state.query_gate = QueryGate(settings.max_concurrent_queries, settings.queue_wait_s)

    # Order: the last added runs first. Request context wraps everything, so even
    # CORS rejections and crashes get a request id and an access-log line.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
        max_age=600,
    )
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(SecurityHeadersMiddleware, hsts=settings.is_production)
    app.add_middleware(RequestContextMiddleware)

    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1_router, prefix=settings.api_prefix)
    return app


app = create_app()
