"""FastAPI application factory and ASGI entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.dependencies import AppServiceContainer
from app.api.exception_handlers import register_exception_handlers
from app.api.routes import documents_router, health_router, query_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger

OPENAPI_TAGS = [
    {
        "name": "System",
        "description": "Service metadata, readiness, and health check endpoints.",
    },
    {
        "name": "Documents",
        "description": "Document upload, indexing, metadata listing, and deletion endpoints.",
    },
    {
        "name": "Query",
        "description": "Grounded RAG question-answering endpoint with source citations.",
    },
]


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle events."""
    logger = get_logger("main")
    settings: Settings = application.state.settings
    services: AppServiceContainer = application.state.services

    logger.info(
        "Starting %s v%s (environment=%s, gemini_configured=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment.value,
        settings.is_gemini_configured,
    )
    if not settings.is_gemini_configured:
        logger.warning(
            "GEMINI_API_KEY is not configured. Running in degraded mode; "
            "Gemini-backed endpoints will require a valid API key."
        )

    yield

    services.close()
    logger.info("Shutting down %s v%s", settings.app_name, settings.app_version)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()

    secrets = (
        [active_settings.gemini_api_key.get_secret_value()]
        if active_settings.is_gemini_configured and active_settings.gemini_api_key is not None
        else None
    )
    configure_logging(level=active_settings.log_level, secrets=secrets)
    active_settings.validate_runtime()

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description=active_settings.app_description,
        debug=active_settings.debug,
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=_lifespan,
    )
    application.state.settings = active_settings
    application.state.services = AppServiceContainer(active_settings)

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(query_router)

    return application


app = create_app()
