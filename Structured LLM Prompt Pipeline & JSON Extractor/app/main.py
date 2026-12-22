"""FastAPI application entrypoint and lifespan configuration for IntelliExtract AI."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api.routes import API_VERSION, ErrorDetail, ErrorResponse, router
from app.config import Settings, get_settings
from app.services.extraction_service import ExtractionService
from app.utils.logger import get_logger, log_event


def create_app(
    settings: Optional[Settings] = None,
    extraction_service: Optional[ExtractionService] = None,
) -> FastAPI:
    """Build and configure the FastAPI application with reusable services and handlers."""
    resolved_settings = settings or get_settings()
    logger = get_logger("intelliextract.app", level=resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = resolved_settings
        application.state.extraction_service = (
            extraction_service or ExtractionService(settings=resolved_settings)
        )
        log_event(
            logger,
            logging.INFO,
            "IntelliExtract AI API starting up",
            app_name=resolved_settings.app_name,
            version=API_VERSION,
            environment=resolved_settings.app_env,
            model=resolved_settings.gemini_model,
        )
        try:
            yield
        finally:
            log_event(
                logger,
                logging.INFO,
                "IntelliExtract AI API shutting down",
                app_name=resolved_settings.app_name,
                version=API_VERSION,
            )

    application = FastAPI(
        title=resolved_settings.app_name,
        description=(
            "Structured LLM resume extraction and analysis API converting unstructured "
            "resumes (.txt, .pdf, .docx, or raw text) into strictly validated JSON using "
            "Google Gemini and Pydantic V2."
        ),
        version=API_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Ensure state is also initialized when TestClient runs without lifespan context
    application.state.settings = resolved_settings
    application.state.extraction_service = (
        extraction_service or ExtractionService(settings=resolved_settings)
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request_id = uuid.uuid4().hex[:12]
        log_event(
            logger,
            logging.ERROR,
            "Unhandled application exception",
            request_id=request_id,
            path=request.url.path,
            method=request.method,
            error_type=type(exc).__name__,
        )
        payload = ErrorResponse(
            error=ErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal server error occurred.",
                request_id=request_id,
                details=None,
            )
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    application.include_router(router)
    return application


app = create_app()
