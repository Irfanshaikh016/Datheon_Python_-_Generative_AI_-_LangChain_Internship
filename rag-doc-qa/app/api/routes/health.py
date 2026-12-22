"""Root and health check endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings, get_vectorstore_service
from app.core.config import Settings
from app.schemas.health import DependencyChecks, HealthResponse, RootResponse
from app.vectorstore import ChromaVectorStoreService

router = APIRouter(tags=["System"])


def _check_vectorstore_status(
    vectorstore: ChromaVectorStoreService,
) -> Literal["available", "not_initialized", "unavailable"]:
    persist_dir = vectorstore.client_manager.persist_directory
    if persist_dir.exists() and not persist_dir.is_dir():
        return "unavailable"

    db_file = persist_dir / "chroma.sqlite3"
    if not vectorstore.client_manager.is_initialized and not db_file.exists():
        return "not_initialized"

    try:
        client = vectorstore.client_manager.get_client()
        client.heartbeat()
        return "available"
    except Exception:
        return "unavailable"


@router.get(
    "/",
    response_model=RootResponse,
    summary="Service Metadata",
    description="Returns basic service metadata and links to interactive docs and health checks.",
)
async def read_root(settings: Settings = Depends(get_app_settings)) -> RootResponse:
    """Return application metadata and discovery links."""
    return RootResponse(
        name=settings.app_name,
        version=settings.app_version,
        description=settings.app_description,
        environment=settings.environment.value,
        status="running",
        docs_url="/docs",
        health_url="/health",
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Returns service operational status and non-sensitive readiness indicators.",
)
async def health_check(
    settings: Settings = Depends(get_app_settings),
    vectorstore: ChromaVectorStoreService = Depends(get_vectorstore_service),
) -> HealthResponse:
    """Report application health without exposing any secrets or sensitive paths."""
    gemini_ready = settings.is_gemini_configured
    vector_status = _check_vectorstore_status(vectorstore)
    is_healthy = gemini_ready and vector_status != "unavailable"

    return HealthResponse(
        status="healthy" if is_healthy else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment.value,
        timestamp=datetime.now(UTC),
        checks=DependencyChecks(
            gemini_api_key="configured" if gemini_ready else "missing",
            chroma_collection=settings.chroma_collection_name,
            vector_store=vector_status,
            services={
                "document_loader": "ready",
                "text_chunker": "ready",
                "vector_store": "unavailable" if vector_status == "unavailable" else "ready",
                "embeddings": "ready" if gemini_ready else "unavailable",
                "rag_pipeline": "ready" if gemini_ready else "unavailable",
            },
        ),
    )
