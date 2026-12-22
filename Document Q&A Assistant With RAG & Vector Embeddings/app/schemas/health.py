"""Response schemas for root and health check endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RootResponse(BaseModel):
    """Service metadata returned by the root endpoint."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Application name.")
    version: str = Field(..., description="Application semantic version.")
    description: str = Field(..., description="Brief service description.")
    environment: str = Field(..., description="Active runtime environment.")
    status: Literal["running"] = Field(default="running", description="Process status.")
    docs_url: str = Field(default="/docs", description="OpenAPI Swagger UI path.")
    health_url: str = Field(default="/health", description="Health check endpoint path.")


class DependencyChecks(BaseModel):
    """Non-sensitive readiness indicators for configured integrations."""

    model_config = ConfigDict(extra="forbid")

    gemini_api_key: Literal["configured", "missing"] = Field(
        ...,
        description="Whether a Gemini API key is configured (value is never exposed).",
    )
    chroma_collection: str = Field(
        ...,
        description="Configured ChromaDB collection name.",
    )
    vector_store: Literal["available", "not_initialized", "unavailable"] = Field(
        default="not_initialized",
        description="Readiness status of the persistent ChromaDB store.",
    )
    services: dict[str, Literal["ready", "unavailable"]] = Field(
        default_factory=dict,
        description="Availability of core RAG pipeline services.",
    )


class HealthResponse(BaseModel):
    """Health check payload returned by GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["healthy", "degraded"] = Field(
        ...,
        description="'healthy' when all required config is present, 'degraded' otherwise.",
    )
    service: str = Field(..., description="Application name.")
    version: str = Field(..., description="Application version.")
    environment: str = Field(..., description="Active runtime environment.")
    timestamp: datetime = Field(..., description="UTC timestamp of the health check.")
    checks: DependencyChecks = Field(..., description="Dependency readiness summary.")
