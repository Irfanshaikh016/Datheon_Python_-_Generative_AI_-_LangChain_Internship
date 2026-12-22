"""FastAPI router and API schema exports."""

from app.api.routes import (
    API_VERSION,
    ErrorDetail,
    ErrorResponse,
    ExtractionMetadataResponse,
    HealthResponse,
    ResumeExtractionResponse,
    TokenUsageResponse,
    router,
)

__all__ = [
    "API_VERSION",
    "ErrorDetail",
    "ErrorResponse",
    "ExtractionMetadataResponse",
    "HealthResponse",
    "ResumeExtractionResponse",
    "TokenUsageResponse",
    "router",
]
