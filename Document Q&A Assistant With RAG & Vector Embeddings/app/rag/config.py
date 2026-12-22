"""Centralized configuration for the RAG question-answering pipeline."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import Settings
from app.rag.exceptions import InvalidRAGConfigError


class RAGConfig(BaseModel):
    """Validated settings controlling context construction and Gemini answer generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = Field(
        default="gemini-2.5-flash",
        min_length=1,
        description="Google Gemini generative model identifier.",
    )
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (low values favor grounded factual responses).",
    )
    max_output_tokens: int = Field(
        default=1024,
        ge=64,
        le=8192,
        description="Maximum tokens generated per answer.",
    )
    request_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="HTTP request timeout in seconds for Gemini generation calls.",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum retries on transient rate limits, timeouts, and 5xx errors.",
    )
    retry_base_delay_seconds: float = Field(
        default=0.5,
        ge=0.0,
        description="Base delay in seconds for exponential retry backoff.",
    )
    max_context_chars: int = Field(
        default=12000,
        ge=200,
        description="Maximum character budget allocated to assembled retrieved context.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Default top-K chunks requested during retrieval.",
    )
    max_distance: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional maximum Chroma distance cutoff passed to retrieval.",
    )

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGConfig:
        """Build a RAGConfig from centralized application Settings."""
        try:
            return cls(
                model_name=settings.gemini_model,
                temperature=settings.rag_temperature,
                max_output_tokens=settings.rag_max_output_tokens,
                request_timeout_seconds=settings.rag_request_timeout_seconds,
                max_retries=settings.rag_max_retries,
                max_context_chars=settings.rag_max_context_chars,
                top_k=settings.retrieval_top_k,
                max_distance=settings.retrieval_max_distance,
            )
        except ValidationError as exc:
            raise InvalidRAGConfigError(f"Invalid RAG configuration: {exc}") from exc
