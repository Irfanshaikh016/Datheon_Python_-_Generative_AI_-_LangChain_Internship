"""Pydantic V2 schemas for Gemini embedding configuration and structured outputs."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EmbeddingTaskType(str, Enum):
    """Supported Gemini retrieval embedding task types."""

    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def validate_embedding_vector(vector: list[float]) -> None:
    """Validate that an embedding vector is non-empty and contains only finite numbers."""
    if not vector:
        raise ValueError("Embedding vector must not be empty.")
    for idx, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Embedding element at index {idx} must be a numeric float, got {type(value).__name__}."
            )
        if not math.isfinite(float(value)):
            raise ValueError(
                f"Embedding element at index {idx} is non-finite ({value!r})."
            )


class EmbeddingConfig(BaseModel):
    """Centralized, validated configuration for Gemini embedding generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = Field(
        default="gemini-embedding-001",
        min_length=1,
        description="Google Gemini embedding model identifier.",
    )
    output_dimensionality: int | None = Field(
        default=None,
        ge=128,
        le=3072,
        description="Optional truncated Matryoshka dimension (128-3072; default None uses native 3072).",
    )
    batch_size: int = Field(
        default=100,
        ge=1,
        le=100,
        description="Maximum number of chunk texts sent per Gemini embedding batch request.",
    )
    request_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="HTTP request timeout in seconds for embedding API calls.",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum retries for transient rate-limit, timeout, and 5xx errors.",
    )
    retry_base_delay_seconds: float = Field(
        default=0.5,
        ge=0.0,
        description="Initial exponential backoff delay in seconds between retries.",
    )


class EmbeddedChunkRecord(BaseModel):
    """Association between an input document chunk and its validated embedding vector."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    parent_document_id: str | None = Field(default=None)
    embedding: list[float] = Field(..., min_length=1)
    dimension: int = Field(..., ge=1)
    text_char_count: int = Field(..., ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_vector_and_dimension(self) -> EmbeddedChunkRecord:
        validate_embedding_vector(self.embedding)
        if len(self.embedding) != self.dimension:
            raise ValueError(
                f"Embedding length ({len(self.embedding)}) does not match dimension ({self.dimension})."
            )
        return self


class DocumentEmbeddingResult(BaseModel):
    """Structured result returned after generating embeddings for document chunks."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    task_type: EmbeddingTaskType = Field(default=EmbeddingTaskType.RETRIEVAL_DOCUMENT)
    dimension: int = Field(..., ge=1)
    total_chunks: int = Field(..., ge=1)
    batch_count: int = Field(..., ge=1)
    records: list[EmbeddedChunkRecord] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_batch_consistency(self) -> DocumentEmbeddingResult:
        if len(self.records) != self.total_chunks:
            raise ValueError(
                f"records count ({len(self.records)}) does not match total_chunks ({self.total_chunks})."
            )
        for record in self.records:
            if record.dimension != self.dimension:
                raise ValueError(
                    f"Chunk '{record.chunk_id}' has dimension {record.dimension}, "
                    f"expected {self.dimension}."
                )
        return self


class QueryEmbeddingResult(BaseModel):
    """Structured result returned after generating an embedding for a search query."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    task_type: EmbeddingTaskType = Field(default=EmbeddingTaskType.RETRIEVAL_QUERY)
    dimension: int = Field(..., ge=1)
    embedding: list[float] = Field(..., min_length=1)
    query_char_count: int = Field(..., ge=1)

    @model_validator(mode="after")
    def _validate_query_vector(self) -> QueryEmbeddingResult:
        validate_embedding_vector(self.embedding)
        if len(self.embedding) != self.dimension:
            raise ValueError(
                f"Query embedding length ({len(self.embedding)}) does not match "
                f"dimension ({self.dimension})."
            )
        return self
