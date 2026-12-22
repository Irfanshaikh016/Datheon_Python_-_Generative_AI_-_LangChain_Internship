"""Pydantic V2 request and response schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.rag import RAGCitation
from app.schemas.vectorstore import ConflictPolicy, IndexedDocumentMetadataSummary


class ErrorResponse(BaseModel):
    """Uniform, sanitized error response payload (never includes stack traces or secrets)."""

    model_config = ConfigDict(extra="forbid")

    error_code: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    detail: Any | None = Field(default=None)


class UploadedDocumentSummary(BaseModel):
    """Per-document indexing outcome returned by POST /documents/upload."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1)
    resolved_filename: str = Field(..., min_length=1)
    file_type: str = Field(..., min_length=1)
    page_count: int = Field(..., ge=1)
    chunk_count: int = Field(..., ge=1)
    status: Literal["indexed", "skipped"]


class DocumentUploadResponse(BaseModel):
    """Batch ingestion summary returned by POST /documents/upload."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str = Field(..., min_length=1)
    conflict_policy: ConflictPolicy
    total_files_processed: int = Field(..., ge=1)
    total_chunks_indexed: int = Field(..., ge=0)
    total_chunks_skipped: int = Field(..., ge=0)
    total_chunks_replaced: int = Field(..., ge=0)
    documents: list[UploadedDocumentSummary] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Metadata-only inventory of indexed documents returned by GET /documents."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str = Field(..., min_length=1)
    total_documents: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    documents: list[IndexedDocumentMetadataSummary] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    """Confirmation payload returned by DELETE /documents/{document_id}."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=1)
    collection_name: str = Field(..., min_length=1)
    deleted: bool
    deleted_chunk_count: int = Field(..., ge=0)
    message: str = Field(..., min_length=1)


class QueryRequest(BaseModel):
    """Validated HTTP request body for POST /query."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., description="Natural-language question about indexed documents.")
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of parent_document_id values to restrict retrieval.",
    )
    source_filenames: list[str] | None = Field(
        default=None,
        description="Optional list of source_filename values to restrict retrieval.",
    )
    top_k: int | None = Field(default=None, ge=1, le=100)
    max_distance: float | None = Field(default=None, ge=0.0)
    max_context_chars: int | None = Field(default=None, ge=100)


class QueryResponse(BaseModel):
    """HTTP response payload returned by POST /query."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    citations: list[RAGCitation] = Field(default_factory=list)
    retrieval_count: int = Field(..., ge=0)
    context_chunks_used: int = Field(..., ge=0)
    context_truncated: bool = Field(default=False)
    insufficient_evidence: bool
    has_conflicting_evidence: bool = Field(default=False)
    model: str = Field(..., min_length=1)
    collection_name: str = Field(..., min_length=1)
    applied_filters: dict[str, Any] | None = Field(default=None)
