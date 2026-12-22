"""Pydantic V2 schemas for persistent ChromaDB vector storage operations."""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_CHROMA_COLLECTION_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")


class ConflictPolicy(str, Enum):
    """Behavior when indexing documents or chunk IDs that already exist in ChromaDB."""

    REJECT = "reject"
    SKIP_EXISTING = "skip_existing"
    REPLACE = "replace"


class VectorStoreConfig(BaseModel):
    """Centralized configuration for persistent ChromaDB storage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    persist_directory: Path = Field(..., description="Local directory where ChromaDB persists data.")
    collection_name: str = Field(default="documents", description="Target ChromaDB collection name.")
    insert_batch_size: int = Field(
        default=100,
        ge=1,
        le=5000,
        description="Number of chunk records inserted per ChromaDB batch call.",
    )
    distance_metric: Literal["cosine", "l2", "ip"] = Field(
        default="cosine",
        description="HNSW vector similarity space configured on collection creation.",
    )

    @field_validator("collection_name", mode="before")
    @classmethod
    def _validate_collection_name(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("collection_name must be a string.")
        cleaned = value.strip()
        if not _CHROMA_COLLECTION_PATTERN.match(cleaned):
            raise ValueError(
                "collection_name must be 3-63 characters, start and end with "
                "alphanumeric characters, and contain only [a-zA-Z0-9._-]."
            )
        return cleaned


class StoredChunkRecord(BaseModel):
    """Canonical representation of a chunk stored in and inspected from ChromaDB."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    parent_document_id: str | None = Field(default=None)
    page_content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = Field(default=None)
    dimension: int | None = Field(default=None, ge=1)


class VectorIndexResult(BaseModel):
    """Structured outcome returned after persisting embedded chunks to ChromaDB."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str = Field(..., min_length=1)
    conflict_policy: ConflictPolicy
    inserted_count: int = Field(..., ge=0)
    skipped_count: int = Field(..., ge=0)
    replaced_count: int = Field(..., ge=0)
    batch_count: int = Field(..., ge=0)
    dimension: int | None = Field(default=None, ge=1)
    inserted_chunk_ids: list[str] = Field(default_factory=list)
    skipped_chunk_ids: list[str] = Field(default_factory=list)
    parent_document_ids: list[str] = Field(default_factory=list)


class DocumentDeletionResult(BaseModel):
    """Structured outcome returned when deleting a document's vectors from ChromaDB."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str = Field(..., min_length=1)
    parent_document_id: str = Field(..., min_length=1)
    deleted: bool
    deleted_chunk_count: int = Field(..., ge=0)
    deleted_chunk_ids: list[str] = Field(default_factory=list)


class CollectionStats(BaseModel):
    """Non-sensitive inspection summary of a ChromaDB collection."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str = Field(..., min_length=1)
    persist_directory: str = Field(..., min_length=1)
    total_chunks: int = Field(..., ge=0)
    unique_document_count: int = Field(..., ge=0)
    parent_document_ids: list[str] = Field(default_factory=list)
    source_filenames: list[str] = Field(default_factory=list)
    embedding_dimension: int | None = Field(default=None, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IndexedDocumentMetadataSummary(BaseModel):
    """Aggregated metadata summary for a single indexed document (no raw content)."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1)
    resolved_filename: str | None = Field(default=None)
    chunk_count: int = Field(..., ge=1)
    file_type: str | None = Field(default=None)
    total_pages: int | None = Field(default=None, ge=1)
    file_size_bytes: int | None = Field(default=None, ge=1)
    loaded_at: str | None = Field(default=None)
    content_sha256: str | None = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)
