"""Pydantic V2 schemas for document loading, validation, and standardized metadata."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SupportedFileType(str, Enum):
    """Document formats supported by the ingestion pipeline."""

    PDF = "pdf"
    TXT = "txt"


class DuplicatePolicy(str, Enum):
    """How duplicate filenames within a multi-document batch should be handled."""

    DISAMBIGUATE = "disambiguate"
    SKIP = "skip"
    ERROR = "error"


class UploadedDocumentInput(BaseModel):
    """In-memory representation of an uploaded document payload."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(..., min_length=1, description="Original uploaded filename.")
    content: bytes = Field(..., description="Raw document byte payload.")
    content_type: str | None = Field(
        default=None,
        description="Optional MIME content type reported by the upload client.",
    )


class ValidatedFileInfo(BaseModel):
    """Validated file descriptor passed from FileValidator to DocumentExtractor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_path: Path = Field(..., description="Resolved local path ready for extraction.")
    source_filename: str = Field(..., min_length=1, description="Original filename.")
    source_display: str = Field(..., min_length=1, description="Normalized source label.")
    file_type: SupportedFileType = Field(..., description="Detected supported format.")
    file_size_bytes: int = Field(..., ge=1, description="Byte size of the validated file.")
    content_sha256: str = Field(
        ...,
        min_length=64,
        max_length=64,
        description="SHA-256 hex digest of raw file bytes.",
    )


class DocumentMetadata(BaseModel):
    """Standardized metadata contract attached to every LangChain Document."""

    model_config = ConfigDict(extra="allow")

    document_id: str = Field(..., min_length=1, description="Unique identifier per ingested file.")
    source: str = Field(..., min_length=1, description="Standardized source reference.")
    source_filename: str = Field(..., min_length=1, description="Original basename of the file.")
    resolved_filename: str = Field(
        ...,
        min_length=1,
        description="Batch-unique filename (disambiguated if duplicates exist).",
    )
    file_type: SupportedFileType = Field(..., description="Document format ('pdf' or 'txt').")
    file_size_bytes: int = Field(..., ge=1, description="File size in bytes.")
    content_sha256: str = Field(..., min_length=64, max_length=64)
    page: int = Field(..., ge=0, description="Zero-based internal page index.")
    page_number: int = Field(..., ge=1, description="One-based page number for citations.")
    total_pages: int = Field(..., ge=1, description="Total page count of the source document.")
    citation_label: str = Field(..., min_length=1, description="Human-readable citation label.")
    loaded_at: str = Field(..., min_length=1, description="UTC ISO-8601 ingestion timestamp.")

    @model_validator(mode="after")
    def _validate_page_indexing(self) -> DocumentMetadata:
        if self.page_number != self.page + 1:
            raise ValueError(
                f"page_number ({self.page_number}) must equal page + 1 ({self.page + 1})."
            )
        if self.page >= self.total_pages:
            raise ValueError(
                f"Zero-based page index ({self.page}) must be less than "
                f"total_pages ({self.total_pages})."
            )
        return self
