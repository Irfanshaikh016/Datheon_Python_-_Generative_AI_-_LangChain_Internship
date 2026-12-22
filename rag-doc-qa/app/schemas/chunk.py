"""Pydantic V2 schemas for recursive text splitting and chunk traceability."""

from __future__ import annotations

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_CHUNK_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class ChunkingConfig(BaseModel):
    """Adjustable configuration controlling RecursiveCharacterTextSplitter behavior."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_size: int = Field(
        default=1000,
        ge=1,
        description="Maximum character length of each text chunk.",
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        description="Target overlapping characters shared between consecutive chunks.",
    )
    separators: tuple[str, ...] = Field(
        default=DEFAULT_CHUNK_SEPARATORS,
        min_length=1,
        description="Ordered hierarchy of separators used for recursive splitting.",
    )
    keep_separator: bool = Field(
        default=True,
        description="Whether matched separators are kept in split chunks.",
    )
    strip_whitespace: bool = Field(
        default=True,
        description="Whether leading and trailing whitespace is stripped from chunks.",
    )
    add_start_index: bool = Field(
        default=True,
        description="Whether to record character start_index within the parent text.",
    )

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than "
                f"chunk_size ({self.chunk_size})."
            )
        return self


class ChunkMetadata(BaseModel):
    """Standardized metadata contract attached to every output chunk Document."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str = Field(..., min_length=1, description="Globally unique chunk identifier.")
    parent_document_id: str = Field(
        ...,
        min_length=1,
        description="Identifier linking this chunk back to its parent document.",
    )
    document_id: str = Field(..., min_length=1, description="Parent document identifier.")
    chunk_index: int = Field(
        ...,
        ge=0,
        description="Zero-based index of this chunk within its parent document.",
    )
    page_chunk_index: int = Field(
        ...,
        ge=0,
        description="Zero-based index of this chunk within its source page.",
    )
    total_document_chunks: int = Field(
        ...,
        ge=1,
        description="Total number of chunks produced for the parent document.",
    )
    chunk_char_count: int = Field(..., ge=1, description="Character length of chunk text.")
    chunk_size_config: int = Field(..., ge=1, description="Configured chunk_size used.")
    chunk_overlap_config: int = Field(..., ge=0, description="Configured chunk_overlap used.")
    start_index: int | None = Field(
        default=None,
        description="Zero-based character offset in the parent page text, if available.",
    )
    page: int | None = Field(
        default=None,
        ge=0,
        description="Preserved zero-based internal page index from source document.",
    )
    page_number: int | None = Field(
        default=None,
        ge=1,
        description="Preserved one-based page number for display citations.",
    )

    @model_validator(mode="after")
    def _validate_page_consistency(self) -> ChunkMetadata:
        if self.page is not None and self.page_number is not None:
            if self.page_number != self.page + 1:
                raise ValueError(
                    f"page_number ({self.page_number}) must equal page + 1 ({self.page + 1})."
                )
        return self


class ChunkingResult(BaseModel):
    """Structured batch output returned by split_documents_structured."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    chunks: list[Document] = Field(default_factory=list)
    total_input_documents: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    skipped_empty_documents: int = Field(..., ge=0)
    chunk_size: int = Field(..., ge=1)
    chunk_overlap: int = Field(..., ge=0)
