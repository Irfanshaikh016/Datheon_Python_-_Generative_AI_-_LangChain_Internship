"""Pydantic V2 request, filter, chunk, and response schemas for semantic retrieval."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SAFE_FILTER_KEY_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]+$")


def _normalize_string_list(values: list[str] | None, *, field_name: str) -> list[str] | None:
    if values is None:
        return None
    if len(values) == 0:
        raise ValueError(f"{field_name} cannot be an empty list; omit or pass None instead.")

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Each entry in {field_name} must be a non-empty string.")
        stripped = item.strip()
        if stripped not in seen:
            seen.add(stripped)
            cleaned.append(stripped)
    return cleaned


class RetrievalFilters(BaseModel):
    """Validated metadata filter criteria for scoped document retrieval."""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[str] | None = Field(
        default=None,
        description="Filter retrieval to one or more parent_document_id values.",
    )
    source_filenames: list[str] | None = Field(
        default=None,
        description="Filter retrieval to one or more source_filename values.",
    )
    extra_metadata: dict[str, str | int | float | bool] | None = Field(
        default=None,
        description="Optional exact-match primitive metadata key-value constraints.",
    )

    @field_validator("document_ids")
    @classmethod
    def _validate_document_ids(cls, value: list[str] | None) -> list[str] | None:
        return _normalize_string_list(value, field_name="document_ids")

    @field_validator("source_filenames")
    @classmethod
    def _validate_source_filenames(cls, value: list[str] | None) -> list[str] | None:
        return _normalize_string_list(value, field_name="source_filenames")

    @field_validator("extra_metadata")
    @classmethod
    def _validate_extra_metadata(
        cls, value: dict[str, str | int | float | bool] | None
    ) -> dict[str, str | int | float | bool] | None:
        if value is None:
            return None
        if len(value) == 0:
            raise ValueError("extra_metadata cannot be an empty dict; omit or pass None instead.")

        validated: dict[str, str | int | float | bool] = {}
        for key, val in value.items():
            if not isinstance(key, str) or not _SAFE_FILTER_KEY_PATTERN.match(key):
                raise ValueError(
                    f"Unsafe or invalid metadata filter key {key!r}. "
                    "Keys must match ^[a-zA-Z0-9_.-]+$."
                )
            if isinstance(val, str) and not val.strip():
                raise ValueError(f"Metadata filter value for '{key}' cannot be empty.")
            validated[key] = val.strip() if isinstance(val, str) else val
        return validated


class RetrievalRequest(BaseModel):
    """Input payload for semantic similarity retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., description="Natural-language query text.")
    top_k: int | None = Field(default=None, ge=1, le=100)
    max_distance: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional maximum Chroma distance cutoff (smaller = closer match).",
    )
    filters: RetrievalFilters | None = Field(default=None)
    collection_name: str | None = Field(default=None, min_length=1)


class RetrievedChunk(BaseModel):
    """Single retrieved document chunk with provenance and distance score (no embeddings)."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    parent_document_id: str | None = Field(default=None)
    content: str = Field(..., min_length=1)
    source_filename: str | None = Field(default=None)
    resolved_filename: str | None = Field(default=None)
    page: int | None = Field(default=None, ge=0, description="Zero-based internal page index.")
    page_number: int | None = Field(
        default=None,
        ge=1,
        description="One-based display page number.",
    )
    citation_label: str | None = Field(default=None)
    distance: float = Field(
        ...,
        description="Raw ChromaDB vector distance (smaller values indicate closer matches).",
    )
    distance_metric: str = Field(
        ...,
        min_length=1,
        description="ChromaDB HNSW distance space (e.g., cosine, l2, ip).",
    )
    rank: int = Field(..., ge=1, description="1-based rank ordered by increasing distance.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResponse(BaseModel):
    """Structured response returned by SemanticRetrievalService."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1)
    collection_name: str = Field(..., min_length=1)
    top_k: int = Field(..., ge=1)
    max_distance: float | None = Field(default=None, ge=0.0)
    applied_filters: dict[str, Any] | None = Field(default=None)
    total_candidates: int = Field(..., ge=0)
    retrieval_count: int = Field(..., ge=0)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    message: str | None = Field(default=None)
