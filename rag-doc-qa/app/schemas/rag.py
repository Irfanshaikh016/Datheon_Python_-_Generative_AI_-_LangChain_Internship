"""Pydantic V2 request, citation, LLM payload, and response schemas for RAG QA."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.retrieval import RetrievalFilters

INSUFFICIENT_EVIDENCE_ANSWER = "The answer is not available in the uploaded documents."


class RAGCitation(BaseModel):
    """Verified citation referencing an actually retrieved document chunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    parent_document_id: str | None = Field(default=None)
    source_filename: str = Field(..., min_length=1)
    resolved_filename: str | None = Field(default=None)
    page: int | None = Field(default=None, ge=0, description="Zero-based internal page index.")
    page_number: int | None = Field(
        default=None,
        ge=1,
        description="One-based display page number when available.",
    )
    page_status: Literal["available", "unavailable"] = Field(
        ...,
        description="Indicates whether page numbering is available for the cited chunk.",
    )
    citation_label: str = Field(..., min_length=1)
    distance: float | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_page_fields(self) -> RAGCitation:
        if self.page is not None and self.page_number is not None:
            if self.page_number != self.page + 1:
                raise ValueError(
                    f"page_number ({self.page_number}) must equal page + 1 ({self.page + 1})."
                )
        if self.page_status == "available" and self.page_number is None:
            raise ValueError("page_number must be present when page_status is 'available'.")
        if self.page_status == "unavailable" and self.page_number is not None:
            raise ValueError("page_number must be None when page_status is 'unavailable'.")
        return self


class LLMAnswerPayload(BaseModel):
    """Structured JSON output contract expected from the Gemini answer generator."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = Field(...)
    has_conflicting_evidence: bool = Field(default=False)
    conflict_summary: str | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_answer_content(self) -> LLMAnswerPayload:
        if not self.answer.strip():
            raise ValueError("LLM answer must not be empty or whitespace-only.")
        return self


class RAGRequest(BaseModel):
    """Input request for the end-to-end RAG question-answering pipeline."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., description="Natural-language user question.")
    top_k: int | None = Field(default=None, ge=1, le=100)
    max_distance: float | None = Field(default=None, ge=0.0)
    filters: RetrievalFilters | None = Field(default=None)
    collection_name: str | None = Field(default=None, min_length=1)
    max_context_chars: int | None = Field(default=None, ge=100)


class RAGResponse(BaseModel):
    """Grounded RAG answer response with verified citations and execution metadata."""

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
