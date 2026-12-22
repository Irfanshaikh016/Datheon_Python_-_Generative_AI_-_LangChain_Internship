"""Question-answering endpoint backed by the Phase 7 RAGService."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from app.api.dependencies import get_rag_service
from app.rag import RAGRetrievalError, RAGService
from app.retrieval import (
    InvalidMetadataFilterError,
    MetadataFilterBuilder,
    MissingVectorDatabaseError,
    RetrievalCollectionNotFoundError,
)
from app.schemas.api import QueryRequest, QueryResponse
from app.schemas.rag import INSUFFICIENT_EVIDENCE_ANSWER, RAGRequest
from app.schemas.retrieval import RetrievalFilters

router = APIRouter(tags=["Query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask Document Question",
    description="Answer a natural-language question grounded in indexed documents with verified citations.",
)
async def query_documents(
    body: QueryRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> QueryResponse:
    """Execute the RAG pipeline via the injected RAGService."""
    filters: RetrievalFilters | None = None
    if body.document_ids is not None or body.source_filenames is not None:
        try:
            filters = RetrievalFilters(
                document_ids=body.document_ids,
                source_filenames=body.source_filenames,
            )
        except ValidationError as exc:
            raise InvalidMetadataFilterError(f"Invalid metadata filter: {exc}") from exc

    rag_request = RAGRequest(
        question=body.question,
        top_k=body.top_k,
        max_distance=body.max_distance,
        filters=filters,
        max_context_chars=body.max_context_chars,
    )

    try:
        rag_response = await run_in_threadpool(rag_service.answer_question, rag_request)
    except RAGRetrievalError as exc:
        # When no documents have ever been indexed yet, return an insufficient-evidence response
        # cleanly rather than failing with 503.
        if isinstance(
            exc.__cause__,
            (MissingVectorDatabaseError, RetrievalCollectionNotFoundError),
        ):
            target_collection = rag_service.retrieval_service.config.collection_name
            return QueryResponse(
                question=body.question.strip(),
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                citations=[],
                retrieval_count=0,
                context_chunks_used=0,
                context_truncated=False,
                insufficient_evidence=True,
                has_conflicting_evidence=False,
                model=rag_service.config.model_name,
                collection_name=target_collection,
                applied_filters=MetadataFilterBuilder.build_where_clause(filters),
            )
        raise

    return QueryResponse(**rag_response.model_dump())
