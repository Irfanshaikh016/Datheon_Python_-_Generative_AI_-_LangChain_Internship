"""Centralized FastAPI exception handlers mapping domain errors to safe HTTP responses."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.chunking.exceptions import ChunkingError
from app.core.logging import _SHARED_FILTER, get_logger
from app.document_loader.exceptions import (
    CorruptedDocumentError,
    DocumentLoadingError,
    DocumentNotFoundError,
    DuplicateFilenameError,
    EmptyDocumentError,
    FileSizeExceededError,
    UnsupportedFileFormatError,
)
from app.embeddings.exceptions import (
    EmbeddingAuthenticationError,
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingRateLimitError,
    EmbeddingServerError,
    EmbeddingTimeoutError,
    EmptyEmbeddingInputError,
    InvalidEmbeddingResponseError,
)
from app.rag.exceptions import (
    ContextConstructionError,
    InvalidQuestionError,
    InvalidRAGConfigError,
    MalformedLLMResponseError,
    RAGAuthenticationError,
    RAGConfigurationError,
    RAGError,
    RAGRateLimitError,
    RAGRetrievalError,
    RAGServerError,
    RAGTimeoutError,
)
from app.retrieval.exceptions import (
    EmptyQueryError,
    InvalidMetadataFilterError,
    InvalidRetrievalConfigError,
    MissingVectorDatabaseError,
    QueryEmbeddingFailureError,
    RetrievalCollectionNotFoundError,
    RetrievalDimensionMismatchError,
    RetrievalError,
    RetrievalExecutionError,
)
from app.schemas.api import ErrorResponse
from app.vectorstore.exceptions import (
    CollectionNotFoundError,
    DocumentNotIndexedError,
    DuplicateChunkError,
    DuplicateDocumentError,
    InvalidVectorRecordError,
    PartialInsertionError,
    VectorDimensionMismatchError,
    VectorPersistenceError,
    VectorStoreError,
    VectorStoreInitializationError,
)

logger = get_logger("api.errors")


def _safe_message(text: str) -> str:
    return _SHARED_FILTER.redact_text(text)


def _error_response(
    *,
    status_code: int,
    error_code: str,
    message: str,
    detail: object | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error_code=error_code,
        message=_safe_message(message),
        detail=detail,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def _iter_cause_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return chain


def _map_document_loading_error(exc: DocumentLoadingError) -> tuple[int, str, str]:
    if isinstance(exc, UnsupportedFileFormatError):
        return status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "UNSUPPORTED_FILE_FORMAT", str(exc)
    if isinstance(exc, FileSizeExceededError):
        return status.HTTP_413_CONTENT_TOO_LARGE, "FILE_TOO_LARGE", str(exc)
    if isinstance(
        exc,
        (EmptyDocumentError, CorruptedDocumentError, DocumentNotFoundError, DuplicateFilenameError),
    ):
        return status.HTTP_400_BAD_REQUEST, "INVALID_DOCUMENT", str(exc)
    return status.HTTP_400_BAD_REQUEST, "DOCUMENT_LOADING_ERROR", str(exc)


def _map_embedding_error(exc: EmbeddingError) -> tuple[int, str, str]:
    if isinstance(exc, EmbeddingRateLimitError):
        return status.HTTP_429_TOO_MANY_REQUESTS, "RATE_LIMIT_EXCEEDED", str(exc)
    if isinstance(exc, EmbeddingConfigurationError):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "EMBEDDING_SERVICE_UNCONFIGURED",
            "Embedding service is not configured. Check GEMINI_API_KEY.",
        )
    if isinstance(exc, EmbeddingAuthenticationError):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "UPSTREAM_AUTH_FAILED",
            "Upstream Gemini authentication failed.",
        )
    if isinstance(exc, (EmbeddingTimeoutError, EmbeddingServerError)):
        return status.HTTP_503_SERVICE_UNAVAILABLE, "EMBEDDING_SERVICE_UNAVAILABLE", str(exc)
    if isinstance(exc, InvalidEmbeddingResponseError):
        return status.HTTP_503_SERVICE_UNAVAILABLE, "INVALID_EMBEDDING_RESPONSE", str(exc)
    if isinstance(exc, EmptyEmbeddingInputError):
        return status.HTTP_400_BAD_REQUEST, "EMPTY_EMBEDDING_INPUT", str(exc)
    return status.HTTP_503_SERVICE_UNAVAILABLE, "EMBEDDING_ERROR", str(exc)


def _map_vectorstore_error(exc: VectorStoreError) -> tuple[int, str, str]:
    if isinstance(exc, (DocumentNotIndexedError, CollectionNotFoundError)):
        return status.HTTP_404_NOT_FOUND, "DOCUMENT_NOT_FOUND", str(exc)
    if isinstance(
        exc,
        (
            DuplicateChunkError,
            DuplicateDocumentError,
            InvalidVectorRecordError,
            VectorDimensionMismatchError,
        ),
    ):
        return status.HTTP_400_BAD_REQUEST, "INVALID_VECTOR_OPERATION", str(exc)
    if isinstance(
        exc,
        (VectorStoreInitializationError, VectorPersistenceError, PartialInsertionError),
    ):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "VECTOR_STORE_UNAVAILABLE",
            "Vector database operation failed.",
        )
    return status.HTTP_503_SERVICE_UNAVAILABLE, "VECTOR_STORE_ERROR", "Vector database error."


def _map_retrieval_error(exc: RetrievalError) -> tuple[int, str, str]:
    if isinstance(exc, (EmptyQueryError, InvalidMetadataFilterError, InvalidRetrievalConfigError, RetrievalDimensionMismatchError)):
        return status.HTTP_400_BAD_REQUEST, "INVALID_RETRIEVAL_REQUEST", str(exc)
    if isinstance(exc, RetrievalCollectionNotFoundError):
        return status.HTTP_404_NOT_FOUND, "COLLECTION_NOT_FOUND", str(exc)

    for cause in _iter_cause_chain(exc):
        if cause is exc:
            continue
        if isinstance(cause, EmbeddingError):
            return _map_embedding_error(cause)
        if isinstance(cause, VectorStoreError):
            return _map_vectorstore_error(cause)

    if isinstance(exc, QueryEmbeddingFailureError):
        return status.HTTP_503_SERVICE_UNAVAILABLE, "QUERY_EMBEDDING_FAILED", str(exc)
    if isinstance(exc, (MissingVectorDatabaseError, RetrievalExecutionError)):
        return status.HTTP_503_SERVICE_UNAVAILABLE, "RETRIEVAL_UNAVAILABLE", str(exc)
    return status.HTTP_503_SERVICE_UNAVAILABLE, "RETRIEVAL_ERROR", str(exc)


def _map_rag_error(exc: RAGError) -> tuple[int, str, str]:
    if isinstance(exc, (InvalidQuestionError, InvalidRAGConfigError, ContextConstructionError)):
        return status.HTTP_400_BAD_REQUEST, "INVALID_QUERY_REQUEST", str(exc)
    if isinstance(exc, RAGRateLimitError):
        return status.HTTP_429_TOO_MANY_REQUESTS, "RATE_LIMIT_EXCEEDED", str(exc)
    if isinstance(exc, RAGConfigurationError):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "LLM_SERVICE_UNCONFIGURED",
            "Answer generation service is not configured. Check GEMINI_API_KEY.",
        )
    if isinstance(exc, RAGAuthenticationError):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "UPSTREAM_AUTH_FAILED",
            "Upstream Gemini authentication failed.",
        )
    if isinstance(exc, (RAGTimeoutError, RAGServerError, MalformedLLMResponseError)):
        return status.HTTP_503_SERVICE_UNAVAILABLE, "LLM_SERVICE_UNAVAILABLE", str(exc)
    if isinstance(exc, RAGRetrievalError):
        for cause in _iter_cause_chain(exc):
            if isinstance(cause, RetrievalError):
                return _map_retrieval_error(cause)
        return status.HTTP_503_SERVICE_UNAVAILABLE, "RETRIEVAL_UNAVAILABLE", str(exc)
    return status.HTTP_503_SERVICE_UNAVAILABLE, "RAG_ERROR", str(exc)


def register_exception_handlers(application: FastAPI) -> None:
    """Register centralized exception handlers on the FastAPI application."""

    @application.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": _safe_message(str(err.get("msg", "Invalid value"))),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="VALIDATION_ERROR",
            message="Request validation failed.",
            detail=sanitized_errors,
        )

    @application.exception_handler(DocumentLoadingError)
    async def _document_loading_handler(
        _request: Request,
        exc: DocumentLoadingError,
    ) -> JSONResponse:
        code, err_code, msg = _map_document_loading_error(exc)
        return _error_response(status_code=code, error_code=err_code, message=msg)

    @application.exception_handler(ChunkingError)
    async def _chunking_handler(_request: Request, exc: ChunkingError) -> JSONResponse:
        return _error_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CHUNKING_ERROR",
            message=str(exc),
        )

    @application.exception_handler(EmbeddingError)
    async def _embedding_handler(_request: Request, exc: EmbeddingError) -> JSONResponse:
        code, err_code, msg = _map_embedding_error(exc)
        return _error_response(status_code=code, error_code=err_code, message=msg)

    @application.exception_handler(VectorStoreError)
    async def _vectorstore_handler(_request: Request, exc: VectorStoreError) -> JSONResponse:
        code, err_code, msg = _map_vectorstore_error(exc)
        return _error_response(status_code=code, error_code=err_code, message=msg)

    @application.exception_handler(RetrievalError)
    async def _retrieval_handler(_request: Request, exc: RetrievalError) -> JSONResponse:
        code, err_code, msg = _map_retrieval_error(exc)
        return _error_response(status_code=code, error_code=err_code, message=msg)

    @application.exception_handler(RAGError)
    async def _rag_handler(_request: Request, exc: RAGError) -> JSONResponse:
        code, err_code, msg = _map_rag_error(exc)
        return _error_response(status_code=code, error_code=err_code, message=msg)

    @application.exception_handler(Exception)
    async def _unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.error("Unhandled API exception (%s).", type(exc).__name__)
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
        )
