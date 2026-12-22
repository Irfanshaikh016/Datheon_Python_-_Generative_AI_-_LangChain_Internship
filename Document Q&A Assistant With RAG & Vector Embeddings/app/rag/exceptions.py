"""Structured exception hierarchy for the RAG question-answering pipeline."""

from __future__ import annotations


class RAGError(Exception):
    """Base exception for all RAG pipeline failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        self.status_code = status_code
        self.retryable = retryable
        super().__init__(message)


class InvalidQuestionError(RAGError, ValueError):
    """Raised when the user question is empty, whitespace-only, or invalid."""


class InvalidRAGConfigError(RAGError, ValueError):
    """Raised when RAG configuration parameters are invalid."""


class RAGConfigurationError(RAGError):
    """Raised when required Gemini API credentials or model settings are missing."""


class ContextConstructionError(RAGError):
    """Raised when retrieved chunks cannot be assembled into a valid LLM context."""


class RAGRetrievalError(RAGError):
    """Raised when the retrieval stage fails prior to answer generation."""


class RAGAuthenticationError(RAGError):
    """Raised when Gemini LLM authentication fails (HTTP 401/403)."""


class RAGRateLimitError(RAGError):
    """Raised when Gemini LLM rate limits or quotas are exceeded (HTTP 429)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 429,
        retryable: bool = True,
    ) -> None:
        super().__init__(message, status_code=status_code, retryable=retryable)


class RAGTimeoutError(RAGError):
    """Raised when a Gemini LLM request exceeds its timeout."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 504,
        retryable: bool = True,
    ) -> None:
        super().__init__(message, status_code=status_code, retryable=retryable)


class RAGServerError(RAGError):
    """Raised when the Gemini LLM endpoint returns an upstream 5xx server error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 500,
        retryable: bool = True,
    ) -> None:
        super().__init__(message, status_code=status_code, retryable=retryable)


class MalformedLLMResponseError(RAGError):
    """Raised when the LLM returns empty, non-JSON, schema-invalid, or fabricated-citation output."""
