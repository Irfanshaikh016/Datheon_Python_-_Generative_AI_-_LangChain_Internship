"""Structured exception hierarchy for Gemini embedding generation."""

from __future__ import annotations


class EmbeddingError(Exception):
    """Base exception for embedding generation failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        batch_index: int | None = None,
    ) -> None:
        self.status_code = status_code
        self.retryable = retryable
        self.batch_index = batch_index
        super().__init__(message)


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when embedding credentials or model settings are missing or invalid."""


class EmptyEmbeddingInputError(EmbeddingError, ValueError):
    """Raised when empty text or an empty chunk sequence is passed for embedding."""


class EmbeddingAuthenticationError(EmbeddingError):
    """Raised on invalid or unauthorized Gemini API credentials (HTTP 401/403)."""


class EmbeddingRateLimitError(EmbeddingError):
    """Raised when Gemini API quota or rate limits are exceeded (HTTP 429)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 429,
        retryable: bool = True,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            retryable=retryable,
            batch_index=batch_index,
        )


class EmbeddingTimeoutError(EmbeddingError):
    """Raised when an embedding request exceeds its network timeout."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 504,
        retryable: bool = True,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            retryable=retryable,
            batch_index=batch_index,
        )


class EmbeddingServerError(EmbeddingError):
    """Raised when the upstream Gemini API returns a 5xx server failure."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 500,
        retryable: bool = True,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            retryable=retryable,
            batch_index=batch_index,
        )


class InvalidEmbeddingResponseError(EmbeddingError):
    """Raised when the embedding API returns malformed, non-finite, or mismatched vectors."""
