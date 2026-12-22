"""Dedicated Google Gemini embedding generation module."""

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
from app.embeddings.service import GeminiEmbeddingService

__all__ = [
    "EmbeddingAuthenticationError",
    "EmbeddingConfigurationError",
    "EmbeddingError",
    "EmbeddingRateLimitError",
    "EmbeddingServerError",
    "EmbeddingTimeoutError",
    "EmptyEmbeddingInputError",
    "GeminiEmbeddingService",
    "InvalidEmbeddingResponseError",
]
