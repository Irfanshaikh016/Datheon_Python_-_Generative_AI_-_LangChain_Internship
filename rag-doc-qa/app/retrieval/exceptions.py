"""Structured exception hierarchy for semantic document retrieval."""

from __future__ import annotations


class RetrievalError(Exception):
    """Base exception for all semantic retrieval failures."""


class EmptyQueryError(RetrievalError, ValueError):
    """Raised when a retrieval query is empty or whitespace-only."""


class InvalidRetrievalConfigError(RetrievalError, ValueError):
    """Raised when retrieval configuration parameters (e.g. top_k, max_distance) are invalid."""


class InvalidMetadataFilterError(RetrievalError, ValueError):
    """Raised when metadata filters are empty, malformed, or contain unsafe operators."""


class MissingVectorDatabaseError(RetrievalError):
    """Raised when the configured persistent ChromaDB directory or database file does not exist."""


class RetrievalCollectionNotFoundError(RetrievalError):
    """Raised when the target ChromaDB collection does not exist."""


class RetrievalDimensionMismatchError(RetrievalError, ValueError):
    """Raised when the query embedding dimension differs from stored collection vectors."""


class QueryEmbeddingFailureError(RetrievalError):
    """Raised when query embedding generation fails in the upstream embedding service."""


class RetrievalExecutionError(RetrievalError):
    """Raised when similarity search fails unexpectedly against ChromaDB."""
