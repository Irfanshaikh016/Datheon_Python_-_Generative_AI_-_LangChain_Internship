"""Dedicated semantic document retrieval module."""

from app.retrieval.config import RetrievalConfig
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
from app.retrieval.filters import MetadataFilterBuilder
from app.retrieval.query_embedder import QueryEmbeddingAdapter
from app.retrieval.schemas import (
    RetrievalFilters,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)
from app.retrieval.searcher import ChromaSimilaritySearcher, SearchResultSet
from app.retrieval.service import SemanticRetrievalService

__all__ = [
    "ChromaSimilaritySearcher",
    "EmptyQueryError",
    "InvalidMetadataFilterError",
    "InvalidRetrievalConfigError",
    "MetadataFilterBuilder",
    "MissingVectorDatabaseError",
    "QueryEmbeddingAdapter",
    "QueryEmbeddingFailureError",
    "RetrievalCollectionNotFoundError",
    "RetrievalConfig",
    "RetrievalDimensionMismatchError",
    "RetrievalError",
    "RetrievalExecutionError",
    "RetrievalFilters",
    "RetrievalRequest",
    "RetrievalResponse",
    "RetrievedChunk",
    "SearchResultSet",
    "SemanticRetrievalService",
]
