"""Query embedding adapter delegating to the Phase 4 GeminiEmbeddingService."""

from __future__ import annotations

from app.core.logging import get_logger
from app.embeddings.exceptions import EmbeddingError, EmptyEmbeddingInputError
from app.embeddings.service import GeminiEmbeddingService
from app.retrieval.exceptions import EmptyQueryError, QueryEmbeddingFailureError
from app.schemas.embedding import QueryEmbeddingResult

logger = get_logger("retrieval.query_embedder")


class QueryEmbeddingAdapter:
    """Validates natural-language queries and delegates embedding to GeminiEmbeddingService."""

    def __init__(self, embedding_service: GeminiEmbeddingService) -> None:
        if not isinstance(embedding_service, GeminiEmbeddingService):
            raise TypeError("embedding_service must be an instance of GeminiEmbeddingService.")
        self._embedding_service = embedding_service

    def embed(self, query: str) -> tuple[str, QueryEmbeddingResult]:
        """Validate *query* and return normalized query text plus its QueryEmbeddingResult."""
        if not isinstance(query, str) or not query.strip():
            raise EmptyQueryError("Retrieval query must be a non-empty string.")

        cleaned_query = query.strip()
        try:
            result = self._embedding_service.embed_query(cleaned_query)
        except EmptyEmbeddingInputError as exc:
            raise EmptyQueryError(str(exc)) from exc
        except EmbeddingError as exc:
            logger.error("Query embedding generation failed: %s", type(exc).__name__)
            raise QueryEmbeddingFailureError(
                f"Failed to generate query embedding: {exc}"
            ) from exc

        return cleaned_query, result
