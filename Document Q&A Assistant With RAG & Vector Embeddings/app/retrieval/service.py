"""High-level semantic retrieval service orchestrating embedding, filtering, and search."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.embeddings.service import GeminiEmbeddingService
from app.retrieval.config import RetrievalConfig
from app.retrieval.exceptions import InvalidRetrievalConfigError
from app.retrieval.filters import MetadataFilterBuilder
from app.retrieval.query_embedder import QueryEmbeddingAdapter
from app.retrieval.schemas import (
    RetrievalFilters,
    RetrievalRequest,
    RetrievalResponse,
)
from app.retrieval.searcher import ChromaSimilaritySearcher
from app.vectorstore.service import ChromaVectorStoreService

logger = get_logger("retrieval.service")


class SemanticRetrievalService:
    """Orchestrates query embedding, metadata filter compilation, and ChromaDB similarity search."""

    def __init__(
        self,
        *,
        embedding_service: GeminiEmbeddingService,
        vectorstore_service: ChromaVectorStoreService,
        config: RetrievalConfig | None = None,
        settings: Settings | None = None,
    ) -> None:
        active_settings = settings or get_settings()
        self.config = config or RetrievalConfig.from_settings(active_settings)
        self.query_embedder = QueryEmbeddingAdapter(embedding_service)
        self.searcher = ChromaSimilaritySearcher(vectorstore_service)

    @classmethod
    def from_services(
        cls,
        *,
        embedding_service: GeminiEmbeddingService,
        vectorstore_service: ChromaVectorStoreService,
        settings: Settings | None = None,
        top_k: int | None = None,
        max_distance: float | None = None,
        collection_name: str | None = None,
    ) -> SemanticRetrievalService:
        """Construct SemanticRetrievalService from existing services and optional overrides."""
        active_settings = settings or get_settings()
        base = RetrievalConfig.from_settings(active_settings)
        updates: dict[str, Any] = {}
        if top_k is not None:
            updates["top_k"] = top_k
        if max_distance is not None:
            updates["max_distance"] = max_distance
        if collection_name is not None:
            updates["collection_name"] = collection_name

        try:
            config = (
                RetrievalConfig.model_validate({**base.model_dump(), **updates})
                if updates
                else base
            )
        except ValidationError as exc:
            raise InvalidRetrievalConfigError(f"Invalid retrieval configuration: {exc}") from exc

        return cls(
            embedding_service=embedding_service,
            vectorstore_service=vectorstore_service,
            config=config,
            settings=active_settings,
        )

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Execute semantic similarity retrieval for a structured RetrievalRequest."""
        effective_top_k = request.top_k if request.top_k is not None else self.config.top_k
        effective_max_distance = (
            request.max_distance
            if request.max_distance is not None
            else self.config.max_distance
        )
        target_collection = request.collection_name or self.config.collection_name

        cleaned_query, query_embedding = self.query_embedder.embed(request.query)
        where_filter = MetadataFilterBuilder.build_where_clause(request.filters)

        search_result = self.searcher.search(
            query_vector=query_embedding.embedding,
            collection_name=target_collection,
            top_k=effective_top_k,
            where_filter=where_filter,
            max_distance=effective_max_distance,
        )

        message: str | None = None
        if not search_result.chunks:
            message = "No matching chunks found for the given query and filters."

        logger.info(
            "Semantic retrieval completed (collection=%s, top_k=%d, candidates=%d, returned=%d, filtered=%s).",
            target_collection,
            effective_top_k,
            search_result.total_candidates,
            len(search_result.chunks),
            where_filter is not None,
        )

        return RetrievalResponse(
            query=cleaned_query,
            collection_name=target_collection,
            top_k=effective_top_k,
            max_distance=effective_max_distance,
            applied_filters=where_filter,
            total_candidates=search_result.total_candidates,
            retrieval_count=len(search_result.chunks),
            chunks=search_result.chunks,
            message=message,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_distance: float | None = None,
        document_ids: list[str] | None = None,
        source_filenames: list[str] | None = None,
        filters: RetrievalFilters | dict[str, Any] | None = None,
        collection_name: str | None = None,
    ) -> RetrievalResponse:
        """Convenience wrapper for natural-language semantic search with optional filters."""
        if top_k is not None and (top_k < 1 or top_k > 100):
            raise InvalidRetrievalConfigError(
                f"top_k must be between 1 and 100, got {top_k}."
            )
        if max_distance is not None and max_distance < 0:
            raise InvalidRetrievalConfigError(
                f"max_distance must be >= 0.0, got {max_distance}."
            )

        resolved_filters = self._merge_convenience_filters(
            document_ids=document_ids,
            source_filenames=source_filenames,
            filters=filters,
        )

        request = RetrievalRequest(
            query=query,
            top_k=top_k,
            max_distance=max_distance,
            filters=resolved_filters,
            collection_name=collection_name,
        )
        return self.retrieve(request)

    @staticmethod
    def _merge_convenience_filters(
        *,
        document_ids: list[str] | None,
        source_filenames: list[str] | None,
        filters: RetrievalFilters | dict[str, Any] | None,
    ) -> RetrievalFilters | None:
        if filters is not None and (document_ids is not None or source_filenames is not None):
            raise InvalidRetrievalConfigError(
                "Provide either 'filters' or 'document_ids'/'source_filenames', not both."
            )

        if filters is not None:
            return MetadataFilterBuilder.normalize_filters(filters)

        if document_ids is not None or source_filenames is not None:
            try:
                return RetrievalFilters(
                    document_ids=document_ids,
                    source_filenames=source_filenames,
                )
            except ValidationError as exc:
                from app.retrieval.exceptions import InvalidMetadataFilterError

                raise InvalidMetadataFilterError(f"Invalid metadata filter: {exc}") from exc

        return None
