"""ChromaDB similarity search execution and score-based filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from chromadb.errors import InvalidArgumentError
from langchain_chroma import Chroma

from app.core.logging import get_logger
from app.document_loader.metadata import format_page_citation
from app.retrieval.exceptions import (
    InvalidMetadataFilterError,
    MissingVectorDatabaseError,
    RetrievalCollectionNotFoundError,
    RetrievalDimensionMismatchError,
    RetrievalExecutionError,
)
from app.retrieval.schemas import RetrievedChunk
from app.vectorstore.exceptions import CollectionNotFoundError, VectorStoreError
from app.vectorstore.service import ChromaVectorStoreService

logger = get_logger("retrieval.searcher")


@dataclass(frozen=True, slots=True)
class SearchResultSet:
    """Raw candidate chunks and collection distance metric before final response wrapping."""

    chunks: list[RetrievedChunk]
    total_candidates: int
    distance_metric: str


class ChromaSimilaritySearcher:
    """Executes vector similarity search against an existing persistent ChromaDB collection."""

    def __init__(self, vectorstore_service: ChromaVectorStoreService) -> None:
        if not isinstance(vectorstore_service, ChromaVectorStoreService):
            raise TypeError(
                "vectorstore_service must be an instance of ChromaVectorStoreService."
            )
        self._vectorstore_service = vectorstore_service

    def search(
        self,
        *,
        query_vector: list[float],
        collection_name: str,
        top_k: int,
        where_filter: dict[str, Any] | None = None,
        max_distance: float | None = None,
    ) -> SearchResultSet:
        """Run similarity search by vector on an existing collection with optional distance cutoff."""
        persist_dir = self._vectorstore_service.client_manager.persist_directory
        if (
            not persist_dir.exists()
            or not persist_dir.is_dir()
            or not (persist_dir / "chroma.sqlite3").exists()
        ):
            raise MissingVectorDatabaseError(
                f"Persistent vector database not found at '{persist_dir}'. "
                "Index documents before running retrieval."
            )

        try:
            collection = self._vectorstore_service.collection_manager.get_collection(
                collection_name
            )
        except CollectionNotFoundError as exc:
            raise RetrievalCollectionNotFoundError(str(exc)) from exc
        except VectorStoreError as exc:
            raise RetrievalExecutionError(str(exc)) from exc

        distance_metric = str(
            (collection.metadata or {}).get("hnsw:space")
            or self._vectorstore_service.config.distance_metric
        )
        total_count = collection.count()
        if total_count == 0:
            logger.info(
                "Collection '%s' is empty; returning 0 retrieval results.",
                collection_name,
            )
            return SearchResultSet(
                chunks=[],
                total_candidates=0,
                distance_metric=distance_metric,
            )

        self._validate_query_dimension(
            collection=collection,
            collection_name=collection_name,
            query_dimension=len(query_vector),
        )

        effective_k = min(top_k, total_count)
        try:
            client = self._vectorstore_service.client_manager.get_client()
            lc_store = Chroma(
                client=client,
                collection_name=collection_name,
                embedding_function=None,
                create_collection_if_not_exists=False,
            )
            raw_matches = lc_store.similarity_search_by_vector_with_relevance_scores(
                embedding=query_vector,
                k=effective_k,
                filter=where_filter,
            )
        except InvalidArgumentError as exc:
            lowered = str(exc).lower()
            if "dimension" in lowered:
                raise RetrievalDimensionMismatchError(str(exc)) from exc
            if "where" in lowered or "filter" in lowered:
                raise InvalidMetadataFilterError(f"Invalid ChromaDB filter: {exc}") from exc
            raise RetrievalExecutionError(f"ChromaDB search failed: {exc}") from exc
        except Exception as exc:
            raise RetrievalExecutionError(
                f"Similarity search failed on collection '{collection_name}': {exc}"
            ) from exc

        candidates: list[RetrievedChunk] = []
        for idx, (doc, distance) in enumerate(raw_matches, start=1):
            meta = dict(doc.metadata or {})
            chunk_id = str(meta.get("chunk_id") or doc.id or f"unknown_{idx}")
            parent_id = meta.get("parent_document_id") or meta.get("document_id")
            source_filename = meta.get("source_filename")
            resolved_filename = meta.get("resolved_filename")

            raw_page = meta.get("page")
            page = raw_page if isinstance(raw_page, int) and raw_page >= 0 else None
            raw_page_number = meta.get("page_number")
            if isinstance(raw_page_number, int) and raw_page_number >= 1:
                page_number = raw_page_number
            elif page is not None:
                page_number = page + 1
            else:
                page_number = None

            citation_label = meta.get("citation_label")
            if not citation_label and (resolved_filename or source_filename) and page is not None:
                raw_total_pages = meta.get("total_pages")
                citation_label = format_page_citation(
                    str(resolved_filename or source_filename),
                    page,
                    raw_total_pages if isinstance(raw_total_pages, int) and raw_total_pages >= 1 else None,
                )

            candidates.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    parent_document_id=str(parent_id) if parent_id is not None else None,
                    content=doc.page_content,
                    source_filename=str(source_filename) if source_filename is not None else None,
                    resolved_filename=str(resolved_filename) if resolved_filename is not None else None,
                    page=page,
                    page_number=page_number,
                    citation_label=str(citation_label) if citation_label is not None else None,
                    distance=float(distance),
                    distance_metric=distance_metric,
                    rank=idx,
                    metadata=meta,
                )
            )

        # Ensure deterministic ascending distance ordering (closest match first).
        candidates.sort(key=lambda item: item.distance)
        total_candidates = len(candidates)

        if max_distance is not None:
            filtered = [item for item in candidates if item.distance <= max_distance]
        else:
            filtered = candidates

        # Re-number 1-based ranks cleanly after optional threshold filtering.
        ranked = [
            item.model_copy(update={"rank": new_rank})
            for new_rank, item in enumerate(filtered, start=1)
        ]

        return SearchResultSet(
            chunks=ranked,
            total_candidates=total_candidates,
            distance_metric=distance_metric,
        )

    @staticmethod
    def _validate_query_dimension(
        *,
        collection: Any,
        collection_name: str,
        query_dimension: int,
    ) -> None:
        sample = collection.get(limit=1, include=["embeddings"])
        embeddings = sample.get("embeddings")
        if embeddings is not None and len(embeddings) > 0:
            stored_dim = len(embeddings[0])
            if stored_dim != query_dimension:
                raise RetrievalDimensionMismatchError(
                    f"Query embedding dimension ({query_dimension}) does not match stored "
                    f"vector dimension ({stored_dim}) in collection '{collection_name}'."
                )
