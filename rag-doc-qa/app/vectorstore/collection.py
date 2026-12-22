"""ChromaDB collection creation, retrieval, LangChain binding, and inspection."""

from __future__ import annotations

from typing import Any, Literal

import chromadb
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.core.logging import get_logger
from app.schemas.vectorstore import CollectionStats, IndexedDocumentMetadataSummary
from app.vectorstore.client import ChromaClientManager
from app.vectorstore.exceptions import (
    CollectionNotFoundError,
    VectorPersistenceError,
)

logger = get_logger("vectorstore.collection")


class ChromaCollectionManager:
    """Manages ChromaDB collection lifecycle, LangChain Chroma binding, and stats inspection."""

    def __init__(self, client_manager: ChromaClientManager) -> None:
        self._client_manager = client_manager

    def get_or_create_collection(
        self,
        collection_name: str,
        *,
        distance_metric: Literal["cosine", "l2", "ip"] = "cosine",
        extra_metadata: dict[str, Any] | None = None,
    ) -> chromadb.Collection:
        """Retrieve an existing collection or create it without overwriting existing records."""
        client = self._client_manager.get_client()
        metadata: dict[str, Any] = {"hnsw:space": distance_metric}
        if extra_metadata:
            metadata.update(extra_metadata)

        try:
            collection = client.get_or_create_collection(
                name=collection_name,
                metadata=metadata,
            )
            logger.info(
                "Ready ChromaDB collection '%s' (existing_records=%d).",
                collection_name,
                collection.count(),
            )
            return collection
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to get or create ChromaDB collection '{collection_name}': {exc}"
            ) from exc

    def get_collection(self, collection_name: str) -> chromadb.Collection:
        """Retrieve an existing collection or raise CollectionNotFoundError."""
        client = self._client_manager.get_client()
        try:
            return client.get_collection(name=collection_name)
        except NotFoundError as exc:
            raise CollectionNotFoundError(
                f"ChromaDB collection '{collection_name}' does not exist."
            ) from exc
        except Exception as exc:
            if "does not exist" in str(exc).lower() or "not found" in str(exc).lower():
                raise CollectionNotFoundError(
                    f"ChromaDB collection '{collection_name}' does not exist."
                ) from exc
            raise VectorPersistenceError(
                f"Failed to retrieve ChromaDB collection '{collection_name}': {exc}"
            ) from exc

    def list_collections(self) -> list[str]:
        """Return all persisted collection names in the ChromaDB instance."""
        client = self._client_manager.get_client()
        try:
            return [col.name for col in client.list_collections()]
        except Exception as exc:
            raise VectorPersistenceError(f"Failed to list ChromaDB collections: {exc}") from exc

    def get_langchain_chroma(
        self,
        collection_name: str,
        *,
        embedding_function: Embeddings | None = None,
        distance_metric: Literal["cosine", "l2", "ip"] = "cosine",
        create_if_missing: bool = True,
    ) -> Chroma:
        """Create a LangChain Chroma vectorstore wrapper bound to the persistent client."""
        client = self._client_manager.get_client()
        if not create_if_missing:
            self.get_collection(collection_name)
        else:
            self.get_or_create_collection(collection_name, distance_metric=distance_metric)

        try:
            return Chroma(
                client=client,
                collection_name=collection_name,
                embedding_function=embedding_function,
                collection_metadata={"hnsw:space": distance_metric},
                create_collection_if_not_exists=create_if_missing,
            )
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to bind LangChain Chroma wrapper for '{collection_name}': {exc}"
            ) from exc

    def inspect_collection(self, collection_name: str) -> CollectionStats:
        """Return non-sensitive statistics and document inventory for a collection."""
        collection = self.get_collection(collection_name)
        try:
            total_chunks = collection.count()
            parent_ids: set[str] = set()
            source_filenames: set[str] = set()
            embedding_dim: int | None = None

            if total_chunks > 0:
                meta_snapshot = collection.get(include=["metadatas"])
                for meta in meta_snapshot.get("metadatas") or []:
                    if not meta:
                        continue
                    parent_id = meta.get("parent_document_id") or meta.get("document_id")
                    if isinstance(parent_id, str) and parent_id:
                        parent_ids.add(parent_id)
                    filename = meta.get("resolved_filename") or meta.get("source_filename")
                    if isinstance(filename, str) and filename:
                        source_filenames.add(filename)

                sample = collection.get(limit=1, include=["embeddings"])
                sample_embeddings = sample.get("embeddings")
                if sample_embeddings is not None and len(sample_embeddings) > 0:
                    embedding_dim = len(sample_embeddings[0])

            return CollectionStats(
                collection_name=collection.name,
                persist_directory=str(self._client_manager.persist_directory),
                total_chunks=total_chunks,
                unique_document_count=len(parent_ids),
                parent_document_ids=sorted(parent_ids),
                source_filenames=sorted(source_filenames),
                embedding_dimension=embedding_dim,
                metadata=dict(collection.metadata or {}),
            )
        except CollectionNotFoundError:
            raise
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to inspect ChromaDB collection '{collection_name}': {exc}"
            ) from exc

    def list_indexed_documents(
        self,
        collection_name: str,
    ) -> list[IndexedDocumentMetadataSummary]:
        """Aggregate indexed document metadata and chunk counts without reading content."""
        collection = self.get_collection(collection_name)
        try:
            total_chunks = collection.count()
            if total_chunks == 0:
                return []

            meta_snapshot = collection.get(include=["metadatas"])
            grouped: dict[str, dict[str, Any]] = {}

            for meta in meta_snapshot.get("metadatas") or []:
                if not meta:
                    continue
                doc_id = str(
                    meta.get("parent_document_id")
                    or meta.get("document_id")
                    or "unknown"
                )
                entry = grouped.get(doc_id)
                if entry is None:
                    source_filename = str(
                        meta.get("source_filename")
                        or meta.get("resolved_filename")
                        or "unknown"
                    )
                    resolved_filename = meta.get("resolved_filename")
                    extra_meta = {
                        k: v
                        for k, v in meta.items()
                        if k
                        not in {
                            "chunk_id",
                            "chunk_index",
                            "page_chunk_index",
                            "total_document_chunks",
                            "chunk_char_count",
                            "start_index",
                            "page",
                            "page_number",
                            "citation_label",
                            "page_label",
                            "chunk_size_config",
                            "chunk_overlap_config",
                            "source",
                        }
                    }
                    entry = {
                        "document_id": doc_id,
                        "source_filename": source_filename,
                        "resolved_filename": (
                            str(resolved_filename)
                            if resolved_filename is not None
                            else None
                        ),
                        "chunk_count": 0,
                        "file_type": (
                            str(meta["file_type"])
                            if meta.get("file_type") is not None
                            else None
                        ),
                        "total_pages": (
                            meta["total_pages"]
                            if isinstance(meta.get("total_pages"), int)
                            and meta["total_pages"] >= 1
                            else None
                        ),
                        "file_size_bytes": (
                            meta["file_size_bytes"]
                            if isinstance(meta.get("file_size_bytes"), int)
                            and meta["file_size_bytes"] >= 1
                            else None
                        ),
                        "loaded_at": (
                            str(meta["loaded_at"])
                            if meta.get("loaded_at") is not None
                            else None
                        ),
                        "content_sha256": (
                            str(meta["content_sha256"])
                            if meta.get("content_sha256") is not None
                            else None
                        ),
                        "metadata": extra_meta,
                    }
                    grouped[doc_id] = entry

                entry["chunk_count"] += 1

            return [
                IndexedDocumentMetadataSummary(**grouped[doc_id])
                for doc_id in sorted(grouped)
            ]
        except CollectionNotFoundError:
            raise
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to list indexed documents in '{collection_name}': {exc}"
            ) from exc
