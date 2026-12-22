"""High-level persistent ChromaDB vector store service facade."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core.config import Settings, get_settings
from app.embeddings.service import GeminiEmbeddingService
from app.schemas.embedding import DocumentEmbeddingResult
from app.schemas.vectorstore import (
    CollectionStats,
    ConflictPolicy,
    DocumentDeletionResult,
    IndexedDocumentMetadataSummary,
    StoredChunkRecord,
    VectorIndexResult,
    VectorStoreConfig,
)
from app.vectorstore.client import ChromaClientManager
from app.vectorstore.collection import ChromaCollectionManager
from app.vectorstore.repository import ChromaVectorRepository


class ChromaVectorStoreService:
    """Coordinates persistent ChromaDB storage without duplicating embedding generation."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        config: VectorStoreConfig | None = None,
        client_manager: ChromaClientManager | None = None,
        collection_manager: ChromaCollectionManager | None = None,
        repository: ChromaVectorRepository | None = None,
    ) -> None:
        active_settings = settings or get_settings()
        self.config = config or VectorStoreConfig(
            persist_directory=active_settings.chroma_persist_directory,
            collection_name=active_settings.chroma_collection_name,
            insert_batch_size=active_settings.chroma_insert_batch_size,
            distance_metric=active_settings.chroma_distance_metric,
        )

        self.client_manager = client_manager or ChromaClientManager(self.config.persist_directory)
        self.collection_manager = collection_manager or ChromaCollectionManager(self.client_manager)
        self.repository = repository or ChromaVectorRepository()

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        collection_name: str | None = None,
        persist_directory: str | Path | None = None,
    ) -> ChromaVectorStoreService:
        """Build a ChromaVectorStoreService from centralized Settings with optional overrides."""
        config = VectorStoreConfig(
            persist_directory=Path(persist_directory or settings.chroma_persist_directory),
            collection_name=collection_name or settings.chroma_collection_name,
            insert_batch_size=settings.chroma_insert_batch_size,
            distance_metric=settings.chroma_distance_metric,
        )
        return cls(settings=settings, config=config)

    def ensure_ready(self, *, collection_name: str | None = None) -> CollectionStats:
        """Initialize/reopen ChromaDB, ensure the target collection exists, and return stats."""
        target = collection_name or self.config.collection_name
        self.collection_manager.get_or_create_collection(
            target,
            distance_metric=self.config.distance_metric,
        )
        return self.collection_manager.inspect_collection(target)

    def get_langchain_store(
        self,
        *,
        collection_name: str | None = None,
        embedding_service: GeminiEmbeddingService | None = None,
    ) -> Chroma:
        """Return a LangChain Chroma wrapper bound to the persistent collection."""
        target = collection_name or self.config.collection_name
        return self.collection_manager.get_langchain_chroma(
            target,
            embedding_function=embedding_service.client if embedding_service else None,
            distance_metric=self.config.distance_metric,
            create_if_missing=True,
        )

    def store_embedded_chunks(
        self,
        chunks: Sequence[Document],
        embedding_result: DocumentEmbeddingResult,
        *,
        collection_name: str | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.REJECT,
        batch_size: int | None = None,
    ) -> VectorIndexResult:
        """Persist pre-computed chunk embeddings and original texts into ChromaDB."""
        target = collection_name or self.config.collection_name
        collection = self.collection_manager.get_or_create_collection(
            target,
            distance_metric=self.config.distance_metric,
        )
        return self.repository.insert_embedded_chunks(
            collection,
            chunks,
            embedding_result,
            batch_size=batch_size or self.config.insert_batch_size,
            conflict_policy=conflict_policy,
        )

    def index_chunks(
        self,
        chunks: Sequence[Document],
        embedding_service: GeminiEmbeddingService,
        *,
        collection_name: str | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.REJECT,
        batch_size: int | None = None,
    ) -> VectorIndexResult:
        """Generate embeddings via the Phase 4 service and persist chunks in ChromaDB."""
        embedding_result = embedding_service.embed_chunks(chunks)
        return self.store_embedded_chunks(
            chunks,
            embedding_result,
            collection_name=collection_name,
            conflict_policy=conflict_policy,
            batch_size=batch_size,
        )

    def delete_document(
        self,
        parent_document_id: str,
        *,
        collection_name: str | None = None,
        missing_ok: bool = True,
    ) -> DocumentDeletionResult:
        """Delete all stored chunks and vectors for *parent_document_id*."""
        from app.vectorstore.exceptions import (
            CollectionNotFoundError,
            DocumentNotIndexedError,
            InvalidVectorRecordError,
        )

        if not isinstance(parent_document_id, str) or not parent_document_id.strip():
            raise InvalidVectorRecordError("parent_document_id must be a non-empty string.")

        target = collection_name or self.config.collection_name
        persist_dir = self.client_manager.persist_directory
        if (
            not self.client_manager.is_initialized
            and not (persist_dir / "chroma.sqlite3").exists()
        ):
            if not missing_ok:
                raise DocumentNotIndexedError(
                    f"Document '{parent_document_id.strip()}' does not exist in collection '{target}'."
                )
            return DocumentDeletionResult(
                collection_name=target,
                parent_document_id=parent_document_id.strip(),
                deleted=False,
                deleted_chunk_count=0,
                deleted_chunk_ids=[],
            )

        try:
            collection = self.collection_manager.get_collection(target)
        except CollectionNotFoundError:
            if not missing_ok:
                raise DocumentNotIndexedError(
                    f"Document '{parent_document_id.strip()}' does not exist in collection '{target}'."
                )
            return DocumentDeletionResult(
                collection_name=target,
                parent_document_id=parent_document_id.strip(),
                deleted=False,
                deleted_chunk_count=0,
                deleted_chunk_ids=[],
            )

        return self.repository.delete_document(
            collection,
            parent_document_id,
            missing_ok=missing_ok,
        )

    def inspect_collection(self, *, collection_name: str | None = None) -> CollectionStats:
        """Inspect current chunk counts, document IDs, filenames, and dimensions."""
        target = collection_name or self.config.collection_name
        return self.collection_manager.inspect_collection(target)

    def list_documents(
        self,
        *,
        collection_name: str | None = None,
    ) -> list[IndexedDocumentMetadataSummary]:
        """List indexed document metadata summaries without returning raw text or vectors."""
        persist_dir = self.client_manager.persist_directory
        if (
            not self.client_manager.is_initialized
            and not (persist_dir / "chroma.sqlite3").exists()
        ):
            return []

        target = collection_name or self.config.collection_name
        try:
            return self.collection_manager.list_indexed_documents(target)
        except Exception as exc:
            from app.vectorstore.exceptions import CollectionNotFoundError

            if isinstance(exc, CollectionNotFoundError):
                return []
            raise

    def get_document_chunks(
        self,
        parent_document_id: str,
        *,
        collection_name: str | None = None,
        include_embeddings: bool = True,
    ) -> list[StoredChunkRecord]:
        """Retrieve exact stored records for *parent_document_id* (for inspection/testing)."""
        target = collection_name or self.config.collection_name
        collection = self.collection_manager.get_collection(target)
        return self.repository.get_document_chunks(
            collection,
            parent_document_id,
            include_embeddings=include_embeddings,
        )

    def get_chunks_by_ids(
        self,
        chunk_ids: Sequence[str],
        *,
        collection_name: str | None = None,
        include_embeddings: bool = True,
    ) -> list[StoredChunkRecord]:
        """Retrieve exact stored records by chunk IDs (for inspection/testing)."""
        target = collection_name or self.config.collection_name
        collection = self.collection_manager.get_collection(target)
        return self.repository.get_chunks_by_ids(
            collection,
            chunk_ids,
            include_embeddings=include_embeddings,
        )

    def close(self) -> None:
        """Close the active persistent ChromaDB handle cleanly."""
        self.client_manager.close()
