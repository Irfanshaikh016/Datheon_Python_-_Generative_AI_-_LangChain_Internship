"""FastAPI dependency injection and app-scoped service container."""

from __future__ import annotations

import threading

from fastapi import Depends, Request

from app.chunking import TextChunkerService
from app.core.config import Settings, get_settings
from app.document_loader import DocumentLoaderService, FileValidator
from app.embeddings import GeminiEmbeddingService
from app.rag import RAGService
from app.retrieval import SemanticRetrievalService
from app.vectorstore import ChromaVectorStoreService


class AppServiceContainer:
    """Thread-safe container managing shared app-scoped service instances and DB lock."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._init_lock = threading.RLock()
        self.vectorstore_lock = threading.RLock()

        self._document_loader: DocumentLoaderService | None = None
        self._text_chunker: TextChunkerService | None = None
        self._vectorstore: ChromaVectorStoreService | None = None
        self._embedding_service: GeminiEmbeddingService | None = None
        self._retrieval_service: SemanticRetrievalService | None = None
        self._rag_service: RAGService | None = None

    @property
    def document_loader(self) -> DocumentLoaderService:
        if self._document_loader is None:
            with self._init_lock:
                if self._document_loader is None:
                    validator = FileValidator(
                        max_file_size_bytes=self.settings.max_file_size_bytes
                    )
                    self._document_loader = DocumentLoaderService(validator=validator)
        return self._document_loader

    @property
    def text_chunker(self) -> TextChunkerService:
        if self._text_chunker is None:
            with self._init_lock:
                if self._text_chunker is None:
                    self._text_chunker = TextChunkerService.from_settings(self.settings)
        return self._text_chunker

    @property
    def vectorstore(self) -> ChromaVectorStoreService:
        if self._vectorstore is None:
            with self._init_lock:
                if self._vectorstore is None:
                    self._vectorstore = ChromaVectorStoreService.from_settings(
                        self.settings
                    )
        return self._vectorstore

    @property
    def embedding_service(self) -> GeminiEmbeddingService:
        if self._embedding_service is None:
            with self._init_lock:
                if self._embedding_service is None:
                    self._embedding_service = GeminiEmbeddingService.from_settings(
                        self.settings
                    )
        return self._embedding_service

    def get_or_create_retrieval_service(
        self,
        *,
        embedding_service: GeminiEmbeddingService,
        vectorstore_service: ChromaVectorStoreService,
    ) -> SemanticRetrievalService:
        with self._init_lock:
            if (
                self._retrieval_service is None
                or self._retrieval_service.query_embedder._embedding_service
                is not embedding_service
                or self._retrieval_service.searcher._vectorstore_service
                is not vectorstore_service
            ):
                self._retrieval_service = SemanticRetrievalService.from_services(
                    embedding_service=embedding_service,
                    vectorstore_service=vectorstore_service,
                    settings=self.settings,
                )
        return self._retrieval_service

    def get_or_create_rag_service(
        self,
        *,
        retrieval_service: SemanticRetrievalService,
    ) -> RAGService:
        with self._init_lock:
            if (
                self._rag_service is None
                or self._rag_service.retrieval_service is not retrieval_service
            ):
                self._rag_service = RAGService(
                    retrieval_service=retrieval_service,
                    settings=self.settings,
                )
        return self._rag_service

    def close(self) -> None:
        """Close persistent resources cleanly on application shutdown."""
        if self._vectorstore is not None:
            self._vectorstore.close()


def get_app_settings(request: Request) -> Settings:
    """Resolve active Settings from app.state with fallback to cached settings."""
    state_settings = getattr(request.app.state, "settings", None)
    if isinstance(state_settings, Settings):
        return state_settings
    return get_settings()


def get_service_container(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> AppServiceContainer:
    """Resolve or lazily initialize the app-scoped AppServiceContainer."""
    container = getattr(request.app.state, "services", None)
    if isinstance(container, AppServiceContainer):
        return container
    created = AppServiceContainer(settings)
    request.app.state.services = created
    return created


def get_vectorstore_lock(
    container: AppServiceContainer = Depends(get_service_container),
) -> threading.RLock:
    """Provide the re-entrant lock protecting local ChromaDB operations."""
    return container.vectorstore_lock


def get_document_loader_service(
    container: AppServiceContainer = Depends(get_service_container),
) -> DocumentLoaderService:
    """Provide the shared DocumentLoaderService."""
    return container.document_loader


def get_text_chunker_service(
    container: AppServiceContainer = Depends(get_service_container),
) -> TextChunkerService:
    """Provide the shared TextChunkerService."""
    return container.text_chunker


def get_vectorstore_service(
    container: AppServiceContainer = Depends(get_service_container),
) -> ChromaVectorStoreService:
    """Provide the shared ChromaVectorStoreService."""
    return container.vectorstore


def get_embedding_service(
    container: AppServiceContainer = Depends(get_service_container),
) -> GeminiEmbeddingService:
    """Provide the shared GeminiEmbeddingService."""
    return container.embedding_service


def get_retrieval_service(
    container: AppServiceContainer = Depends(get_service_container),
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vectorstore_service: ChromaVectorStoreService = Depends(get_vectorstore_service),
) -> SemanticRetrievalService:
    """Provide the SemanticRetrievalService wired to injected embedding and vectorstore services."""
    return container.get_or_create_retrieval_service(
        embedding_service=embedding_service,
        vectorstore_service=vectorstore_service,
    )


def get_rag_service(
    container: AppServiceContainer = Depends(get_service_container),
    retrieval_service: SemanticRetrievalService = Depends(get_retrieval_service),
) -> RAGService:
    """Provide the RAGService wired to the injected SemanticRetrievalService."""
    return container.get_or_create_rag_service(retrieval_service=retrieval_service)
