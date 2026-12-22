"""Dedicated persistent ChromaDB vector storage module."""

from app.vectorstore.client import ChromaClientManager
from app.vectorstore.collection import ChromaCollectionManager
from app.vectorstore.exceptions import (
    CollectionNotFoundError,
    DocumentNotIndexedError,
    DuplicateChunkError,
    DuplicateDocumentError,
    InvalidVectorRecordError,
    PartialInsertionError,
    VectorDimensionMismatchError,
    VectorPersistenceError,
    VectorStoreError,
    VectorStoreInitializationError,
)
from app.vectorstore.repository import ChromaVectorRepository, sanitize_metadata_for_chroma
from app.vectorstore.service import ChromaVectorStoreService

__all__ = [
    "ChromaClientManager",
    "ChromaCollectionManager",
    "ChromaVectorRepository",
    "ChromaVectorStoreService",
    "CollectionNotFoundError",
    "DocumentNotIndexedError",
    "DuplicateChunkError",
    "DuplicateDocumentError",
    "InvalidVectorRecordError",
    "PartialInsertionError",
    "VectorDimensionMismatchError",
    "VectorPersistenceError",
    "VectorStoreError",
    "VectorStoreInitializationError",
    "sanitize_metadata_for_chroma",
]
