"""Structured exception hierarchy for persistent ChromaDB vector storage."""

from __future__ import annotations


class VectorStoreError(Exception):
    """Base exception for all ChromaDB vector storage errors."""


class VectorStoreInitializationError(VectorStoreError):
    """Raised when persistent ChromaDB initialization or reopening fails."""


class CollectionNotFoundError(VectorStoreError):
    """Raised when a requested ChromaDB collection does not exist."""


class VectorDimensionMismatchError(VectorStoreError, ValueError):
    """Raised when incoming embeddings do not match the collection's vector dimension."""


class DuplicateChunkError(VectorStoreError):
    """Raised when inserting chunk IDs that already exist and ConflictPolicy is REJECT."""


class DuplicateDocumentError(VectorStoreError):
    """Raised when indexing a document already present in ChromaDB under REJECT policy."""


class InvalidVectorRecordError(VectorStoreError, ValueError):
    """Raised when input chunks, embeddings, IDs, or metadata fail validation."""


class DocumentNotIndexedError(VectorStoreError):
    """Raised when deleting a document that does not exist and missing_ok=False."""


class VectorPersistenceError(VectorStoreError):
    """Raised when ChromaDB persistence or read/delete operations fail unexpectedly."""


class PartialInsertionError(VectorStoreError):
    """Raised when a multi-batch insertion fails partway through."""

    def __init__(
        self,
        message: str,
        *,
        failed_batch_index: int,
        inserted_ids_before_failure: list[str],
        rolled_back: bool,
    ) -> None:
        self.failed_batch_index = failed_batch_index
        self.inserted_ids_before_failure = list(inserted_ids_before_failure)
        self.rolled_back = rolled_back
        super().__init__(message)
