"""Dedicated exceptions for document validation, extraction, and metadata processing."""

from __future__ import annotations


class DocumentLoadingError(Exception):
    """Base exception for all document loading failures."""

    def __init__(self, message: str, *, filename: str | None = None) -> None:
        self.filename = filename
        super().__init__(message)


class DocumentNotFoundError(DocumentLoadingError):
    """Raised when a target document path does not exist or is not a file."""


class UnsupportedFileFormatError(DocumentLoadingError):
    """Raised when a document has an unsupported or missing file extension."""


class EmptyDocumentError(DocumentLoadingError):
    """Raised when a document has zero bytes or no extractable text content."""


class CorruptedDocumentError(DocumentLoadingError):
    """Raised when a PDF or TXT file is malformed, unreadable, or binary-corrupted."""


class DuplicateFilenameError(DocumentLoadingError):
    """Raised when duplicate filenames are disallowed by the configured policy."""


class FileSizeExceededError(DocumentLoadingError):
    """Raised when a document exceeds the maximum allowed byte size."""
