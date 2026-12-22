"""Dedicated document loading module for PDF and TXT ingestion."""

from app.document_loader.exceptions import (
    CorruptedDocumentError,
    DocumentLoadingError,
    DocumentNotFoundError,
    DuplicateFilenameError,
    EmptyDocumentError,
    FileSizeExceededError,
    UnsupportedFileFormatError,
)
from app.document_loader.extractor import DocumentExtractor, ExtractedPage
from app.document_loader.metadata import (
    MetadataProcessor,
    format_document_citation,
    format_page_citation,
)
from app.document_loader.service import DocumentLoaderService
from app.document_loader.validator import SUPPORTED_EXTENSIONS, FileValidator

__all__ = [
    "CorruptedDocumentError",
    "DocumentExtractor",
    "DocumentLoaderService",
    "DocumentLoadingError",
    "DocumentNotFoundError",
    "DuplicateFilenameError",
    "EmptyDocumentError",
    "ExtractedPage",
    "FileSizeExceededError",
    "FileValidator",
    "MetadataProcessor",
    "SUPPORTED_EXTENSIONS",
    "UnsupportedFileFormatError",
    "format_document_citation",
    "format_page_citation",
]
