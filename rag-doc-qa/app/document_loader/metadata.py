"""Metadata normalization, duplicate filename resolution, and citation formatting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.documents import Document

from app.document_loader.exceptions import DuplicateFilenameError
from app.document_loader.extractor import ExtractedPage
from app.schemas.document import DocumentMetadata, DuplicatePolicy, ValidatedFileInfo

_PRESERVED_LOADER_KEYS = (
    "page_label",
    "author",
    "title",
    "subject",
    "creator",
    "producer",
    "creationdate",
    "moddate",
)


def format_page_citation(
    filename: str,
    page_index: int,
    total_pages: int | None = None,
) -> str:
    """Convert a zero-based internal page index into a one-based citation label."""
    if page_index < 0:
        raise ValueError(f"Zero-based page_index must be >= 0, got {page_index}.")
    display_page = page_index + 1
    if total_pages is not None:
        if total_pages < 1:
            raise ValueError(f"total_pages must be >= 1, got {total_pages}.")
        return f"{filename} (page {display_page} of {total_pages})"
    return f"{filename} (page {display_page})"


def format_document_citation(document: Document) -> str:
    """Format a one-based citation string from a standardized LangChain Document."""
    metadata = document.metadata
    filename = (
        metadata.get("resolved_filename")
        or metadata.get("source_filename")
        or metadata.get("source")
        or "unknown"
    )
    raw_page = metadata.get("page", 0)
    if not isinstance(raw_page, int) or raw_page < 0:
        raise ValueError(f"Document metadata contains invalid zero-based 'page': {raw_page!r}")
    total_pages = metadata.get("total_pages")
    return format_page_citation(
        str(filename),
        raw_page,
        total_pages if isinstance(total_pages, int) and total_pages >= 1 else None,
    )


class MetadataProcessor:
    """Builds standardized LangChain Documents and resolves duplicate filenames per batch."""

    def __init__(self) -> None:
        self._filename_counts: Counter[str] = Counter()

    def reset_batch_state(self) -> None:
        """Reset per-batch duplicate filename tracking."""
        self._filename_counts.clear()

    def resolve_filename(
        self,
        source_filename: str,
        *,
        policy: DuplicatePolicy = DuplicatePolicy.DISAMBIGUATE,
    ) -> str | None:
        """Resolve a filename according to *policy*; returns None only when policy is SKIP."""
        key = source_filename.lower()
        self._filename_counts[key] += 1
        occurrence = self._filename_counts[key]

        if occurrence == 1:
            return source_filename

        if policy == DuplicatePolicy.ERROR:
            raise DuplicateFilenameError(
                f"Duplicate filename detected in batch: '{source_filename}'.",
                filename=source_filename,
            )
        if policy == DuplicatePolicy.SKIP:
            return None

        # DISAMBIGUATE: preserve stem & extension while keeping original source_filename intact.
        path_obj = Path(source_filename)
        return f"{path_obj.stem} ({occurrence}){path_obj.suffix}"

    def build_documents(
        self,
        validated_file: ValidatedFileInfo,
        pages: Sequence[ExtractedPage],
        *,
        resolved_filename: str | None = None,
        document_id: str | None = None,
    ) -> list[Document]:
        """Convert extracted pages into standardized LangChain Document objects."""
        effective_filename = resolved_filename or validated_file.source_filename
        doc_id = document_id or uuid4().hex
        loaded_at = datetime.now(UTC).isoformat()

        documents: list[Document] = []
        for page in pages:
            citation_label = format_page_citation(
                effective_filename,
                page.page_index,
                page.total_pages,
            )

            extra_metadata: dict[str, Any] = {
                key: page.raw_metadata[key]
                for key in _PRESERVED_LOADER_KEYS
                if key in page.raw_metadata and page.raw_metadata[key] not in (None, "")
            }

            standardized = DocumentMetadata(
                document_id=doc_id,
                source=validated_file.source_display,
                source_filename=validated_file.source_filename,
                resolved_filename=effective_filename,
                file_type=validated_file.file_type,
                file_size_bytes=validated_file.file_size_bytes,
                content_sha256=validated_file.content_sha256,
                page=page.page_index,
                page_number=page.page_index + 1,
                total_pages=page.total_pages,
                citation_label=citation_label,
                loaded_at=loaded_at,
                **extra_metadata,
            )

            documents.append(
                Document(
                    page_content=page.text,
                    metadata=standardized.model_dump(mode="json"),
                )
            )

        return documents
