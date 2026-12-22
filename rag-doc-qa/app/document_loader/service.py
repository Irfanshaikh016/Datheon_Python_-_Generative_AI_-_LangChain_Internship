"""Reusable document loading service orchestrating validation, extraction, and metadata."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from langchain_core.documents import Document

from app.core.logging import get_logger
from app.document_loader.extractor import DocumentExtractor
from app.document_loader.metadata import MetadataProcessor
from app.document_loader.validator import FileValidator
from app.schemas.document import DuplicatePolicy, UploadedDocumentInput

logger = get_logger("document_loader")


@runtime_checkable
class AsyncUploadFileLike(Protocol):
    """Structural protocol compatible with FastAPI UploadFile."""

    filename: str | None

    async def read(self, size: int = -1) -> bytes: ...


class DocumentLoaderService:
    """Orchestrates file validation, text extraction, and metadata standardization."""

    def __init__(
        self,
        *,
        validator: FileValidator | None = None,
        extractor: DocumentExtractor | None = None,
    ) -> None:
        self.validator = validator or FileValidator()
        self.extractor = extractor or DocumentExtractor()

    def load_file(self, file_path: str | Path) -> list[Document]:
        """Load and standardize a single PDF or TXT document from disk."""
        return self.load_files([file_path], duplicate_policy=DuplicatePolicy.DISAMBIGUATE)

    def load_files(
        self,
        file_paths: Sequence[str | Path],
        *,
        duplicate_policy: DuplicatePolicy = DuplicatePolicy.DISAMBIGUATE,
    ) -> list[Document]:
        """Load and standardize multiple PDF/TXT documents from disk."""
        if not file_paths:
            return []

        metadata_processor = MetadataProcessor()
        all_documents: list[Document] = []

        for raw_path in file_paths:
            validated = self.validator.validate_file(raw_path)
            resolved_name = metadata_processor.resolve_filename(
                validated.source_filename,
                policy=duplicate_policy,
            )
            if resolved_name is None:
                logger.warning(
                    "Skipping duplicate document filename '%s' (policy=skip).",
                    validated.source_filename,
                )
                continue

            pages = self.extractor.extract(validated)
            docs = metadata_processor.build_documents(
                validated,
                pages,
                resolved_filename=resolved_name,
            )
            all_documents.extend(docs)
            logger.info(
                "Loaded document '%s' (resolved='%s', type=%s, pages=%d).",
                validated.source_filename,
                resolved_name,
                validated.file_type.value,
                len(docs),
            )

        return all_documents

    def load_upload(
        self,
        upload: UploadedDocumentInput | tuple[str, bytes],
    ) -> list[Document]:
        """Load and standardize a single in-memory uploaded document payload."""
        return self.load_uploads([upload], duplicate_policy=DuplicatePolicy.DISAMBIGUATE)

    def load_uploads(
        self,
        uploads: Sequence[UploadedDocumentInput | tuple[str, bytes]],
        *,
        duplicate_policy: DuplicatePolicy = DuplicatePolicy.DISAMBIGUATE,
    ) -> list[Document]:
        """Load and standardize multiple uploaded document payloads safely via isolated staging."""
        if not uploads:
            return []

        normalized_uploads = [
            item
            if isinstance(item, UploadedDocumentInput)
            else UploadedDocumentInput(filename=item[0], content=item[1])
            for item in uploads
        ]

        metadata_processor = MetadataProcessor()
        all_documents: list[Document] = []

        with tempfile.TemporaryDirectory(prefix="rag_doc_qa_uploads_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx, item in enumerate(normalized_uploads):
                clean_name, _ = self.validator.validate_upload_payload(
                    item.filename,
                    item.content,
                )
                resolved_name = metadata_processor.resolve_filename(
                    clean_name,
                    policy=duplicate_policy,
                )
                if resolved_name is None:
                    logger.warning(
                        "Skipping duplicate uploaded filename '%s' (policy=skip).",
                        clean_name,
                    )
                    continue

                # Isolate each upload in its own index subdirectory so duplicate filenames never overwrite.
                upload_dir = tmp_root / str(idx)
                upload_dir.mkdir(parents=True, exist_ok=True)
                staged_path = upload_dir / clean_name
                staged_path.write_bytes(item.content)

                validated = self.validator.validate_file(
                    staged_path,
                    display_filename=clean_name,
                    source_display=resolved_name,
                )
                pages = self.extractor.extract(validated)
                docs = metadata_processor.build_documents(
                    validated,
                    pages,
                    resolved_filename=resolved_name,
                )
                all_documents.extend(docs)
                logger.info(
                    "Loaded uploaded document '%s' (resolved='%s', type=%s, pages=%d).",
                    clean_name,
                    resolved_name,
                    validated.file_type.value,
                    len(docs),
                )

        return all_documents

    async def load_fastapi_uploads(
        self,
        files: Sequence[AsyncUploadFileLike],
        *,
        duplicate_policy: DuplicatePolicy = DuplicatePolicy.DISAMBIGUATE,
    ) -> list[Document]:
        """Read FastAPI UploadFile objects and delegate to load_uploads."""
        payloads: list[UploadedDocumentInput] = []
        for upload_file in files:
            content = await upload_file.read()
            filename = upload_file.filename or ""
            payloads.append(UploadedDocumentInput(filename=filename, content=content))
        return self.load_uploads(payloads, duplicate_policy=duplicate_policy)
