"""File validation layer for document ingestion."""

from __future__ import annotations

import hashlib
from pathlib import Path

from app.document_loader.exceptions import (
    CorruptedDocumentError,
    DocumentNotFoundError,
    EmptyDocumentError,
    FileSizeExceededError,
    UnsupportedFileFormatError,
)
from app.schemas.document import SupportedFileType, ValidatedFileInfo

SUPPORTED_EXTENSIONS: dict[str, SupportedFileType] = {
    ".pdf": SupportedFileType.PDF,
    ".txt": SupportedFileType.TXT,
}
_DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
_PDF_MAGIC_BYTES = b"%PDF-"


class FileValidator:
    """Validates document paths, extensions, sizes, and basic file integrity."""

    def __init__(self, *, max_file_size_bytes: int = _DEFAULT_MAX_FILE_SIZE_BYTES) -> None:
        if max_file_size_bytes < 1:
            raise ValueError("max_file_size_bytes must be at least 1.")
        self.max_file_size_bytes = max_file_size_bytes

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Extract a safe basename and reject empty or traversal-only filenames."""
        if not isinstance(filename, str) or not filename.strip():
            raise UnsupportedFileFormatError(
                "Filename cannot be empty.",
                filename=filename if isinstance(filename, str) else None,
            )
        # Normalize Windows/POSIX separators so path traversal prefixes are stripped safely.
        normalized = filename.replace("\\", "/").strip()
        basename = Path(normalized).name
        if not basename or basename in {".", ".."}:
            raise UnsupportedFileFormatError(
                f"Invalid filename '{filename}'.",
                filename=filename,
            )
        return basename

    def validate_extension(self, filename: str) -> tuple[str, SupportedFileType]:
        """Validate that *filename* has a supported extension (.pdf or .txt)."""
        clean_name = self.sanitize_filename(filename)
        suffix = Path(clean_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise UnsupportedFileFormatError(
                f"Unsupported file format '{suffix or '<none>'}' for '{clean_name}'. "
                f"Supported formats: {supported}.",
                filename=clean_name,
            )
        return clean_name, SUPPORTED_EXTENSIONS[suffix]

    def validate_upload_payload(
        self,
        filename: str,
        content: bytes,
    ) -> tuple[str, SupportedFileType]:
        """Validate an uploaded filename and raw byte payload before staging."""
        clean_name, file_type = self.validate_extension(filename)
        if not isinstance(content, (bytes, bytearray)):
            raise CorruptedDocumentError(
                f"Uploaded content for '{clean_name}' must be bytes.",
                filename=clean_name,
            )
        size = len(content)
        if size == 0:
            raise EmptyDocumentError(
                f"Uploaded file '{clean_name}' is empty (0 bytes).",
                filename=clean_name,
            )
        if size > self.max_file_size_bytes:
            raise FileSizeExceededError(
                f"Uploaded file '{clean_name}' ({size} bytes) exceeds the maximum "
                f"allowed size of {self.max_file_size_bytes} bytes.",
                filename=clean_name,
            )
        return clean_name, file_type

    def validate_file(
        self,
        file_path: str | Path,
        *,
        display_filename: str | None = None,
        source_display: str | None = None,
    ) -> ValidatedFileInfo:
        """Validate a filesystem document path and return a ValidatedFileInfo descriptor."""
        raw_path = Path(file_path)
        candidate_name = display_filename or raw_path.name

        if not raw_path.exists():
            raise DocumentNotFoundError(
                f"Document file not found: '{raw_path}'.",
                filename=candidate_name,
            )
        if not raw_path.is_file():
            raise DocumentNotFoundError(
                f"Document path is not a regular file: '{raw_path}'.",
                filename=candidate_name,
            )

        clean_name, file_type = self.validate_extension(candidate_name)

        try:
            resolved_path = raw_path.resolve()
            file_size = resolved_path.stat().st_size
        except OSError as exc:
            raise CorruptedDocumentError(
                f"Unable to access file '{clean_name}': {exc}",
                filename=clean_name,
            ) from exc

        if file_size == 0:
            raise EmptyDocumentError(
                f"Document '{clean_name}' is empty (0 bytes).",
                filename=clean_name,
            )
        if file_size > self.max_file_size_bytes:
            raise FileSizeExceededError(
                f"Document '{clean_name}' ({file_size} bytes) exceeds maximum allowed "
                f"size of {self.max_file_size_bytes} bytes.",
                filename=clean_name,
            )

        try:
            raw_bytes = resolved_path.read_bytes()
        except OSError as exc:
            raise CorruptedDocumentError(
                f"Document '{clean_name}' is unreadable: {exc}",
                filename=clean_name,
            ) from exc

        self._check_basic_content_integrity(raw_bytes, file_type=file_type, filename=clean_name)
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

        return ValidatedFileInfo(
            file_path=resolved_path,
            source_filename=clean_name,
            source_display=source_display or str(resolved_path),
            file_type=file_type,
            file_size_bytes=file_size,
            content_sha256=sha256_hex,
        )

    @staticmethod
    def _check_basic_content_integrity(
        raw_bytes: bytes,
        *,
        file_type: SupportedFileType,
        filename: str,
    ) -> None:
        if file_type == SupportedFileType.PDF:
            # PDF specification permits %PDF- within the first 1024 bytes.
            if _PDF_MAGIC_BYTES not in raw_bytes[:1024]:
                raise CorruptedDocumentError(
                    f"File '{filename}' is not a valid PDF (missing %PDF- header).",
                    filename=filename,
                )
        elif file_type == SupportedFileType.TXT:
            if b"\x00" in raw_bytes:
                raise CorruptedDocumentError(
                    f"Text file '{filename}' contains binary null bytes and cannot be read as text.",
                    filename=filename,
                )
            if not raw_bytes.strip():
                raise EmptyDocumentError(
                    f"Text file '{filename}' contains only whitespace.",
                    filename=filename,
                )
