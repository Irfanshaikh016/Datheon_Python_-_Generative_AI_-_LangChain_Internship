"""Secure, Gemini-independent document reader for TXT, PDF, DOCX, and raw text."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Optional
from zipfile import BadZipFile, ZipFile

import docx
from docx.opc import exceptions as docx_exceptions
from lxml.etree import XMLSyntaxError
import pypdf
from pypdf import errors as pypdf_errors

from app.config import Settings, get_settings
from app.utils.logger import get_logger, log_event

SupportedFileType = Literal["txt", "pdf", "docx", "raw_text"]

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}
DEFAULT_MAX_PDF_PAGES = 200
DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB decompression cap
_MULTIPLE_BLANK_LINES = re.compile(r"\n{3,}")


class DocumentReadError(Exception):
    """Base exception for all document ingestion and parsing failures."""


class UnsupportedFileTypeError(DocumentReadError):
    """Raised when an uploaded file extension is outside {.txt, .pdf, .docx}."""


class FileTooLargeError(DocumentReadError):
    """Raised when input data exceeds the configured maximum upload size."""


class EmptyDocumentError(DocumentReadError):
    """Raised when a file or text input yields no usable text."""


class ScannedPDFError(EmptyDocumentError):
    """Raised when a PDF has pages but no embedded text layer (OCR not supported)."""


class CorruptedDocumentError(DocumentReadError):
    """Raised when a file cannot be parsed due to corruption, encryption, or invalid encoding."""


@dataclass(frozen=True)
class DocumentContent:
    """Normalized representation of extracted document text and safe metadata."""

    text: str
    file_type: SupportedFileType
    filename: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


def sanitize_filename(filename: Optional[str]) -> Optional[str]:
    """Strip directory traversal segments and return a safe filename only."""
    if not filename or not filename.strip():
        return None
    normalized = filename.replace("\\", "/").strip()
    name = PurePosixPath(normalized).name
    return name or None


_sanitize_filename = sanitize_filename


def _normalize_text(raw: str) -> str:
    """Normalize line endings and excessive whitespace without altering token order."""
    unified = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in unified.split("\n")]
    cleaned = "\n".join(lines).strip()
    return _MULTIPLE_BLANK_LINES.sub("\n\n", cleaned)


class DocumentReader:
    """Extracts and validates readable text from TXT, PDF, DOCX, and raw strings."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
        max_docx_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        self.max_pdf_pages = max_pdf_pages
        self.max_docx_uncompressed_bytes = max_docx_uncompressed_bytes
        self.logger = get_logger(
            "intelliextract.document_reader", level=self.settings.log_level
        )

    def _enforce_size_limit(self, size_bytes: int, filename: Optional[str]) -> None:
        """Reject payloads larger than the configured maximum upload size."""
        if size_bytes > self.max_bytes:
            log_event(
                self.logger,
                logging.WARNING,
                "Document rejected because size exceeds limit",
                filename=filename,
                size_bytes=size_bytes,
                max_bytes=self.max_bytes,
            )
            raise FileTooLargeError(
                f"Document size ({size_bytes} bytes) exceeds the maximum allowed limit "
                f"of {self.settings.max_upload_size_mb} MB ({self.max_bytes} bytes)."
            )

    def read_raw_text(
        self, text: str, *, source_name: Optional[str] = None
    ) -> DocumentContent:
        """Validate and normalize direct text input."""
        if not isinstance(text, str):
            raise CorruptedDocumentError("Raw text input must be a string.")

        safe_name = _sanitize_filename(source_name)
        byte_size = len(text.encode("utf-8", errors="replace"))
        self._enforce_size_limit(byte_size, safe_name)

        normalized = _normalize_text(text)
        if not normalized:
            raise EmptyDocumentError("Provided text input is empty.")

        doc = DocumentContent(
            text=normalized,
            file_type="raw_text",
            filename=safe_name,
            metadata={
                "size_bytes": byte_size,
                "char_count": len(normalized),
                "line_count": normalized.count("\n") + 1,
            },
        )
        log_event(
            self.logger,
            logging.INFO,
            "Raw text input prepared",
            filename=doc.filename,
            file_type=doc.file_type,
            size_bytes=byte_size,
            char_count=doc.metadata["char_count"],
        )
        return doc

    def read_file(self, file_path: Path | str) -> DocumentContent:
        """Read a supported document safely from disk after size and type checks."""
        path = Path(file_path)
        safe_name = _sanitize_filename(path.name)

        if not path.exists() or not path.is_file():
            raise DocumentReadError(f"Document file not found: {safe_name or str(path)}")

        extension = path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"Unsupported file extension '{extension or 'none'}'. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )

        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise DocumentReadError(f"Unable to inspect file '{safe_name}': {exc}") from exc

        self._enforce_size_limit(file_size, safe_name)

        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise DocumentReadError(f"Unable to read file '{safe_name}': {exc}") from exc

        return self.read_bytes(raw_bytes, filename=safe_name or path.name)

    def read_bytes(self, data: bytes, *, filename: str) -> DocumentContent:
        """Extract readable text from uploaded bytes based on validated file extension."""
        if not isinstance(data, (bytes, bytearray)):
            raise CorruptedDocumentError("File payload must be bytes.")

        safe_name = _sanitize_filename(filename)
        if not safe_name:
            raise UnsupportedFileTypeError("Filename with a valid extension is required.")

        extension = Path(safe_name).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"Unsupported file extension '{extension or 'none'}'. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )

        raw_bytes = bytes(data)
        self._enforce_size_limit(len(raw_bytes), safe_name)

        if len(raw_bytes) == 0:
            raise EmptyDocumentError(f"Uploaded file '{safe_name}' is empty (0 bytes).")

        if extension == ".txt":
            doc = self._extract_txt(raw_bytes, safe_name)
        elif extension == ".pdf":
            doc = self._extract_pdf(raw_bytes, safe_name)
        else:
            doc = self._extract_docx(raw_bytes, safe_name)

        log_event(
            self.logger,
            logging.INFO,
            "Document extracted successfully",
            filename=doc.filename,
            file_type=doc.file_type,
            size_bytes=len(raw_bytes),
            char_count=doc.metadata.get("char_count"),
        )
        return doc

    def _extract_txt(self, data: bytes, filename: str) -> DocumentContent:
        """Decode plain text bytes safely, rejecting binary files."""
        decoded: Optional[str] = None
        used_encoding: Optional[str] = None

        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            try:
                decoded = data.decode("utf-16")
                used_encoding = "utf-16"
            except UnicodeDecodeError as exc:
                raise CorruptedDocumentError(
                    f"Text file '{filename}' has invalid UTF-16 encoding."
                ) from exc
        else:
            if b"\x00" in data:
                raise CorruptedDocumentError(
                    f"File '{filename}' contains binary null bytes and is not valid plain text."
                )
            for encoding in ("utf-8-sig", "utf-8", "cp1252"):
                try:
                    decoded = data.decode(encoding)
                    used_encoding = encoding
                    break
                except UnicodeDecodeError:
                    continue

        if decoded is None:
            raise CorruptedDocumentError(
                f"Unable to decode '{filename}' as UTF-8 or Windows-1252 plain text."
            )

        normalized = _normalize_text(decoded)
        if not normalized:
            raise EmptyDocumentError(f"Text file '{filename}' contains no readable text.")

        return DocumentContent(
            text=normalized,
            file_type="txt",
            filename=filename,
            metadata={
                "size_bytes": len(data),
                "encoding": used_encoding,
                "char_count": len(normalized),
                "line_count": normalized.count("\n") + 1,
            },
        )

    def _extract_pdf(self, data: bytes, filename: str) -> DocumentContent:
        """Extract embedded text from a PDF without claiming OCR support."""
        try:
            reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
        except (
            pypdf_errors.PdfReadError,
            pypdf_errors.PyPdfError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
        ) as exc:
            raise CorruptedDocumentError(
                f"PDF file '{filename}' is corrupted or invalid: {exc}"
            ) from exc

        if reader.is_encrypted:
            raise CorruptedDocumentError(
                f"PDF file '{filename}' is password-protected/encrypted and cannot be read."
            )

        page_count = len(reader.pages)
        if page_count == 0:
            raise CorruptedDocumentError(f"PDF file '{filename}' contains zero pages.")
        if page_count > self.max_pdf_pages:
            raise FileTooLargeError(
                f"PDF file '{filename}' has {page_count} pages, exceeding the maximum "
                f"limit of {self.max_pdf_pages} pages."
            )

        page_texts: list[str] = []
        for idx, page in enumerate(reader.pages):
            try:
                extracted = page.extract_text() or ""
            except (
                pypdf_errors.PdfReadError,
                pypdf_errors.PyPdfError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                raise CorruptedDocumentError(
                    f"Failed reading page {idx + 1} of PDF '{filename}': {exc}"
                ) from exc
            if extracted.strip():
                page_texts.append(extracted)

        normalized = _normalize_text("\n\n".join(page_texts))
        if not normalized:
            raise ScannedPDFError(
                f"PDF '{filename}' has {page_count} page(s) but contains no embedded text layer. "
                "Scanned or image-only PDFs are not supported because OCR is not enabled."
            )

        return DocumentContent(
            text=normalized,
            file_type="pdf",
            filename=filename,
            metadata={
                "size_bytes": len(data),
                "page_count": page_count,
                "char_count": len(normalized),
                "line_count": normalized.count("\n") + 1,
            },
        )

    def _extract_docx(self, data: bytes, filename: str) -> DocumentContent:
        """Extract paragraph and table text from a DOCX Word document."""
        try:
            with ZipFile(io.BytesIO(data)) as archive:
                uncompressed_total = sum(info.file_size for info in archive.infolist())
        except BadZipFile as exc:
            raise CorruptedDocumentError(
                f"DOCX file '{filename}' is corrupted or not a valid Word document: {exc}"
            ) from exc

        if uncompressed_total > self.max_docx_uncompressed_bytes:
            raise FileTooLargeError(
                f"DOCX file '{filename}' uncompressed contents ({uncompressed_total} bytes) "
                f"exceed the safety limit of {self.max_docx_uncompressed_bytes} bytes."
            )

        try:
            document = docx.Document(io.BytesIO(data))
        except (
            docx_exceptions.PackageNotFoundError,
            BadZipFile,
            XMLSyntaxError,
            ValueError,
            KeyError,
            OSError,
        ) as exc:
            raise CorruptedDocumentError(
                f"DOCX file '{filename}' is corrupted or not a valid Word document: {exc}"
            ) from exc

        parts: list[str] = []
        paragraph_count = 0
        for para in document.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)
                paragraph_count += 1

        table_count = len(document.tables)
        for table in document.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    parts.append(" | ".join(row_cells))

        normalized = _normalize_text("\n".join(parts))
        if not normalized:
            raise EmptyDocumentError(
                f"DOCX file '{filename}' contains no readable paragraph or table text."
            )

        return DocumentContent(
            text=normalized,
            file_type="docx",
            filename=filename,
            metadata={
                "size_bytes": len(data),
                "paragraph_count": paragraph_count,
                "table_count": table_count,
                "char_count": len(normalized),
                "line_count": normalized.count("\n") + 1,
            },
        )
