"""Document text extraction layer backed directly by pypdf and standard Python I/O."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.document_loader.exceptions import CorruptedDocumentError, EmptyDocumentError
from app.schemas.document import SupportedFileType, ValidatedFileInfo


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Normalized page payload produced by DocumentExtractor prior to metadata enrichment."""

    text: str
    page_index: int
    total_pages: int
    raw_metadata: dict[str, Any]


def _normalize_pdf_doc_metadata(raw_info: dict[Any, Any] | None) -> dict[str, Any]:
    """Normalize PDF document info keys to match standard metadata conventions."""
    if not raw_info:
        return {}
    normalized: dict[str, Any] = {}
    for raw_key, raw_val in raw_info.items():
        if raw_val is None:
            continue
        key = str(raw_key).lstrip("/").lower()
        val_str = str(raw_val).strip()
        if not val_str:
            continue
        if key in {"creationdate", "moddate"}:
            try:
                normalized[key] = datetime.strptime(
                    val_str.replace("'", ""),
                    "D:%Y%m%d%H%M%S%z",
                ).isoformat("T")
            except ValueError:
                normalized[key] = val_str
        else:
            normalized[key] = val_str
    return normalized


class DocumentExtractor:
    """Extracts text and raw page structure from validated PDF and TXT files."""

    def __init__(self, *, text_encoding: str = "utf-8") -> None:
        if not text_encoding or not text_encoding.strip():
            raise ValueError("text_encoding must be a non-empty encoding name.")
        self.text_encoding = text_encoding.strip()

    def extract(self, validated_file: ValidatedFileInfo) -> list[ExtractedPage]:
        """Extract non-empty page payloads from a validated PDF or TXT file."""
        if validated_file.file_type == SupportedFileType.PDF:
            return self._extract_pdf(validated_file)
        if validated_file.file_type == SupportedFileType.TXT:
            return self._extract_txt(validated_file)
        raise ValueError(f"Unsupported file type: {validated_file.file_type}")

    def _extract_pdf(self, validated_file: ValidatedFileInfo) -> list[ExtractedPage]:
        """Extract PDF pages via pypdf.PdfReader while preserving zero-based page indices."""
        filename = validated_file.source_filename
        try:
            with validated_file.file_path.open("rb") as pdf_stream:
                reader = PdfReader(pdf_stream)
                if reader.is_encrypted and reader.decrypt("") == 0:
                    raise CorruptedDocumentError(
                        f"Failed to parse PDF '{filename}': document is password-encrypted.",
                        filename=filename,
                    )

                total_pages = len(reader.pages)
                if total_pages == 0:
                    raise EmptyDocumentError(
                        f"PDF document '{filename}' contains no pages.",
                        filename=filename,
                    )

                doc_meta = _normalize_pdf_doc_metadata(reader.metadata)
                try:
                    page_labels = list(reader.page_labels)
                except Exception:
                    page_labels = []

                extracted: list[ExtractedPage] = []
                for idx, page in enumerate(reader.pages):
                    text = (page.extract_text() or "").strip()
                    if not text:
                        continue

                    page_label = (
                        str(page_labels[idx])
                        if idx < len(page_labels) and page_labels[idx]
                        else str(idx + 1)
                    )
                    page_metadata: dict[str, Any] = {
                        **doc_meta,
                        "source": str(validated_file.file_path),
                        "page": idx,
                        "total_pages": total_pages,
                        "page_label": page_label,
                    }
                    extracted.append(
                        ExtractedPage(
                            text=text,
                            page_index=idx,
                            total_pages=total_pages,
                            raw_metadata=page_metadata,
                        )
                    )
        except (CorruptedDocumentError, EmptyDocumentError):
            raise
        except (PdfReadError, ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            raise CorruptedDocumentError(
                f"Failed to parse PDF '{filename}': file may be corrupted, encrypted, or malformed ({exc}).",
                filename=filename,
            ) from exc

        if not extracted:
            raise EmptyDocumentError(
                f"PDF document '{filename}' contains no extractable text.",
                filename=filename,
            )

        return extracted

    def _extract_txt(self, validated_file: ValidatedFileInfo) -> list[ExtractedPage]:
        """Extract plain text via standard Python UTF-8 file reading."""
        filename = validated_file.source_filename
        try:
            raw_text = validated_file.file_path.read_text(encoding=self.text_encoding)
        except (UnicodeDecodeError, LookupError, OSError) as exc:
            raise CorruptedDocumentError(
                f"Failed to decode text document '{filename}' using {self.text_encoding}: {exc}",
                filename=filename,
            ) from exc

        combined_text = raw_text.strip()
        if not combined_text:
            raise EmptyDocumentError(
                f"Text document '{filename}' contains no non-whitespace text.",
                filename=filename,
            )

        return [
            ExtractedPage(
                text=combined_text,
                page_index=0,
                total_pages=1,
                raw_metadata={"source": str(validated_file.file_path)},
            )
        ]
