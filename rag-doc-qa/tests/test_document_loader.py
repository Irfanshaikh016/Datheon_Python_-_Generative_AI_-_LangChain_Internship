"""Comprehensive unit and integration tests for Phase 2 document loading."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.document_loader import (
    CorruptedDocumentError,
    DocumentExtractor,
    DocumentLoaderService,
    DocumentNotFoundError,
    DuplicateFilenameError,
    EmptyDocumentError,
    FileSizeExceededError,
    FileValidator,
    MetadataProcessor,
    UnsupportedFileFormatError,
    format_document_citation,
    format_page_citation,
)
from app.schemas.document import (
    DocumentMetadata,
    DuplicatePolicy,
    SupportedFileType,
    UploadedDocumentInput,
)


def _escape_pdf_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def build_pdf_bytes(page_texts: Sequence[str]) -> bytes:
    """Create a real multi-page PDF byte payload using pypdf."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font_dict = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                    NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
                }
            )
            font_ref = writer._add_object(font_dict)
            resources = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {NameObject("/F1"): font_ref}
                    )
                }
            )
            page[NameObject("/Resources")] = resources

            stream = DecodedStreamObject()
            safe_text = _escape_pdf_text(text)
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1"))
            stream_ref = writer._add_object(stream)
            page[NameObject("/Contents")] = stream_ref

    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class _FakeUploadFile:
    """Minimal async UploadFile stand-in for testing load_fastapi_uploads."""

    def __init__(self, filename: str, content: bytes) -> None:
        self.filename = filename
        self._content = content

    async def read(self, size: int = -1) -> bytes:
        return self._content if size < 0 else self._content[:size]


# ---------------------------------------------------------------------------
# Valid PDF & TXT loading
# ---------------------------------------------------------------------------


def test_load_valid_pdf(tmp_path: Path) -> None:
    """Single-page PDF should load via PyPDFLoader with standardized metadata."""
    pdf_path = tmp_path / "policy.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Company vacation policy details."]))

    service = DocumentLoaderService()
    docs = service.load_file(pdf_path)

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert "Company vacation policy details." in doc.page_content
    assert doc.metadata["source_filename"] == "policy.pdf"
    assert doc.metadata["resolved_filename"] == "policy.pdf"
    assert doc.metadata["file_type"] == "pdf"
    assert doc.metadata["page"] == 0
    assert doc.metadata["page_number"] == 1
    assert doc.metadata["total_pages"] == 1
    assert doc.metadata["citation_label"] == "policy.pdf (page 1 of 1)"
    assert format_document_citation(doc) == "policy.pdf (page 1 of 1)"


def test_load_valid_txt(tmp_path: Path) -> None:
    """Valid TXT file should load via TextLoader with standardized metadata."""
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Architecture overview\nLine two.", encoding="utf-8")

    service = DocumentLoaderService()
    docs = service.load_file(txt_path)

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert doc.page_content == "Architecture overview\nLine two."
    assert doc.metadata["source_filename"] == "notes.txt"
    assert doc.metadata["file_type"] == "txt"
    assert doc.metadata["page"] == 0
    assert doc.metadata["page_number"] == 1
    assert doc.metadata["total_pages"] == 1
    assert doc.metadata["citation_label"] == "notes.txt (page 1 of 1)"


def test_load_multipage_pdf_preserves_page_indices(tmp_path: Path) -> None:
    """Multi-page PDF must preserve zero-based page indices and one-based citations."""
    pdf_path = tmp_path / "manual.pdf"
    pdf_path.write_bytes(
        build_pdf_bytes(["Introduction page", "Architecture page", "Deployment page"])
    )

    service = DocumentLoaderService()
    docs = service.load_file(pdf_path)

    assert len(docs) == 3
    assert [d.metadata["page"] for d in docs] == [0, 1, 2]
    assert [d.metadata["page_number"] for d in docs] == [1, 2, 3]
    assert all(d.metadata["total_pages"] == 3 for d in docs)
    assert [d.metadata["citation_label"] for d in docs] == [
        "manual.pdf (page 1 of 3)",
        "manual.pdf (page 2 of 3)",
        "manual.pdf (page 3 of 3)",
    ]
    assert len({d.metadata["document_id"] for d in docs}) == 1


def test_multipage_pdf_with_blank_page_preserves_original_page_numbers(
    tmp_path: Path,
) -> None:
    """Skipping an empty PDF page must NOT renumber subsequent original page indices."""
    pdf_path = tmp_path / "sparse.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["First page text", "", "Third page text"]))

    service = DocumentLoaderService()
    docs = service.load_file(pdf_path)

    assert len(docs) == 2
    assert [d.metadata["page"] for d in docs] == [0, 2]
    assert [d.metadata["page_number"] for d in docs] == [1, 3]
    assert [d.metadata["total_pages"] for d in docs] == [3, 3]
    assert [format_document_citation(d) for d in docs] == [
        "sparse.pdf (page 1 of 3)",
        "sparse.pdf (page 3 of 3)",
    ]


# ---------------------------------------------------------------------------
# Empty, corrupted, missing, and unsupported files
# ---------------------------------------------------------------------------


def test_empty_pdf_zero_bytes_and_blank_pages(tmp_path: Path) -> None:
    """Both 0-byte PDFs and PDFs with no extractable text must raise EmptyDocumentError."""
    zero_pdf = tmp_path / "zero.pdf"
    zero_pdf.write_bytes(b"")

    blank_pdf = tmp_path / "blank.pdf"
    blank_pdf.write_bytes(build_pdf_bytes(["", ""]))

    service = DocumentLoaderService()
    with pytest.raises(EmptyDocumentError, match="empty"):
        service.load_file(zero_pdf)

    with pytest.raises(EmptyDocumentError, match="no extractable text"):
        service.load_file(blank_pdf)


def test_empty_txt_zero_bytes_and_whitespace(tmp_path: Path) -> None:
    """Both 0-byte and whitespace-only TXT files must raise EmptyDocumentError."""
    zero_txt = tmp_path / "empty.txt"
    zero_txt.write_bytes(b"")

    ws_txt = tmp_path / "whitespace.txt"
    ws_txt.write_text("   \n\t  \n", encoding="utf-8")

    service = DocumentLoaderService()
    with pytest.raises(EmptyDocumentError):
        service.load_file(zero_txt)
    with pytest.raises(EmptyDocumentError):
        service.load_file(ws_txt)


def test_corrupted_pdf_handling(tmp_path: Path) -> None:
    """Invalid header or malformed PDF structure must raise CorruptedDocumentError."""
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"Not a real PDF at all!")

    broken_pdf = tmp_path / "broken.pdf"
    broken_pdf.write_bytes(b"%PDF-1.7\n1 0 obj\n<< /Broken >>\n%%EOF\n")

    service = DocumentLoaderService()
    with pytest.raises(CorruptedDocumentError, match="not a valid PDF"):
        service.load_file(fake_pdf)
    with pytest.raises(CorruptedDocumentError, match="Failed to parse PDF"):
        service.load_file(broken_pdf)


def test_corrupted_or_binary_txt_handling(tmp_path: Path) -> None:
    """Binary null bytes or invalid UTF-8 sequences in TXT must raise CorruptedDocumentError."""
    binary_txt = tmp_path / "binary.txt"
    binary_txt.write_bytes(b"hello\x00world")

    bad_utf8 = tmp_path / "bad_encoding.txt"
    bad_utf8.write_bytes(b"\xff\xfe\xfd\xfa")

    service = DocumentLoaderService()
    with pytest.raises(CorruptedDocumentError, match="binary null bytes"):
        service.load_file(binary_txt)
    with pytest.raises(CorruptedDocumentError, match="Failed to decode"):
        service.load_file(bad_utf8)


@pytest.mark.parametrize(
    "filename",
    ["document.docx", "data.csv", "archive.zip", "README", "script.py"],
)
def test_unsupported_file_extensions_rejected(tmp_path: Path, filename: str) -> None:
    """Unsupported or missing extensions must raise UnsupportedFileFormatError."""
    bad_file = tmp_path / filename
    bad_file.write_text("some content", encoding="utf-8")

    service = DocumentLoaderService()
    with pytest.raises(UnsupportedFileFormatError, match="Unsupported file format"):
        service.load_file(bad_file)


def test_missing_file_and_directory_rejected(tmp_path: Path) -> None:
    """Missing paths and directory paths must raise DocumentNotFoundError."""
    service = DocumentLoaderService()

    with pytest.raises(DocumentNotFoundError, match="not found"):
        service.load_file(tmp_path / "does_not_exist.pdf")

    with pytest.raises(DocumentNotFoundError, match="not a regular file"):
        service.load_file(tmp_path)


# ---------------------------------------------------------------------------
# Multiple uploads, duplicate filenames, and Unicode text
# ---------------------------------------------------------------------------


def test_duplicate_filenames_disambiguate_skip_and_error(tmp_path: Path) -> None:
    """Batch loading must handle duplicate filenames cleanly per DuplicatePolicy."""
    dir_a = tmp_path / "batch_a"
    dir_b = tmp_path / "batch_b"
    dir_a.mkdir()
    dir_b.mkdir()

    file_a = dir_a / "report.txt"
    file_b = dir_b / "report.txt"
    file_a.write_text("First report content", encoding="utf-8")
    file_b.write_text("Second report content", encoding="utf-8")

    service = DocumentLoaderService()

    # Default DISAMBIGUATE: keeps both without overwriting, preserves source_filename.
    docs = service.load_files([file_a, file_b])
    assert len(docs) == 2
    assert docs[0].page_content == "First report content"
    assert docs[1].page_content == "Second report content"
    assert docs[0].metadata["source_filename"] == "report.txt"
    assert docs[1].metadata["source_filename"] == "report.txt"
    assert docs[0].metadata["resolved_filename"] == "report.txt"
    assert docs[1].metadata["resolved_filename"] == "report (2).txt"
    assert docs[0].metadata["document_id"] != docs[1].metadata["document_id"]

    # SKIP: retains only the first file.
    skipped_docs = service.load_files([file_a, file_b], duplicate_policy=DuplicatePolicy.SKIP)
    assert len(skipped_docs) == 1
    assert skipped_docs[0].page_content == "First report content"

    # ERROR: fails explicitly.
    with pytest.raises(DuplicateFilenameError, match="Duplicate filename"):
        service.load_files([file_a, file_b], duplicate_policy=DuplicatePolicy.ERROR)


def test_multiple_document_uploads_with_duplicate_names() -> None:
    """In-memory multi-uploads must isolate staging paths and preserve all contents."""
    pdf_one = build_pdf_bytes(["First uploaded PDF"])
    pdf_two = build_pdf_bytes(["Second uploaded PDF", "Second PDF page two"])

    uploads = [
        UploadedDocumentInput(filename="../../folder/shared.pdf", content=pdf_one),
        UploadedDocumentInput(filename="shared.pdf", content=pdf_two),
        ("notes.txt", "Uploaded text notes".encode("utf-8")),
    ]

    service = DocumentLoaderService()
    docs = service.load_uploads(uploads)

    assert len(docs) == 4
    assert docs[0].metadata["source_filename"] == "shared.pdf"
    assert docs[0].metadata["resolved_filename"] == "shared.pdf"
    assert "First uploaded PDF" in docs[0].page_content

    assert docs[1].metadata["source_filename"] == "shared.pdf"
    assert docs[1].metadata["resolved_filename"] == "shared (2).pdf"
    assert docs[1].metadata["page"] == 0
    assert docs[2].metadata["page"] == 1
    assert docs[2].metadata["citation_label"] == "shared (2).pdf (page 2 of 2)"

    assert docs[3].metadata["source_filename"] == "notes.txt"
    assert docs[3].metadata["file_type"] == "txt"


def test_async_fastapi_uploads_integration() -> None:
    """load_fastapi_uploads should read UploadFile-like objects into standardized Documents."""
    fake_files = [
        _FakeUploadFile("alpha.txt", b"Alpha content"),
        _FakeUploadFile("beta.pdf", build_pdf_bytes(["Beta PDF content"])),
    ]

    service = DocumentLoaderService()
    docs = asyncio.run(service.load_fastapi_uploads(fake_files))

    assert len(docs) == 2
    assert docs[0].metadata["source_filename"] == "alpha.txt"
    assert docs[1].metadata["source_filename"] == "beta.pdf"


def test_unicode_text_support(tmp_path: Path) -> None:
    """Unicode characters across scripts and symbols must be extracted intact."""
    unicode_content = "Café résumé — 日本語テスト — مرحبا بالعالم — €100 🚀"
    txt_path = tmp_path / "unicode.txt"
    txt_path.write_text(unicode_content, encoding="utf-8")

    pdf_path = tmp_path / "latin_unicode.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Café naïve résumé"]))

    service = DocumentLoaderService()
    txt_docs = service.load_file(txt_path)
    pdf_docs = service.load_file(pdf_path)

    assert txt_docs[0].page_content == unicode_content
    assert "Café" in pdf_docs[0].page_content
    assert "résumé" in pdf_docs[0].page_content


# ---------------------------------------------------------------------------
# Layer separation, validation boundaries, & citation helpers
# ---------------------------------------------------------------------------


def test_file_size_limit_enforced(tmp_path: Path) -> None:
    """FileValidator should reject files exceeding max_file_size_bytes."""
    large_txt = tmp_path / "oversized.txt"
    large_txt.write_text("0123456789ABCDEF", encoding="utf-8")

    validator = FileValidator(max_file_size_bytes=8)
    with pytest.raises(FileSizeExceededError, match="exceeds maximum allowed size"):
        validator.validate_file(large_txt)


def test_citation_formatting_and_metadata_invariants() -> None:
    """Zero-based internal page index must map deterministically to one-based citations."""
    assert format_page_citation("spec.pdf", 0, 5) == "spec.pdf (page 1 of 5)"
    assert format_page_citation("spec.pdf", 4) == "spec.pdf (page 5)"

    with pytest.raises(ValueError, match="Zero-based page_index"):
        format_page_citation("spec.pdf", -1)

    with pytest.raises(ValidationError, match="page_number"):
        DocumentMetadata(
            document_id="abc123",
            source="spec.pdf",
            source_filename="spec.pdf",
            resolved_filename="spec.pdf",
            file_type=SupportedFileType.PDF,
            file_size_bytes=100,
            content_sha256="a" * 64,
            page=0,
            page_number=2,  # Mismatched with zero-based page=0
            total_pages=3,
            citation_label="spec.pdf (page 1 of 3)",
            loaded_at="2026-12-15T00:00:00+00:00",
        )


def test_separated_components_work_independently(tmp_path: Path) -> None:
    """FileValidator, DocumentExtractor, and MetadataProcessor compose cleanly."""
    sample = tmp_path / "component.txt"
    sample.write_text("Modular pipeline check.", encoding="utf-8")

    validator = FileValidator()
    extractor = DocumentExtractor()
    processor = MetadataProcessor()

    validated = validator.validate_file(sample)
    pages = extractor.extract(validated)
    docs = processor.build_documents(validated, pages)

    assert len(docs) == 1
    assert docs[0].page_content == "Modular pipeline check."
    assert docs[0].metadata["page"] == 0
    assert docs[0].metadata["page_number"] == 1
