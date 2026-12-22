"""Unit tests for DocumentReader (TXT, PDF, DOCX, raw text, limits, and errors)."""

import io
import logging
from pathlib import Path

import docx
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from app.config import Settings
from app.utils.document_reader import (
    CorruptedDocumentError,
    DocumentReader,
    EmptyDocumentError,
    FileTooLargeError,
    ScannedPDFError,
    UnsupportedFileTypeError,
    sanitize_filename,
)


def _make_settings(tmp_path: Path, max_upload_size_mb: int = 1) -> Settings:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    return Settings(_env_file=env_file, max_upload_size_mb=max_upload_size_mb)


def _build_text_pdf_bytes(line_text: str) -> bytes:
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({line_text}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_blank_pdf_bytes() -> bytes:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=300, height=300)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = docx.Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_read_txt_file_and_bytes(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    txt_path = tmp_path / "resume.txt"
    secret_body = "Candidate: Sensitive Candidate Name\r\nEmail: secret@example.com\r\n\r\n\r\nSkills: Python"
    txt_path.write_bytes(secret_body.encode("utf-8-sig"))

    with caplog.at_level(logging.INFO, logger="intelliextract.document_reader"):
        doc = reader.read_file(txt_path)

    assert doc.file_type == "txt"
    assert doc.filename == "resume.txt"
    assert "Skills: Python" in doc.text
    assert doc.metadata["encoding"] == "utf-8-sig"
    assert doc.metadata["char_count"] == len(doc.text)
    assert "Sensitive Candidate Name" not in caplog.text


def test_read_pdf_with_embedded_text(tmp_path: Path) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    pdf_bytes = _build_text_pdf_bytes("Aarav Mehta Resume Python FastAPI")

    doc = reader.read_bytes(pdf_bytes, filename="sample.pdf")
    assert doc.file_type == "pdf"
    assert doc.filename == "sample.pdf"
    assert doc.metadata["page_count"] == 1
    assert "Aarav Mehta Resume Python FastAPI" in doc.text


def test_scanned_pdf_without_text_layer_raises_clear_error(tmp_path: Path) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    blank_pdf = _build_blank_pdf_bytes()

    with pytest.raises(ScannedPDFError, match="OCR is not enabled"):
        reader.read_bytes(blank_pdf, filename="scanned_cv.pdf")


def test_read_docx_paragraphs_and_tables(tmp_path: Path) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    docx_bytes = _build_docx_bytes(
        paragraphs=["KAVYA MENON", "Backend Engineer"],
        table_rows=[["Category", "Skills"], ["Languages", "Python, SQL"]],
    )

    doc = reader.read_bytes(docx_bytes, filename="cv.docx")
    assert doc.file_type == "docx"
    assert doc.metadata["paragraph_count"] == 2
    assert doc.metadata["table_count"] == 1
    assert "Backend Engineer" in doc.text
    assert "Languages | Python, SQL" in doc.text


def test_read_raw_text_normalizes_whitespace(tmp_path: Path) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    doc = reader.read_raw_text("  Line 1  \r\n\r\n\r\nLine 2  ", source_name="paste.txt")

    assert doc.file_type == "raw_text"
    assert doc.filename == "paste.txt"
    assert doc.text == "Line 1\n\nLine 2"


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("empty.txt", b""),
        ("blank.txt", b"   \n\t  "),
        ("empty.pdf", b""),
        ("empty.docx", _build_docx_bytes(paragraphs=[""])),
    ],
)
def test_empty_documents_raise_empty_document_error(
    tmp_path: Path, filename: str, payload: bytes
) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    with pytest.raises(EmptyDocumentError):
        reader.read_bytes(payload, filename=filename)


def test_empty_raw_text_raises_empty_document_error(tmp_path: Path) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    with pytest.raises(EmptyDocumentError):
        reader.read_raw_text("   \n  ")


@pytest.mark.parametrize("bad_name", ["malware.exe", "sheet.xlsx", "photo.png", "noext"])
def test_unsupported_extensions_rejected(tmp_path: Path, bad_name: str) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    with pytest.raises(UnsupportedFileTypeError):
        reader.read_bytes(b"hello", filename=bad_name)


@pytest.mark.parametrize(
    "filename,corrupt_bytes",
    [
        ("broken.pdf", b"%PDF-1.4-not-a-real-pdf-garbage"),
        ("broken.docx", b"PK\x03\x04corrupted-zip-data"),
        ("binary.txt", b"\x00\x01\x02\x03binary-exe"),
    ],
)
def test_corrupted_files_raise_corrupted_document_error(
    tmp_path: Path, filename: str, corrupt_bytes: bytes
) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    with pytest.raises(CorruptedDocumentError):
        reader.read_bytes(corrupt_bytes, filename=filename)


def test_encrypted_pdf_rejected(tmp_path: Path) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path))
    writer = pypdf.PdfWriter()
    writer.append_pages_from_reader(pypdf.PdfReader(io.BytesIO(_build_text_pdf_bytes("Secret"))))
    writer.encrypt("topsecret")
    buf = io.BytesIO()
    writer.write(buf)

    with pytest.raises(CorruptedDocumentError, match="encrypted"):
        reader.read_bytes(buf.getvalue(), filename="locked.pdf")


def test_max_upload_size_enforced(tmp_path: Path) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path, max_upload_size_mb=1))
    oversized = b"A" * (1024 * 1024 + 1)

    with pytest.raises(FileTooLargeError, match="maximum allowed limit"):
        reader.read_bytes(oversized, filename="huge.txt")

    with pytest.raises(FileTooLargeError):
        reader.read_raw_text("A" * (1024 * 1024 + 10))


def test_filename_path_traversal_is_sanitized(tmp_path: Path) -> None:
    assert sanitize_filename("../../etc/evil/resume.txt") == "resume.txt"
    reader = DocumentReader(settings=_make_settings(tmp_path))
    doc = reader.read_bytes(b"Resume: Jane Doe", filename="../../etc/evil/resume.txt")
    assert doc.filename == "resume.txt"


def test_pdf_page_limit_enforced(tmp_path: Path) -> None:
    reader = DocumentReader(settings=_make_settings(tmp_path), max_pdf_pages=2)
    writer = pypdf.PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)

    with pytest.raises(FileTooLargeError, match="exceeding the maximum limit of 2 pages"):
        reader.read_bytes(buf.getvalue(), filename="many_pages.pdf")


def test_docx_decompression_size_limit_enforced(tmp_path: Path) -> None:
    reader = DocumentReader(
        settings=_make_settings(tmp_path), max_docx_uncompressed_bytes=500
    )
    docx_bytes = _build_docx_bytes(paragraphs=["Long paragraph " * 50])

    with pytest.raises(FileTooLargeError, match="uncompressed contents"):
        reader.read_bytes(docx_bytes, filename="zip_bomb_sim.docx")
