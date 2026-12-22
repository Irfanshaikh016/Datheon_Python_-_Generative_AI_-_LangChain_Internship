"""Comprehensive tests for Phase 3 recursive text splitting and chunk management."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.chunking import (
    EmptyChunkInputError,
    InvalidChunkConfigError,
    TextChunkerService,
)
from app.core.config import Settings
from app.document_loader import DocumentLoaderService
from app.schemas.chunk import ChunkingConfig


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
                NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
            }
        )
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Short, long, and multi-page documents
# ---------------------------------------------------------------------------


def test_short_document_returns_single_chunk_with_traceability() -> None:
    """Short documents under chunk_size should yield a single intact chunk."""
    chunker = TextChunkerService()
    assert chunker.config.chunk_size == 1000
    assert chunker.config.chunk_overlap == 200

    doc = Document(
        page_content="Short executive summary for the RAG pipeline.",
        metadata={
            "document_id": "doc-short-1",
            "source_filename": "summary.txt",
            "page": 0,
            "page_number": 1,
            "total_pages": 1,
        },
    )

    chunks = chunker.split_document(doc)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.page_content == "Short executive summary for the RAG pipeline."
    assert chunk.metadata["parent_document_id"] == "doc-short-1"
    assert chunk.metadata["chunk_index"] == 0
    assert chunk.metadata["page_chunk_index"] == 0
    assert chunk.metadata["total_document_chunks"] == 1
    assert chunk.metadata["chunk_char_count"] == len(chunk.page_content)
    assert chunk.metadata["chunk_size_config"] == 1000
    assert chunk.metadata["chunk_overlap_config"] == 200


def test_long_document_splits_within_bounds_and_tracks_indices() -> None:
    """Long documents must split into multiple chunks <= chunk_size."""
    paragraphs = [
        f"Paragraph {i}: " + ("retrieval augmented generation context " * 8).strip()
        for i in range(12)
    ]
    long_text = "\n\n".join(paragraphs)
    assert len(long_text) > 2500

    chunker = TextChunkerService()
    doc = Document(
        page_content=long_text,
        metadata={"document_id": "doc-long-1", "source_filename": "guide.txt"},
    )

    chunks = chunker.split_document(doc)
    assert len(chunks) >= 3
    assert all(1 <= len(c.page_content) <= 1000 for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["total_document_chunks"] == len(chunks) for c in chunks)
    assert all(c.metadata["parent_document_id"] == "doc-long-1" for c in chunks)


def test_multipage_pdf_preserves_original_page_numbers_and_traceability(
    tmp_path: Path,
) -> None:
    """Multi-page PDF chunks must preserve zero-based page and one-based page_number."""
    page_1 = "Page one introduction. " + ("Sentence about embeddings and vectors. " * 25)
    page_2 = "Page two architecture. " + ("Sentence about retrieval and citations. " * 25)
    page_3 = "Page three conclusion. Short closing note."

    pdf_path = tmp_path / "architecture.pdf"
    pdf_path.write_bytes(_build_pdf_bytes([page_1, page_2, page_3]))

    loader = DocumentLoaderService()
    loaded_pages = loader.load_file(pdf_path)
    assert len(loaded_pages) == 3

    chunker = TextChunkerService(chunk_size=400, chunk_overlap=80)
    chunks = chunker.split_documents(loaded_pages)

    assert len(chunks) >= 5
    parent_ids = {c.metadata["parent_document_id"] for c in chunks}
    assert len(parent_ids) == 1

    # Verify page preservation across every chunk
    page_zero_chunks = [c for c in chunks if c.metadata["page"] == 0]
    page_one_chunks = [c for c in chunks if c.metadata["page"] == 1]
    page_two_chunks = [c for c in chunks if c.metadata["page"] == 2]

    assert len(page_zero_chunks) >= 2
    assert len(page_one_chunks) >= 2
    assert len(page_two_chunks) == 1

    for chunk in chunks:
        assert chunk.metadata["source_filename"] == "architecture.pdf"
        assert chunk.metadata["total_pages"] == 3
        assert chunk.metadata["page_number"] == chunk.metadata["page"] + 1
        assert chunk.metadata["citation_label"] == (
            f"architecture.pdf (page {chunk.metadata['page_number']} of 3)"
        )

    # Monotonic chunk_index across the entire parent document, resetting page_chunk_index per page
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert [c.metadata["page_chunk_index"] for c in page_zero_chunks] == list(
        range(len(page_zero_chunks))
    )
    assert [c.metadata["page_chunk_index"] for c in page_one_chunks] == list(
        range(len(page_one_chunks))
    )


# ---------------------------------------------------------------------------
# Empty documents & non-empty chunk guarantee
# ---------------------------------------------------------------------------


def test_empty_documents_prevent_empty_chunks_and_support_strict_mode() -> None:
    """Empty or whitespace-only documents must never produce empty chunks."""
    chunker = TextChunkerService()

    assert chunker.split_documents([]) == []

    mixed = [
        Document(page_content="", metadata={"source": "empty.txt"}),
        Document(page_content="   \n\t  ", metadata={"source": "blank.txt"}),
        Document(page_content="Valid non-empty text.", metadata={"source": "valid.txt"}),
    ]
    result = chunker.split_documents_structured(mixed)
    assert result.total_input_documents == 3
    assert result.skipped_empty_documents == 2
    assert result.total_chunks == 1
    assert len(result.chunks) == 1
    assert result.chunks[0].page_content == "Valid non-empty text."
    assert all(c.page_content.strip() != "" for c in result.chunks)

    with pytest.raises(EmptyChunkInputError, match="Cannot chunk empty document"):
        chunker.split_document(Document(page_content="   \n  "), raise_on_empty=True)


# ---------------------------------------------------------------------------
# Special characters, overlap verification, metadata, and unique IDs
# ---------------------------------------------------------------------------


def test_special_characters_and_unicode_preserved() -> None:
    """Text with Unicode, symbols, code fences, and punctuation must split cleanly."""
    special_text = (
        "Section §1 — Unicode: café, 日本語, مرحبا, €100 🚀.\n\n"
        "```python\n"
        "def query_rag(prompt: str) -> dict[str, float]:\n"
        "    return {'score': 0.987, 'tokens': 42}\n"
        "```\n\n"
        "Math & symbols: α + β >= γ; C++ / C# & SQL `SELECT * FROM docs WHERE id != 0;`."
    ) * 4

    chunker = TextChunkerService(chunk_size=300, chunk_overlap=50)
    chunks = chunker.split_document(
        Document(page_content=special_text, metadata={"source_filename": "special.txt"})
    )

    assert len(chunks) >= 2
    assert all(c.page_content.strip() for c in chunks)
    joined = "\n".join(c.page_content for c in chunks)
    for token in ("café", "日本語", "مرحبا", "€100", "🚀", "SELECT * FROM docs"):
        assert token in joined


def test_chunk_overlap_verification() -> None:
    """Consecutive chunks must share overlapping boundary characters."""
    # Continuous token stream with no separators verifies exact overlap mechanics,
    # and structured sentence text verifies overlap across natural splits.
    continuous = "".join(f"[{i:04d}]" for i in range(400))  # 2400 chars
    chunker = TextChunkerService(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.split_document(Document(page_content=continuous))

    assert len(chunks) == 3
    assert len(chunks[0].page_content) == 1000
    assert chunks[0].page_content[-200:] == chunks[1].page_content[:200]
    assert chunks[1].page_content[-200:] == chunks[2].page_content[:200]

    # Natural prose overlap verification
    prose = " ".join(f"word{i}" for i in range(300))
    prose_chunks = chunker.with_config(chunk_size=500, chunk_overlap=100).split_document(
        Document(page_content=prose)
    )
    assert len(prose_chunks) >= 3
    for prev_chunk, next_chunk in zip(prose_chunks, prose_chunks[1:]):
        prev_words = prev_chunk.page_content.split()
        next_words = next_chunk.page_content.split()
        # Tail words of previous chunk must match head words of next chunk.
        overlap_found = any(
            prev_words[-k:] == next_words[:k] for k in range(1, min(len(prev_words), len(next_words)) + 1)
        )
        assert overlap_found, "Expected overlapping boundary words between consecutive chunks."


def test_metadata_preservation_without_mutating_inputs() -> None:
    """All source metadata must be preserved and original Document left untouched."""
    original_meta = {
        "document_id": "doc-meta-42",
        "source": "/docs/hr_handbook.pdf",
        "source_filename": "hr_handbook.pdf",
        "resolved_filename": "hr_handbook.pdf",
        "file_type": "pdf",
        "page": 4,
        "page_number": 5,
        "total_pages": 12,
        "citation_label": "hr_handbook.pdf (page 5 of 12)",
        "department": "PeopleOps",
    }
    original_doc = Document(
        page_content="Clause 1. " * 120,
        metadata=dict(original_meta),
    )

    chunker = TextChunkerService(chunk_size=300, chunk_overlap=50)
    chunks = chunker.split_document(original_doc)

    assert len(chunks) >= 3
    # Caller's metadata dictionary must remain unpolluted by chunk-specific keys.
    assert original_doc.metadata == original_meta
    assert "chunk_id" not in original_doc.metadata

    for chunk in chunks:
        for key, value in original_meta.items():
            assert chunk.metadata[key] == value


def test_unique_chunk_ids_across_multiple_and_identical_documents() -> None:
    """Every emitted chunk across multiple documents must have a unique chunk_id."""
    doc_a = Document(
        page_content="Identical text content. " * 50,
        metadata={"source_filename": "a.txt"},
    )
    doc_b = Document(
        page_content="Identical text content. " * 50,
        metadata={"source_filename": "b.txt"},
    )
    doc_c_p0 = Document(
        page_content="Shared doc page zero. " * 40,
        metadata={"document_id": "shared-doc", "page": 0, "page_number": 1},
    )
    doc_c_p1 = Document(
        page_content="Shared doc page one. " * 40,
        metadata={"document_id": "shared-doc", "page": 1, "page_number": 2},
    )

    chunker = TextChunkerService(chunk_size=300, chunk_overlap=50)
    chunks = chunker.split_documents([doc_a, doc_b, doc_c_p0, doc_c_p1])

    chunk_ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(chunk_ids) >= 8
    assert len(set(chunk_ids)) == len(chunk_ids)


# ---------------------------------------------------------------------------
# Central & adjustable configuration validation
# ---------------------------------------------------------------------------


def test_central_settings_and_adjustable_chunk_config() -> None:
    """TextChunkerService must honor Settings defaults and allow safe adjustment."""
    settings = Settings(_env_file=None, chunk_size=600, chunk_overlap=120)
    chunker = TextChunkerService.from_settings(settings)

    assert chunker.config.chunk_size == 600
    assert chunker.config.chunk_overlap == 120

    adjusted = chunker.with_config(chunk_size=400, chunk_overlap=50)
    assert adjusted.config.chunk_size == 400
    assert adjusted.config.chunk_overlap == 50
    # Original instance remains unchanged.
    assert chunker.config.chunk_size == 600

    with pytest.raises(InvalidChunkConfigError, match="chunk_overlap"):
        TextChunkerService(chunk_size=200, chunk_overlap=200)

    with pytest.raises(InvalidChunkConfigError, match="chunk_overlap"):
        chunker.with_config(chunk_overlap=700)

    with pytest.raises(InvalidChunkConfigError):
        TextChunkerService(config=ChunkingConfig(chunk_size=100, chunk_overlap=10), separators=[])
