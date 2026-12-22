"""Comprehensive tests for Phase 5 persistent ChromaDB vector storage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.chunking import TextChunkerService
from app.core.config import Settings
from app.document_loader import DocumentLoaderService
from app.embeddings import GeminiEmbeddingService
from app.schemas.embedding import DocumentEmbeddingResult, EmbeddedChunkRecord
from app.schemas.vectorstore import ConflictPolicy
from app.vectorstore import (
    ChromaClientManager,
    ChromaVectorStoreService,
    CollectionNotFoundError,
    DocumentNotIndexedError,
    DuplicateChunkError,
    DuplicateDocumentError,
    InvalidVectorRecordError,
    PartialInsertionError,
    VectorDimensionMismatchError,
    VectorStoreInitializationError,
    sanitize_metadata_for_chroma,
)


class _DeterministicMockEmbeddings(Embeddings):
    """Deterministic Embeddings implementation for isolated Phase 5 tests."""

    def __init__(self, dimension: int = 8) -> None:
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            seed = float((sum(ord(ch) for ch in text) % 50) + 1) / 100.0
            vectors.append([seed + (dim * 0.01) + (idx * 0.001) for dim in range(self.dimension)])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _make_service(tmp_path: Path, *, collection_name: str = "test_docs") -> ChromaVectorStoreService:
    persist_dir = tmp_path / "chroma_db"
    settings = Settings(
        _env_file=None,
        chroma_persist_directory=persist_dir,
        chroma_collection_name=collection_name,
        gemini_api_key="AIzaSyVectorStoreTestKey1234567890",
    )
    return ChromaVectorStoreService.from_settings(settings)


def _make_embedding_service(dimension: int = 8) -> GeminiEmbeddingService:
    settings = Settings(
        _env_file=None,
        gemini_api_key="AIzaSyVectorStoreTestKey1234567890",
    )
    return GeminiEmbeddingService(
        settings=settings,
        embeddings_client=_DeterministicMockEmbeddings(dimension=dimension),
    )


def _make_chunk(
    text: str,
    *,
    chunk_id: str,
    parent_document_id: str,
    page: int = 0,
    source_filename: str = "guide.pdf",
    content_sha256: str | None = None,
) -> Document:
    meta: dict[str, Any] = {
        "chunk_id": chunk_id,
        "parent_document_id": parent_document_id,
        "document_id": parent_document_id,
        "source_filename": source_filename,
        "resolved_filename": source_filename,
        "page": page,
        "page_number": page + 1,
        "total_pages": 3,
        "citation_label": f"{source_filename} (page {page + 1} of 3)",
        "start_index": None,  # Verify None values are sanitized cleanly before Chroma insert.
    }
    if content_sha256 is not None:
        meta["content_sha256"] = content_sha256
    return Document(page_content=text, metadata=meta)


def _make_embedding_result(
    chunks: list[Document],
    *,
    dimension: int = 8,
) -> DocumentEmbeddingResult:
    mock_embedder = _DeterministicMockEmbeddings(dimension=dimension)
    vectors = mock_embedder.embed_documents([c.page_content for c in chunks])
    records = [
        EmbeddedChunkRecord(
            chunk_id=str(c.metadata["chunk_id"]),
            parent_document_id=str(c.metadata["parent_document_id"]),
            embedding=vec,
            dimension=dimension,
            text_char_count=len(c.page_content),
            metadata=dict(c.metadata),
        )
        for c, vec in zip(chunks, vectors)
    ]
    return DocumentEmbeddingResult(
        model="gemini-embedding-001",
        dimension=dimension,
        total_chunks=len(records),
        batch_count=1,
        records=records,
    )


# ---------------------------------------------------------------------------
# Initialization, collection creation, reuse, & LangChain binding
# ---------------------------------------------------------------------------


def test_database_initialization_and_invalid_path_rejected(tmp_path: Path) -> None:
    """ChromaClientManager initializes persistent SQLite storage and rejects file paths."""
    persist_dir = tmp_path / "vector_db"
    client_mgr = ChromaClientManager(persist_dir)
    assert client_mgr.is_initialized is False

    client = client_mgr.get_client()
    assert client_mgr.is_initialized is True
    assert client.heartbeat() > 0
    assert (persist_dir / "chroma.sqlite3").exists()
    client_mgr.close()
    assert client_mgr.is_initialized is False

    not_a_dir = tmp_path / "file_not_dir.txt"
    not_a_dir.write_text("occupied", encoding="utf-8")
    bad_mgr = ChromaClientManager(not_a_dir)
    with pytest.raises(VectorStoreInitializationError, match="not a directory"):
        bad_mgr.get_client()


def test_collection_creation_reuse_and_langchain_binding(tmp_path: Path) -> None:
    """Collections should be created once, reused cleanly, and wrapped by langchain-chroma."""
    service = _make_service(tmp_path, collection_name="knowledge_base")
    try:
        with pytest.raises(CollectionNotFoundError):
            service.collection_manager.get_collection("knowledge_base")

        stats = service.ensure_ready()
        assert stats.collection_name == "knowledge_base"
        assert stats.total_chunks == 0
        assert stats.metadata.get("hnsw:space") == "cosine"

        # Insert 1 chunk, then call ensure_ready() again and confirm reuse without overwrite.
        chunk = _make_chunk("Persisted chunk", chunk_id="doc1:c0", parent_document_id="doc1")
        service.index_chunks([chunk], _make_embedding_service(dimension=8))

        reused_stats = service.ensure_ready()
        assert reused_stats.total_chunks == 1
        assert reused_stats.parent_document_ids == ["doc1"]

        lc_store = service.get_langchain_store(embedding_service=_make_embedding_service(dimension=8))
        assert isinstance(lc_store, Chroma)
        assert lc_store._collection.count() == 1
    finally:
        service.close()


# ---------------------------------------------------------------------------
# Vector insertion, batching, metadata & text preservation
# ---------------------------------------------------------------------------


def test_end_to_end_vector_insertion_metadata_and_text_preservation(tmp_path: Path) -> None:
    """Documents -> Chunks -> Embeddings -> ChromaDB must preserve exact text, IDs, and metadata."""
    txt_file = tmp_path / "engineering_notes.txt"
    txt_file.write_text(
        ("Paragraph one on retrieval pipelines. " * 25)
        + "\n\n"
        + ("Paragraph two on persistent storage. " * 25),
        encoding="utf-8",
    )

    loaded = DocumentLoaderService().load_file(txt_file)
    chunks = TextChunkerService(chunk_size=400, chunk_overlap=80).split_documents(loaded)
    assert len(chunks) >= 3

    doc_id = chunks[0].metadata["parent_document_id"]
    embed_service = _make_embedding_service(dimension=10)
    store_service = _make_service(tmp_path)

    try:
        index_res = store_service.index_chunks(chunks, embed_service)
        assert index_res.inserted_count == len(chunks)
        assert index_res.skipped_count == 0
        assert index_res.dimension == 10
        assert index_res.parent_document_ids == [doc_id]

        stored = store_service.get_document_chunks(doc_id)
        assert len(stored) == len(chunks)

        stored_by_id = {rec.chunk_id: rec for rec in stored}
        for orig in chunks:
            cid = orig.metadata["chunk_id"]
            rec = stored_by_id[cid]
            assert rec.page_content == orig.page_content
            assert rec.parent_document_id == doc_id
            assert rec.dimension == 10
            assert rec.metadata["source_filename"] == "engineering_notes.txt"
            assert rec.metadata["page"] == 0
            assert rec.metadata["page_number"] == 1
            assert rec.metadata["citation_label"] == "engineering_notes.txt (page 1 of 1)"
    finally:
        store_service.close()


def test_batch_insertion_splits_into_configured_batches(tmp_path: Path) -> None:
    """5 chunks with insert_batch_size=2 must execute 3 batches and store all 5 chunks."""
    chunks = [
        _make_chunk(
            f"Batch chunk text {i}",
            chunk_id=f"batchdoc:c{i}",
            parent_document_id="batchdoc",
            page=i % 3,
        )
        for i in range(5)
    ]
    embed_res = _make_embedding_result(chunks, dimension=6)

    service = _make_service(tmp_path)
    try:
        res = service.store_embedded_chunks(chunks, embed_res, batch_size=2)
        assert res.batch_count == 3
        assert res.inserted_count == 5
        assert res.inserted_chunk_ids == [f"batchdoc:c{i}" for i in range(5)]

        stats = service.inspect_collection()
        assert stats.total_chunks == 5
        assert stats.embedding_dimension == 6
    finally:
        service.close()


def test_metadata_sanitizer_handles_none_and_complex_types() -> None:
    """sanitize_metadata_for_chroma must drop None and convert Path/list cleanly."""
    raw = {
        "source_filename": "doc.pdf",
        "page": 2,
        "flag": True,
        "score": 0.95,
        "start_index": None,
        "path": Path("/tmp/doc.pdf"),
        "tags": ["rag", "chroma"],
    }
    clean = sanitize_metadata_for_chroma(raw)
    assert "start_index" not in clean
    assert clean["source_filename"] == "doc.pdf"
    assert clean["page"] == 2
    assert clean["flag"] is True
    assert clean["path"] == str(Path("/tmp/doc.pdf"))
    assert clean["tags"] == '["rag", "chroma"]'


# ---------------------------------------------------------------------------
# Duplicate handling, re-indexing, empty/invalid input, dimension mismatch
# ---------------------------------------------------------------------------


def test_duplicate_chunk_ids_rejected(tmp_path: Path) -> None:
    """Duplicate chunk IDs within a batch or against existing storage must raise DuplicateChunkError."""
    c1 = _make_chunk("Alpha", chunk_id="dup:c0", parent_document_id="dup1")
    c2 = _make_chunk("Beta", chunk_id="dup:c0", parent_document_id="dup2")
    dup_batch_res = _make_embedding_result([c1, c2], dimension=4)

    service = _make_service(tmp_path)
    try:
        with pytest.raises(DuplicateChunkError, match="within the same insertion batch"):
            service.store_embedded_chunks([c1, c2], dup_batch_res)

        # Store c1, then try storing another doc reusing c1's chunk_id.
        service.store_embedded_chunks([c1], _make_embedding_result([c1], dimension=4))
        c_conflict = _make_chunk("Gamma", chunk_id="dup:c0", parent_document_id="other_doc")
        with pytest.raises(DuplicateChunkError, match="already exist"):
            service.store_embedded_chunks(
                [c_conflict],
                _make_embedding_result([c_conflict], dimension=4),
            )
    finally:
        service.close()


def test_duplicate_documents_reject_skip_and_replace_policies(tmp_path: Path) -> None:
    """Duplicate documents must honor REJECT, SKIP_EXISTING, and REPLACE policies."""
    sha = "b" * 64
    chunks_v1 = [
        _make_chunk("Version 1 chunk 0", chunk_id="docA:c0", parent_document_id="docA", content_sha256=sha),
        _make_chunk("Version 1 chunk 1", chunk_id="docA:c1", parent_document_id="docA", content_sha256=sha),
        _make_chunk("Version 1 chunk 2", chunk_id="docA:c2", parent_document_id="docA", content_sha256=sha),
    ]
    service = _make_service(tmp_path)
    try:
        service.store_embedded_chunks(chunks_v1, _make_embedding_result(chunks_v1, dimension=4))

        # 1. REJECT on same parent_document_id
        with pytest.raises(DuplicateDocumentError, match="already indexed"):
            service.store_embedded_chunks(chunks_v1, _make_embedding_result(chunks_v1, dimension=4))

        # 2. REJECT on different document_id with identical content_sha256
        dup_sha_chunk = [
            _make_chunk(
                "Same content new id",
                chunk_id="docB:c0",
                parent_document_id="docB",
                content_sha256=sha,
            )
        ]
        with pytest.raises(DuplicateDocumentError, match="matching content SHA-256"):
            service.store_embedded_chunks(dup_sha_chunk, _make_embedding_result(dup_sha_chunk, dimension=4))

        # 3. SKIP_EXISTING: idempotent no-op
        skip_res = service.store_embedded_chunks(
            chunks_v1,
            _make_embedding_result(chunks_v1, dimension=4),
            conflict_policy=ConflictPolicy.SKIP_EXISTING,
        )
        assert skip_res.inserted_count == 0
        assert skip_res.skipped_count == 3
        assert service.inspect_collection().total_chunks == 3

        # 4. REPLACE: re-indexes cleanly with fewer chunks (no stale chunk docA:c2 left behind!)
        chunks_v2 = [
            _make_chunk("Version 2 updated chunk 0", chunk_id="docA:c0", parent_document_id="docA"),
            _make_chunk("Version 2 updated chunk 1", chunk_id="docA:c1", parent_document_id="docA"),
        ]
        replace_res = service.store_embedded_chunks(
            chunks_v2,
            _make_embedding_result(chunks_v2, dimension=4),
            conflict_policy=ConflictPolicy.REPLACE,
        )
        assert replace_res.replaced_count == 3
        assert replace_res.inserted_count == 2
        stored = service.get_document_chunks("docA")
        assert len(stored) == 2
        assert {r.page_content for r in stored} == {
            "Version 2 updated chunk 0",
            "Version 2 updated chunk 1",
        }
    finally:
        service.close()


def test_dimension_mismatch_and_empty_or_invalid_insertion_rejected(tmp_path: Path) -> None:
    """Dimension mismatches, empty inputs, and missing traceability metadata must fail safely."""
    service = _make_service(tmp_path)
    try:
        c8 = [_make_chunk("Eight dims", chunk_id="d8:c0", parent_document_id="d8")]
        service.store_embedded_chunks(c8, _make_embedding_result(c8, dimension=8))

        # Dimension mismatch against existing collection vectors
        c5 = [_make_chunk("Five dims", chunk_id="d5:c0", parent_document_id="d5")]
        with pytest.raises(VectorDimensionMismatchError, match="expects 8-dimensional"):
            service.store_embedded_chunks(c5, _make_embedding_result(c5, dimension=5))

        # Empty insertion
        with pytest.raises(InvalidVectorRecordError, match="empty chunk sequence"):
            service.store_embedded_chunks([], _make_embedding_result(c8, dimension=8))

        # Missing parent_document_id traceability
        no_parent_doc = Document(page_content="Orphan chunk", metadata={"chunk_id": "orphan:c0"})
        no_parent_res = DocumentEmbeddingResult(
            model="gemini-embedding-001",
            dimension=8,
            total_chunks=1,
            batch_count=1,
            records=[
                EmbeddedChunkRecord(
                    chunk_id="orphan:c0",
                    parent_document_id=None,
                    embedding=[0.1] * 8,
                    dimension=8,
                    text_char_count=len("Orphan chunk"),
                    metadata={"chunk_id": "orphan:c0"},
                )
            ],
        )
        with pytest.raises(InvalidVectorRecordError, match="missing required 'parent_document_id'"):
            service.store_embedded_chunks([no_parent_doc], no_parent_res)
    finally:
        service.close()


# ---------------------------------------------------------------------------
# Deletion, persistence across restart/reopening, & partial failure rollback
# ---------------------------------------------------------------------------


def test_document_deletion_and_nonexistent_document_handling(tmp_path: Path) -> None:
    """Deleting a document removes only its chunks; nonexistent deletion respects missing_ok."""
    doc1_chunks = [
        _make_chunk("Doc 1 chunk 0", chunk_id="doc1:c0", parent_document_id="doc1"),
        _make_chunk("Doc 1 chunk 1", chunk_id="doc1:c1", parent_document_id="doc1"),
    ]
    doc2_chunks = [
        _make_chunk("Doc 2 chunk 0", chunk_id="doc2:c0", parent_document_id="doc2"),
    ]

    service = _make_service(tmp_path)
    try:
        service.store_embedded_chunks(doc1_chunks, _make_embedding_result(doc1_chunks, dimension=4))
        service.store_embedded_chunks(doc2_chunks, _make_embedding_result(doc2_chunks, dimension=4))
        assert service.inspect_collection().total_chunks == 3

        del_res = service.delete_document("doc1")
        assert del_res.deleted is True
        assert del_res.deleted_chunk_count == 2
        assert set(del_res.deleted_chunk_ids) == {"doc1:c0", "doc1:c1"}

        stats = service.inspect_collection()
        assert stats.total_chunks == 1
        assert stats.parent_document_ids == ["doc2"]
        assert service.get_document_chunks("doc1") == []

        # Nonexistent document with missing_ok=True
        noop = service.delete_document("does-not-exist", missing_ok=True)
        assert noop.deleted is False
        assert noop.deleted_chunk_count == 0

        # Nonexistent document with missing_ok=False
        with pytest.raises(DocumentNotIndexedError, match="does not exist"):
            service.delete_document("does-not-exist", missing_ok=False)
    finally:
        service.close()


def test_persistence_across_client_recreation_and_reopening(tmp_path: Path) -> None:
    """Stored documents, texts, metadata, and vectors must survive closing and reopening ChromaDB."""
    chunks = [
        _make_chunk("Persistent page zero", chunk_id="pdoc:c0", parent_document_id="pdoc", page=0),
        _make_chunk("Persistent page one", chunk_id="pdoc:c1", parent_document_id="pdoc", page=1),
    ]
    embed_res = _make_embedding_result(chunks, dimension=6)

    first_service = _make_service(tmp_path, collection_name="persisted_col")
    first_service.store_embedded_chunks(chunks, embed_res)
    first_service.close()

    # Simulate fresh application restart pointing to the same directory and collection.
    reopened_service = _make_service(tmp_path, collection_name="persisted_col")
    try:
        stats = reopened_service.inspect_collection()
        assert stats.total_chunks == 2
        assert stats.unique_document_count == 1
        assert stats.parent_document_ids == ["pdoc"]
        assert stats.source_filenames == ["guide.pdf"]
        assert stats.embedding_dimension == 6

        records = reopened_service.get_chunks_by_ids(["pdoc:c0", "pdoc:c1"])
        assert len(records) == 2
        by_id = {r.chunk_id: r for r in records}
        assert by_id["pdoc:c0"].page_content == "Persistent page zero"
        assert by_id["pdoc:c1"].page_content == "Persistent page one"
        assert by_id["pdoc:c1"].metadata["page"] == 1
        assert by_id["pdoc:c1"].metadata["page_number"] == 2
        assert by_id["pdoc:c0"].embedding == pytest.approx(embed_res.records[0].embedding)
    finally:
        reopened_service.close()


def test_partial_insertion_failure_rolls_back_committed_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If batch 1 fails after batch 0 succeeds, batch 0 must be rolled back cleanly."""
    chunks = [
        _make_chunk(f"Chunk {i}", chunk_id=f"pfail:c{i}", parent_document_id="pfail")
        for i in range(4)
    ]
    embed_res = _make_embedding_result(chunks, dimension=4)

    service = _make_service(tmp_path)
    try:
        collection = service.collection_manager.get_or_create_collection("test_docs")
        original_add = collection.add
        call_count = 0

        def _failing_on_second_batch(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("Simulated disk write failure on batch 1")
            return original_add(*args, **kwargs)

        monkeypatch.setattr(collection, "add", _failing_on_second_batch)
        # Ensure service uses the monkeypatched collection object.
        monkeypatch.setattr(
            service.collection_manager,
            "get_or_create_collection",
            lambda *_args, **_kwargs: collection,
        )

        with pytest.raises(PartialInsertionError) as exc_info:
            service.store_embedded_chunks(chunks, embed_res, batch_size=2)

        err = exc_info.value
        assert err.failed_batch_index == 1
        assert err.inserted_ids_before_failure == ["pfail:c0", "pfail:c1"]
        assert err.rolled_back is True
        assert collection.count() == 0
    finally:
        service.close()
