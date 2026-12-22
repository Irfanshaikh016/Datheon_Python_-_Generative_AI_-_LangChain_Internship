"""Comprehensive tests for Phase 6 semantic document retrieval."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from google.genai.errors import ClientError
from langchain_core.embeddings import Embeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.chunking import TextChunkerService
from app.core.config import Settings
from app.document_loader import DocumentLoaderService
from app.embeddings import GeminiEmbeddingService
from app.retrieval import (
    EmptyQueryError,
    InvalidMetadataFilterError,
    InvalidRetrievalConfigError,
    MissingVectorDatabaseError,
    QueryEmbeddingFailureError,
    RetrievalCollectionNotFoundError,
    RetrievalDimensionMismatchError,
    RetrievalFilters,
    RetrievalRequest,
    RetrievalResponse,
    SemanticRetrievalService,
)
from app.vectorstore import ChromaVectorStoreService


class _TopicSemanticMockEmbeddings(Embeddings):
    """Deterministic 4D topic-space embedder so semantic relevance is genuinely testable."""

    _TOPICS: tuple[tuple[str, ...], ...] = (
        ("vacation", "leave", "pto", "holiday", "employees", "hr", "policy"),
        ("kubernetes", "docker", "pod", "cluster", "container", "deployment"),
        ("postgres", "migration", "schema", "sql", "database", "alembic"),
        ("invoice", "billing", "payment", "vat", "receipt", "tax"),
    )

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension
        self.query_calls: list[str] = []

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        scores = [
            float(sum(1 for kw in keywords if kw in lowered))
            for keywords in self._TOPICS
        ]
        # Pad or truncate to configured dimension while avoiding zero vectors.
        vec = [scores[i] if i < len(scores) else 0.0 for i in range(self.dimension)]
        if sum(vec) == 0.0:
            vec = [0.05] * self.dimension
        else:
            norm = sum(x * x for x in vec) ** 0.5
            vec = [x / norm for x in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._encode(text)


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
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _setup_indexed_corpus(
    tmp_path: Path,
    *,
    collection_name: str = "knowledge_base",
    dimension: int = 4,
) -> tuple[
    Settings,
    _TopicSemanticMockEmbeddings,
    GeminiEmbeddingService,
    ChromaVectorStoreService,
    dict[str, str],
]:
    persist_dir = tmp_path / "chroma_db"
    settings = Settings(
        _env_file=None,
        gemini_api_key="AIzaSyRetrievalUnitTestKey123456789",
        chroma_persist_directory=persist_dir,
        chroma_collection_name=collection_name,
        retrieval_top_k=5,
    )

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    # Multi-page PDF covering 3 distinct topics across pages 0, 1, 2
    handbook_pdf = docs_dir / "handbook.pdf"
    handbook_pdf.write_bytes(
        _build_pdf_bytes(
            [
                "General company onboarding welcome guide and office hours.",
                "Annual vacation leave and PTO holiday policy gives employees 20 days off.",
                "Corporate billing invoice and VAT tax receipt reimbursement rules.",
            ]
        )
    )

    devops_txt = docs_dir / "devops.txt"
    devops_txt.write_text(
        "Kubernetes cluster deployment runs container pods with rolling updates.",
        encoding="utf-8",
    )

    db_txt = docs_dir / "database.txt"
    db_txt.write_text(
        "Postgres database schema migration runs via alembic SQL scripts.",
        encoding="utf-8",
    )

    loaded = DocumentLoaderService().load_files([handbook_pdf, devops_txt, db_txt])
    chunks = TextChunkerService(chunk_size=500, chunk_overlap=50).split_documents(loaded)

    mock_client = _TopicSemanticMockEmbeddings(dimension=dimension)
    embed_service = GeminiEmbeddingService(settings=settings, embeddings_client=mock_client)
    vectorstore = ChromaVectorStoreService.from_settings(settings)
    vectorstore.index_chunks(chunks, embed_service)

    doc_ids_by_file = {
        chunk.metadata["source_filename"]: chunk.metadata["parent_document_id"]
        for chunk in chunks
    }
    return settings, mock_client, embed_service, vectorstore, doc_ids_by_file


# ---------------------------------------------------------------------------
# Query embedding integration, basic retrieval, top-K, metadata & page accuracy
# ---------------------------------------------------------------------------


def test_query_embedding_integration_and_basic_semantic_retrieval(tmp_path: Path) -> None:
    """Query must be embedded via GeminiEmbeddingService and retrieve the most relevant chunk."""
    settings, mock_client, embed_svc, vectorstore, _ = _setup_indexed_corpus(tmp_path)
    try:
        retrieval = SemanticRetrievalService(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )

        response = retrieval.search("What is the employee annual vacation leave policy?")

        assert isinstance(response, RetrievalResponse)
        assert mock_client.query_calls == ["What is the employee annual vacation leave policy?"]
        assert response.query == "What is the employee annual vacation leave policy?"
        assert response.collection_name == "knowledge_base"
        assert response.top_k == 5
        assert response.retrieval_count == 5

        top = response.chunks[0]
        assert top.rank == 1
        assert "vacation" in top.content.lower()
        assert top.source_filename == "handbook.pdf"
        assert top.page == 1  # Zero-based internal index of page 2
        assert top.page_number == 2  # One-based display page number
        assert top.citation_label == "handbook.pdf (page 2 of 3)"
        assert top.distance_metric == "cosine"
        assert top.distance < response.chunks[1].distance

        # Ensure no raw embeddings or secrets leak in serialized RetrievalResponse.
        serialized = response.model_dump_json()
        assert "AIzaSy" not in serialized
        assert "embedding" not in response.chunks[0].model_dump()
    finally:
        vectorstore.close()


def test_top_k_behavior_and_ordering(tmp_path: Path) -> None:
    """top_k must cap returned results and preserve ascending distance order."""
    settings, _, embed_svc, vectorstore, _ = _setup_indexed_corpus(tmp_path)
    try:
        retrieval = SemanticRetrievalService.from_services(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
            top_k=2,
        )

        res = retrieval.search("kubernetes container pod deployment")
        assert res.top_k == 2
        assert res.retrieval_count == 2
        assert "kubernetes" in res.chunks[0].content.lower()
        assert res.chunks[0].source_filename == "devops.txt"
        assert res.chunks[0].distance <= res.chunks[1].distance

        # Per-request top_k override
        res_three = retrieval.search("postgres sql migration", top_k=3)
        assert res_three.top_k == 3
        assert res_three.retrieval_count == 3
        assert "postgres" in res_three.chunks[0].content.lower()
    finally:
        vectorstore.close()


def test_metadata_preservation_and_source_page_accuracy(tmp_path: Path) -> None:
    """Retrieved chunks must preserve all original chunk metadata and PDF page numbers."""
    settings, _, embed_svc, vectorstore, doc_ids = _setup_indexed_corpus(tmp_path)
    try:
        retrieval = SemanticRetrievalService(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )

        res = retrieval.search("corporate billing invoice VAT tax receipt", top_k=1)
        assert res.retrieval_count == 1
        hit = res.chunks[0]
        assert hit.source_filename == "handbook.pdf"
        assert hit.resolved_filename == "handbook.pdf"
        assert hit.parent_document_id == doc_ids["handbook.pdf"]
        assert hit.page == 2
        assert hit.page_number == 3
        assert hit.citation_label == "handbook.pdf (page 3 of 3)"
        assert hit.metadata["total_pages"] == 3
        assert hit.metadata["chunk_id"] == hit.chunk_id
    finally:
        vectorstore.close()


# ---------------------------------------------------------------------------
# Document-specific filtering, multi-doc retrieval, & relevance threshold
# ---------------------------------------------------------------------------


def test_document_specific_and_multi_document_filtering(tmp_path: Path) -> None:
    """Metadata filters must restrict retrieval to a single doc, doc subset, or filename."""
    settings, _, embed_svc, vectorstore, doc_ids = _setup_indexed_corpus(tmp_path)
    try:
        retrieval = SemanticRetrievalService(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )

        # 1. Single document_id filter (restrict to devops.txt even when asking about vacation)
        single_doc = retrieval.search(
            "vacation policy",
            document_ids=[doc_ids["devops.txt"]],
        )
        assert single_doc.retrieval_count == 1
        assert single_doc.chunks[0].source_filename == "devops.txt"
        assert single_doc.applied_filters == {"parent_document_id": doc_ids["devops.txt"]}

        # 2. Multiple document_ids filter
        multi_doc = retrieval.search(
            "postgres migration and kubernetes deployment",
            document_ids=[doc_ids["devops.txt"], doc_ids["database.txt"]],
        )
        assert multi_doc.retrieval_count == 2
        assert {c.source_filename for c in multi_doc.chunks} == {"devops.txt", "database.txt"}

        # 3. Source filename filter
        by_filename = retrieval.search(
            "SQL database schema",
            source_filenames=["database.txt"],
        )
        assert by_filename.retrieval_count == 1
        assert by_filename.chunks[0].source_filename == "database.txt"
    finally:
        vectorstore.close()


def test_relevance_threshold_filtering(tmp_path: Path) -> None:
    """max_distance cutoff must exclude distant candidates and re-rank remaining hits."""
    settings, _, embed_svc, vectorstore, doc_ids = _setup_indexed_corpus(tmp_path)
    try:
        retrieval = SemanticRetrievalService(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )

        # Exact topic match has cosine distance ~0.0, while orthogonal topics have distance ~1.0.
        unfiltered = retrieval.search("postgres sql migration", top_k=5)
        assert unfiltered.total_candidates == 5
        assert unfiltered.retrieval_count == 5

        strict = retrieval.search("postgres sql migration", top_k=5, max_distance=0.2)
        assert strict.total_candidates == 5
        assert strict.retrieval_count == 1
        assert strict.chunks[0].rank == 1
        assert strict.chunks[0].distance <= 0.2
        assert strict.chunks[0].source_filename == "database.txt"

        # Querying orthogonal topic with tight threshold returns 0 results cleanly
        none_left = retrieval.search(
            "kubernetes container deployment",
            top_k=5,
            document_ids=[doc_ids["database.txt"]],
            max_distance=0.1,
        )
        assert none_left.total_candidates == 1
        assert none_left.retrieval_count == 0
        assert none_left.chunks == []
        assert none_left.message is not None
    finally:
        vectorstore.close()


# ---------------------------------------------------------------------------
# Empty queries, no matches, invalid filters, missing DB/collection, & errors
# ---------------------------------------------------------------------------


def test_empty_and_whitespace_queries_rejected(tmp_path: Path) -> None:
    """Empty and whitespace-only queries must raise EmptyQueryError before embedding/search."""
    settings, mock_client, embed_svc, vectorstore, _ = _setup_indexed_corpus(tmp_path)
    try:
        retrieval = SemanticRetrievalService(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )

        with pytest.raises(EmptyQueryError, match="non-empty string"):
            retrieval.search("")

        with pytest.raises(EmptyQueryError, match="non-empty string"):
            retrieval.retrieve(RetrievalRequest(query="   \n\t  "))

        assert mock_client.query_calls == []
    finally:
        vectorstore.close()


def test_no_matching_documents_in_empty_collection_or_unmatched_filter(
    tmp_path: Path,
) -> None:
    """Empty collections and non-matching filters must return an empty RetrievalResponse cleanly."""
    settings, _, embed_svc, vectorstore, _ = _setup_indexed_corpus(tmp_path)
    try:
        # Empty collection
        vectorstore.ensure_ready(collection_name="empty_col")
        retrieval = SemanticRetrievalService(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )
        empty_res = retrieval.search("anything", collection_name="empty_col")
        assert empty_res.retrieval_count == 0
        assert empty_res.total_candidates == 0
        assert empty_res.chunks == []
        assert empty_res.message is not None

        # Non-matching filter on populated collection
        unmatched = retrieval.search(
            "vacation policy",
            document_ids=["nonexistent-doc-id"],
        )
        assert unmatched.retrieval_count == 0
        assert unmatched.chunks == []
        assert unmatched.message is not None
    finally:
        vectorstore.close()


@pytest.mark.parametrize(
    "bad_filter",
    [
        {},
        {"$where": "true"},
        {"parent_document_id": {"$ne": "x"}},
        {"document_ids": []},
        {"source_filenames": ["   "]},
        {"extra_metadata": {"$gt": 1}},
    ],
)
def test_invalid_metadata_filters_rejected(tmp_path: Path, bad_filter: dict[str, Any]) -> None:
    """Malformed, empty, or operator-injected filters must raise InvalidMetadataFilterError."""
    settings, _, embed_svc, vectorstore, _ = _setup_indexed_corpus(tmp_path)
    try:
        retrieval = SemanticRetrievalService(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )
        with pytest.raises(InvalidMetadataFilterError):
            retrieval.search("vacation", filters=bad_filter)
    finally:
        vectorstore.close()


def test_invalid_retrieval_config_rejected(tmp_path: Path) -> None:
    """Invalid top_k, negative max_distance, and conflicting filter arguments must fail."""
    settings, _, embed_svc, vectorstore, _ = _setup_indexed_corpus(tmp_path)
    try:
        retrieval = SemanticRetrievalService(
            embedding_service=embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )
        with pytest.raises(InvalidRetrievalConfigError):
            retrieval.search("vacation", top_k=0)
        with pytest.raises(InvalidRetrievalConfigError):
            retrieval.search("vacation", max_distance=-0.1)
        with pytest.raises(InvalidRetrievalConfigError):
            retrieval.search(
                "vacation",
                document_ids=["d1"],
                filters=RetrievalFilters(source_filenames=["a.txt"]),
            )
    finally:
        vectorstore.close()


def test_missing_collection_and_missing_database_raise_explicit_errors(
    tmp_path: Path,
) -> None:
    """Retrieval must fail explicitly when the vector DB or target collection does not exist."""
    # Case 1: Missing database directory (must NOT create a blank database directory!)
    missing_dir = tmp_path / "never_created_db"
    missing_settings = Settings(
        _env_file=None,
        gemini_api_key="AIzaSyRetrievalUnitTestKey123456789",
        chroma_persist_directory=missing_dir,
        chroma_collection_name="knowledge_base",
    )
    embed_svc = GeminiEmbeddingService(
        settings=missing_settings,
        embeddings_client=_TopicSemanticMockEmbeddings(dimension=4),
    )
    missing_vs = ChromaVectorStoreService.from_settings(missing_settings)
    retrieval_no_db = SemanticRetrievalService(
        embedding_service=embed_svc,
        vectorstore_service=missing_vs,
        settings=missing_settings,
    )
    with pytest.raises(MissingVectorDatabaseError, match="vector database not found"):
        retrieval_no_db.search("vacation policy")
    assert not missing_dir.exists()

    # Case 2: Database exists, but target collection does not exist
    settings, _, embed_svc2, vectorstore, _ = _setup_indexed_corpus(tmp_path)
    try:
        retrieval_no_col = SemanticRetrievalService(
            embedding_service=embed_svc2,
            vectorstore_service=vectorstore,
            settings=settings,
        )
        with pytest.raises(RetrievalCollectionNotFoundError, match="does not exist"):
            retrieval_no_col.search("vacation", collection_name="missing_collection")
    finally:
        vectorstore.close()


def test_embedding_dimension_mismatch_detected(tmp_path: Path) -> None:
    """Query vectors whose dimension differs from stored vectors must fail explicitly."""
    settings, _, _, vectorstore, _ = _setup_indexed_corpus(tmp_path, dimension=4)
    try:
        wrong_dim_embedder = GeminiEmbeddingService(
            settings=settings,
            embeddings_client=_TopicSemanticMockEmbeddings(dimension=8),
        )
        retrieval = SemanticRetrievalService(
            embedding_service=wrong_dim_embedder,
            vectorstore_service=vectorstore,
            settings=settings,
        )
        with pytest.raises(RetrievalDimensionMismatchError, match="dimension \\(8\\) does not match"):
            retrieval.search("vacation policy")
    finally:
        vectorstore.close()


def test_upstream_embedding_failure_surfaces_as_query_embedding_failure(
    tmp_path: Path,
) -> None:
    """Embedding API failures (auth/rate-limit/timeout) must surface cleanly via QueryEmbeddingFailureError."""

    class _FailingEmbedder(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            cause = ClientError(
                401,
                {"error": {"code": 401, "message": "Invalid key", "status": "UNAUTHENTICATED"}},
            )
            raise GoogleGenerativeAIError("Error embedding content (UNAUTHENTICATED)") from cause

    settings, _, _, vectorstore, _ = _setup_indexed_corpus(tmp_path, dimension=4)
    try:
        failing_embed_svc = GeminiEmbeddingService(
            settings=settings,
            embeddings_client=_FailingEmbedder(),
        )
        retrieval = SemanticRetrievalService(
            embedding_service=failing_embed_svc,
            vectorstore_service=vectorstore,
            settings=settings,
        )
        with pytest.raises(QueryEmbeddingFailureError, match="Failed to generate query embedding"):
            retrieval.search("vacation policy")
    finally:
        vectorstore.close()
