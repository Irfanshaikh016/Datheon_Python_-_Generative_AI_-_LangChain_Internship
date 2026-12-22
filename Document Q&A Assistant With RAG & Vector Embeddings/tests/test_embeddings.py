"""Deterministic unit tests for Phase 4 Gemini embedding generation service."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from google.genai.errors import ClientError, ServerError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai._common import GoogleGenerativeAIError

from app.chunking import TextChunkerService
from app.core.config import Settings
from app.core.logging import SecretRedactingFilter
from app.embeddings import (
    EmbeddingAuthenticationError,
    EmbeddingConfigurationError,
    EmbeddingRateLimitError,
    EmbeddingServerError,
    EmbeddingTimeoutError,
    EmptyEmbeddingInputError,
    GeminiEmbeddingService,
    InvalidEmbeddingResponseError,
)
from app.schemas.embedding import (
    DocumentEmbeddingResult,
    EmbeddingConfig,
    EmbeddingTaskType,
    QueryEmbeddingResult,
)


class MockEmbeddingsClient(Embeddings):
    """Deterministic LangChain Embeddings mock supporting call recording and scripted errors."""

    def __init__(
        self,
        *,
        doc_handler: Callable[[list[str], int], list[list[float]]] | None = None,
        query_handler: Callable[[str, int], list[float]] | None = None,
        dimension: int = 8,
    ) -> None:
        self.doc_handler = doc_handler
        self.query_handler = query_handler
        self.dimension = dimension
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        call_idx = len(self.doc_calls)
        self.doc_calls.append(list(texts))
        if self.doc_handler is not None:
            return self.doc_handler(texts, call_idx)
        return [
            [float(i + 1) / 10.0 + (idx * 0.01) for i in range(self.dimension)]
            for idx, _ in enumerate(texts)
        ]

    def embed_query(self, text: str) -> list[float]:
        call_idx = len(self.query_calls)
        self.query_calls.append(text)
        if self.query_handler is not None:
            return self.query_handler(text, call_idx)
        return [0.25 + (i * 0.01) for i in range(self.dimension)]


def _make_settings(api_key: str | None = "AIzaSyMockUnitTestKey1234567890") -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key=api_key,
        gemini_embedding_model="gemini-embedding-001",
        embedding_max_retries=2,
    )


# ---------------------------------------------------------------------------
# Valid document & query embeddings + batching + chunk mapping
# ---------------------------------------------------------------------------


def test_valid_document_embeddings_and_chunk_mapping() -> None:
    """embed_chunks should return structured records preserving chunk IDs and metadata."""
    chunker = TextChunkerService(chunk_size=120, chunk_overlap=20)
    raw_doc = Document(
        page_content="First paragraph about vector retrieval. " * 6,
        metadata={
            "document_id": "doc-101",
            "source_filename": "rag_guide.pdf",
            "page": 2,
            "page_number": 3,
            "total_pages": 5,
            "citation_label": "rag_guide.pdf (page 3 of 5)",
        },
    )
    chunks = chunker.split_document(raw_doc)
    assert len(chunks) >= 2

    mock_client = MockEmbeddingsClient(dimension=16)
    service = GeminiEmbeddingService(
        settings=_make_settings(),
        embeddings_client=mock_client,
    )

    result = service.embed_chunks(chunks)

    assert isinstance(result, DocumentEmbeddingResult)
    assert result.model == "gemini-embedding-001"
    assert result.task_type == EmbeddingTaskType.RETRIEVAL_DOCUMENT
    assert result.dimension == 16
    assert result.total_chunks == len(chunks)
    assert result.batch_count == 1
    assert len(result.records) == len(chunks)

    for chunk, record in zip(chunks, result.records):
        assert record.chunk_id == chunk.metadata["chunk_id"]
        assert record.parent_document_id == "doc-101"
        assert record.dimension == 16
        assert len(record.embedding) == 16
        assert record.text_char_count == len(chunk.page_content)
        assert record.metadata["source_filename"] == "rag_guide.pdf"
        assert record.metadata["page"] == 2
        assert record.metadata["page_number"] == 3
        assert record.metadata["citation_label"] == "rag_guide.pdf (page 3 of 5)"


def test_query_embedding_generation() -> None:
    """embed_query should return a validated QueryEmbeddingResult."""
    mock_client = MockEmbeddingsClient(dimension=12)
    service = GeminiEmbeddingService(
        settings=_make_settings(),
        embeddings_client=mock_client,
    )

    result = service.embed_query("How does chunk overlap affect retrieval?")

    assert isinstance(result, QueryEmbeddingResult)
    assert result.model == "gemini-embedding-001"
    assert result.task_type == EmbeddingTaskType.RETRIEVAL_QUERY
    assert result.dimension == 12
    assert len(result.embedding) == 12
    assert result.query_char_count == len("How does chunk overlap affect retrieval?")
    assert mock_client.query_calls == ["How does chunk overlap affect retrieval?"]


def test_batch_embedding_generation_splits_by_configured_batch_size() -> None:
    """embed_chunks must partition chunks into batches of configured batch_size."""
    chunks = [
        Document(
            page_content=f"Chunk payload number {i}",
            metadata={"chunk_id": f"doc1:c{i}", "parent_document_id": "doc1"},
        )
        for i in range(5)
    ]

    mock_client = MockEmbeddingsClient(dimension=4)
    config = EmbeddingConfig(model_name="gemini-embedding-001", batch_size=2)
    service = GeminiEmbeddingService(
        settings=_make_settings(),
        config=config,
        embeddings_client=mock_client,
    )

    result = service.embed_chunks(chunks)

    assert [len(batch) for batch in mock_client.doc_calls] == [2, 2, 1]
    assert result.batch_count == 3
    assert result.total_chunks == 5
    assert [r.chunk_id for r in result.records] == [f"doc1:c{i}" for i in range(5)]


# ---------------------------------------------------------------------------
# Empty input & credential configuration failures
# ---------------------------------------------------------------------------


def test_empty_inputs_rejected() -> None:
    """Empty chunk lists, empty chunk text, empty queries, and duplicate chunk IDs fail."""
    service = GeminiEmbeddingService(
        settings=_make_settings(),
        embeddings_client=MockEmbeddingsClient(),
    )

    with pytest.raises(EmptyEmbeddingInputError, match="At least one Document chunk"):
        service.embed_chunks([])

    with pytest.raises(EmptyEmbeddingInputError, match="empty or whitespace-only"):
        service.embed_chunks([Document(page_content="   \n\t ", metadata={"chunk_id": "c0"})])

    with pytest.raises(EmptyEmbeddingInputError, match="Duplicate chunk_id"):
        service.embed_chunks(
            [
                Document(page_content="Alpha", metadata={"chunk_id": "dup-1"}),
                Document(page_content="Beta", metadata={"chunk_id": "dup-1"}),
            ]
        )

    for bad_query in ("", "   \n  "):
        with pytest.raises(EmptyEmbeddingInputError, match="non-empty string"):
            service.embed_query(bad_query)


def test_missing_api_key_raises_configuration_error() -> None:
    """Initializing GeminiEmbeddingService without an API key must fail explicitly."""
    settings = _make_settings(api_key=None)
    with pytest.raises(EmbeddingConfigurationError, match="GEMINI_API_KEY is missing"):
        GeminiEmbeddingService(settings=settings)


def test_real_client_initializes_with_configured_key_without_leaking() -> None:
    """Real GoogleGenerativeAIEmbeddings client initializes cleanly with SecretStr key."""
    secret = "AIzaSyConfigCheckOnlyNoNetwork1234567"
    service = GeminiEmbeddingService(settings=_make_settings(api_key=secret))
    assert service.config.model_name == "gemini-embedding-001"
    assert secret not in repr(service.client)


# ---------------------------------------------------------------------------
# Invalid API responses & dimension consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_response",
    [
        None,
        [],
        [[0.1, 0.2]],  # count mismatch for 2 chunks
        [[0.1, 0.2], []],  # empty vector
        [[0.1, float("nan")], [0.3, 0.4]],  # NaN value
        [[0.1, float("inf")], [0.3, 0.4]],  # Inf value
        [[0.1, True], [0.3, 0.4]],  # bool disguised as int
        [["not-a-float", 0.2], [0.3, 0.4]],  # string element
    ],
)
def test_invalid_api_responses_rejected(bad_response: Any) -> None:
    """Malformed, NaN/Inf, empty, or count-mismatched embedding responses must fail."""
    chunks = [
        Document(page_content="First chunk", metadata={"chunk_id": "c0"}),
        Document(page_content="Second chunk", metadata={"chunk_id": "c1"}),
    ]
    mock_client = MockEmbeddingsClient(doc_handler=lambda _texts, _idx: bad_response)
    service = GeminiEmbeddingService(
        settings=_make_settings(),
        embeddings_client=mock_client,
    )

    with pytest.raises(InvalidEmbeddingResponseError):
        service.embed_chunks(chunks)


def test_embedding_dimension_consistency_enforced() -> None:
    """Inconsistent vector lengths within/across batches or vs config must fail."""
    chunks = [
        Document(page_content="Chunk A", metadata={"chunk_id": "c0"}),
        Document(page_content="Chunk B", metadata={"chunk_id": "c1"}),
    ]

    # Case 1: Mismatch within same batch
    inconsistent_client = MockEmbeddingsClient(
        doc_handler=lambda _t, _i: [[0.1, 0.2, 0.3], [0.4, 0.5]]
    )
    service = GeminiEmbeddingService(
        settings=_make_settings(),
        embeddings_client=inconsistent_client,
    )
    with pytest.raises(InvalidEmbeddingResponseError, match="Dimension mismatch"):
        service.embed_chunks(chunks)

    # Case 2: Mismatch across separate batches
    cross_batch_client = MockEmbeddingsClient(
        doc_handler=lambda _t, call_idx: [[0.1, 0.2, 0.3]] if call_idx == 0 else [[0.4, 0.5]]
    )
    batch_service = GeminiEmbeddingService(
        settings=_make_settings(),
        config=EmbeddingConfig(batch_size=1),
        embeddings_client=cross_batch_client,
    )
    with pytest.raises(InvalidEmbeddingResponseError, match="Dimension mismatch"):
        batch_service.embed_chunks(chunks)

    # Case 3: Mismatch against configured output_dimensionality
    dim_client = MockEmbeddingsClient(dimension=8)
    strict_dim_service = GeminiEmbeddingService(
        settings=_make_settings(),
        config=EmbeddingConfig(output_dimensionality=768),
        embeddings_client=dim_client,
    )
    with pytest.raises(InvalidEmbeddingResponseError, match="expected 768, got 8"):
        strict_dim_service.embed_query("dimension check")


# ---------------------------------------------------------------------------
# API auth failures, rate limits, timeouts, server errors, & safe logging
# ---------------------------------------------------------------------------


def test_api_authentication_failure_fails_fast_without_retrying() -> None:
    """401/403 ClientError wrapped by LangChain must raise EmbeddingAuthenticationError with 1 attempt."""

    def _auth_fail(_text: str, _idx: int) -> list[float]:
        cause = ClientError(
            401,
            {"error": {"code": 401, "message": "API key not valid", "status": "UNAUTHENTICATED"}},
        )
        raise GoogleGenerativeAIError("Error embedding content (UNAUTHENTICATED)") from cause

    mock_client = MockEmbeddingsClient(query_handler=_auth_fail)
    sleep_calls: list[float] = []
    service = GeminiEmbeddingService(
        settings=_make_settings(),
        config=EmbeddingConfig(max_retries=2, retry_base_delay_seconds=0.1),
        embeddings_client=mock_client,
        sleep_fn=sleep_calls.append,
    )

    with pytest.raises(EmbeddingAuthenticationError, match="authentication failed"):
        service.embed_query("auth failure test")

    assert len(mock_client.query_calls) == 1
    assert sleep_calls == []


def test_rate_limiting_retries_then_succeeds_or_raises() -> None:
    """429 RESOURCE_EXHAUSTED should retry with backoff and raise EmbeddingRateLimitError if exhausted."""

    def _transient_rate_limit(texts: list[str], call_idx: int) -> list[list[float]]:
        if call_idx < 2:
            cause = ClientError(
                429,
                {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
            )
            raise GoogleGenerativeAIError("Error embedding content (RESOURCE_EXHAUSTED)") from cause
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    sleep_calls: list[float] = []
    client_ok = MockEmbeddingsClient(doc_handler=_transient_rate_limit)
    service = GeminiEmbeddingService(
        settings=_make_settings(),
        config=EmbeddingConfig(max_retries=2, retry_base_delay_seconds=0.25),
        embeddings_client=client_ok,
        sleep_fn=sleep_calls.append,
    )

    result = service.embed_chunks([Document(page_content="Retry me", metadata={"chunk_id": "c0"})])
    assert result.total_chunks == 1
    assert len(client_ok.doc_calls) == 3
    assert sleep_calls == [0.25, 0.5]

    # Exhausted rate limit
    def _always_429(_text: str, _idx: int) -> list[float]:
        cause = ClientError(
            429,
            {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )
        raise GoogleGenerativeAIError("429 RESOURCE_EXHAUSTED") from cause

    client_fail = MockEmbeddingsClient(query_handler=_always_429)
    service_fail = GeminiEmbeddingService(
        settings=_make_settings(),
        config=EmbeddingConfig(max_retries=1, retry_base_delay_seconds=0.1),
        embeddings_client=client_fail,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(EmbeddingRateLimitError, match="rate limit"):
        service_fail.embed_query("rate limited query")
    assert len(client_fail.query_calls) == 2


def test_network_timeout_and_server_error_handling() -> None:
    """Timeouts and 5xx ServerErrors must retry and surface typed exceptions if persistent."""

    def _timeout(_text: str, _idx: int) -> list[float]:
        cause = httpx.ReadTimeout("timed out")
        raise GoogleGenerativeAIError("Error embedding content: timed out") from cause

    timeout_client = MockEmbeddingsClient(query_handler=_timeout)
    timeout_service = GeminiEmbeddingService(
        settings=_make_settings(),
        config=EmbeddingConfig(max_retries=1, retry_base_delay_seconds=0.05),
        embeddings_client=timeout_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(EmbeddingTimeoutError, match="timed out"):
        timeout_service.embed_query("timeout query")
    assert len(timeout_client.query_calls) == 2

    def _server_503(_texts: list[str], _idx: int) -> list[list[float]]:
        cause = ServerError(
            503,
            {"error": {"code": 503, "message": "Service unavailable", "status": "UNAVAILABLE"}},
        )
        raise GoogleGenerativeAIError("Server unavailable") from cause

    server_client = MockEmbeddingsClient(doc_handler=_server_503)
    server_service = GeminiEmbeddingService(
        settings=_make_settings(),
        config=EmbeddingConfig(max_retries=1, retry_base_delay_seconds=0.05),
        embeddings_client=server_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(EmbeddingServerError, match="server error"):
        server_service.embed_chunks([Document(page_content="Server test", metadata={"chunk_id": "c0"})])
    assert len(server_client.doc_calls) == 2


def test_logs_never_expose_credentials_or_document_contents(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Embedding logs must record only safe operational metrics, never secrets or raw text."""
    secret = "AIzaSyEmbeddingLogSecretMustNotAppear123"
    sensitive_chunk_text = "CONFIDENTIAL_PAYROLL_SSN_123_45_6789"
    sensitive_query = "SECRET_ACQUISITION_TARGET_CODENAME"

    service = GeminiEmbeddingService(
        settings=_make_settings(api_key=secret),
        embeddings_client=MockEmbeddingsClient(dimension=8),
    )

    caplog.handler.addFilter(SecretRedactingFilter([secret]))
    with caplog.at_level(logging.INFO):
        service.embed_chunks(
            [Document(page_content=sensitive_chunk_text, metadata={"chunk_id": "c0"})]
        )
        service.embed_query(sensitive_query)

    assert secret not in caplog.text
    assert sensitive_chunk_text not in caplog.text
    assert sensitive_query not in caplog.text
