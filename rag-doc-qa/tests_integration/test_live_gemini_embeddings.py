r"""Optional live Google Gemini embedding integration tests.

Run explicitly when a valid GEMINI_API_KEY is available:
    $env:RUN_LIVE_GEMINI_TESTS="1"
    .\.venv\Scripts\python.exe -m pytest tests_integration
"""

from __future__ import annotations

import os

import pytest
from langchain_core.documents import Document

from app.core.config import load_settings
from app.embeddings import GeminiEmbeddingService


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_GEMINI_TESTS") != "1",
    reason="Live Gemini API tests run only when RUN_LIVE_GEMINI_TESTS=1 is set.",
)
def test_live_gemini_embedding_001_query_and_document() -> None:
    """Verify real gemini-embedding-001 API calls when explicitly enabled."""
    settings = load_settings(strict=True)
    service = GeminiEmbeddingService.from_settings(settings)

    doc_result = service.embed_chunks(
        [
            Document(
                page_content="FastAPI and ChromaDB power this RAG pipeline.",
                metadata={"chunk_id": "live-test:c0", "parent_document_id": "live-test"},
            )
        ]
    )
    query_result = service.embed_query("What framework powers the RAG pipeline?")

    assert doc_result.dimension == query_result.dimension
    assert doc_result.dimension > 0
    assert doc_result.records[0].chunk_id == "live-test:c0"
