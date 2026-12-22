r"""Optional live Google Gemini + ChromaDB semantic retrieval integration test.

Run explicitly when a valid GEMINI_API_KEY is available:
    $env:RUN_LIVE_GEMINI_TESTS="1"
    .\.venv\Scripts\python.exe -m pytest tests_integration
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.chunking import TextChunkerService
from app.core.config import load_settings
from app.embeddings import GeminiEmbeddingService
from app.retrieval import SemanticRetrievalService
from app.vectorstore import ChromaVectorStoreService


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_GEMINI_TESTS") != "1",
    reason="Live Gemini retrieval tests run only when RUN_LIVE_GEMINI_TESTS=1 is set.",
)
def test_live_gemini_end_to_end_retrieval(tmp_path: Path) -> None:
    """Verify end-to-end indexing and retrieval using live Gemini embeddings."""
    settings = load_settings(strict=True)
    embed_service = GeminiEmbeddingService.from_settings(settings)
    vectorstore = ChromaVectorStoreService.from_settings(
        settings,
        persist_directory=tmp_path / "live_chroma",
        collection_name="live_retrieval_test",
    )

    try:
        docs = [
            Document(
                page_content="Employees receive 20 days of paid annual vacation leave.",
                metadata={
                    "document_id": "hr-doc",
                    "source_filename": "hr.txt",
                    "page": 0,
                    "page_number": 1,
                },
            ),
            Document(
                page_content="Kubernetes deployments use horizontal pod autoscalers.",
                metadata={
                    "document_id": "ops-doc",
                    "source_filename": "ops.txt",
                    "page": 0,
                    "page_number": 1,
                },
            ),
        ]
        chunks = TextChunkerService.from_settings(settings).split_documents(docs)
        vectorstore.index_chunks(chunks, embed_service)

        retrieval = SemanticRetrievalService.from_services(
            embedding_service=embed_service,
            vectorstore_service=vectorstore,
            settings=settings,
            collection_name="live_retrieval_test",
        )
        res = retrieval.search("How many vacation days do employees get?", top_k=2)
        assert res.retrieval_count == 2
        assert res.chunks[0].source_filename == "hr.txt"
    finally:
        vectorstore.close()
