r"""Optional live Google Gemini end-to-end RAG QA integration test.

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
from app.rag import RAGService
from app.retrieval import SemanticRetrievalService
from app.vectorstore import ChromaVectorStoreService


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_GEMINI_TESTS") != "1",
    reason="Live Gemini RAG tests run only when RUN_LIVE_GEMINI_TESTS=1 is set.",
)
def test_live_gemini_end_to_end_rag_qa(tmp_path: Path) -> None:
    """Verify full RAG pipeline end-to-end against live Gemini APIs."""
    settings = load_settings(strict=True)
    embed_service = GeminiEmbeddingService.from_settings(settings)
    vectorstore = ChromaVectorStoreService.from_settings(
        settings,
        persist_directory=tmp_path / "live_rag_chroma",
        collection_name="live_rag_test",
    )

    try:
        docs = [
            Document(
                page_content="Acme Corp offers 22 paid vacation days per calendar year.",
                metadata={
                    "document_id": "hr-policy",
                    "source_filename": "hr_policy.txt",
                    "resolved_filename": "hr_policy.txt",
                    "page": 0,
                    "page_number": 1,
                    "total_pages": 1,
                },
            )
        ]
        chunks = TextChunkerService.from_settings(settings).split_documents(docs)
        vectorstore.index_chunks(chunks, embed_service)

        retrieval = SemanticRetrievalService.from_services(
            embedding_service=embed_service,
            vectorstore_service=vectorstore,
            settings=settings,
            collection_name="live_rag_test",
        )
        rag = RAGService(retrieval_service=retrieval, settings=settings)

        res = rag.ask("How many paid vacation days does Acme Corp offer?")
        assert res.insufficient_evidence is False
        assert "22" in res.answer
        assert len(res.citations) >= 1
        assert res.citations[0].source_filename == "hr_policy.txt"
    finally:
        vectorstore.close()
