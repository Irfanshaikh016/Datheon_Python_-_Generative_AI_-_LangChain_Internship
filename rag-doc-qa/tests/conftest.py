"""Shared pytest fixtures for isolated configuration and API tests."""

from __future__ import annotations

import pytest

from app.core.config import clear_settings_cache


@pytest.fixture(autouse=True)
def _clean_env_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure environment variables and cached settings are isolated per test."""
    clear_settings_cache()
    for var in (
        "APP_NAME",
        "APP_VERSION",
        "APP_DESCRIPTION",
        "ENVIRONMENT",
        "DEBUG",
        "LOG_LEVEL",
        "HOST",
        "PORT",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_EMBEDDING_MODEL",
        "EMBEDDING_OUTPUT_DIMENSIONALITY",
        "EMBEDDING_BATCH_SIZE",
        "EMBEDDING_REQUEST_TIMEOUT_SECONDS",
        "EMBEDDING_MAX_RETRIES",
        "CHROMA_PERSIST_DIRECTORY",
        "CHROMA_COLLECTION_NAME",
        "CHROMA_INSERT_BATCH_SIZE",
        "CHROMA_DISTANCE_METRIC",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "RETRIEVAL_TOP_K",
        "RETRIEVAL_MAX_DISTANCE",
        "RAG_TEMPERATURE",
        "RAG_MAX_OUTPUT_TOKENS",
        "RAG_REQUEST_TIMEOUT_SECONDS",
        "RAG_MAX_RETRIES",
        "RAG_MAX_CONTEXT_CHARS",
        "STRICT_CONFIG_VALIDATION",
    ):
        monkeypatch.delenv(var, raising=False)
    yield
    clear_settings_cache()
