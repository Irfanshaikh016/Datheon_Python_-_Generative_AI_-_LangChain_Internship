"""Configuration management, validation, and secret protection tests."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from app.core.config import (
    ConfigurationError,
    Environment,
    Settings,
    load_settings,
)
from app.core.logging import REDACTED, SecretRedactingFilter, configure_logging


def test_default_settings_without_env_file() -> None:
    """Settings should initialize with sensible defaults when no .env file is used."""
    settings = load_settings(env_file=None)
    assert settings.app_name == "RAG Document QA API"
    assert settings.app_version == "0.1.0"
    assert settings.environment == Environment.DEVELOPMENT
    assert settings.is_gemini_configured is False
    assert settings.strict_config_validation is False


def test_load_settings_from_dotenv_file(tmp_path: Path) -> None:
    """Settings should load values from a .env file via python-dotenv and Pydantic."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=Custom RAG Service",
                "APP_VERSION=1.2.3",
                "ENVIRONMENT=staging",
                "LOG_LEVEL=debug",
                "PORT=9000",
                "GEMINI_API_KEY=AIzaSyFakeTestKey1234567890abcdef",
                "CHROMA_COLLECTION_NAME=test_docs",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file)
    assert settings.app_name == "Custom RAG Service"
    assert settings.app_version == "1.2.3"
    assert settings.environment == Environment.STAGING
    assert settings.log_level == "DEBUG"
    assert settings.port == 9000
    assert settings.chroma_collection_name == "test_docs"
    assert settings.is_gemini_configured is True
    assert settings.require_gemini_api_key() == "AIzaSyFakeTestKey1234567890abcdef"


def test_process_env_takes_precedence_over_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit process environment variables must not be overridden by .env."""
    env_file = tmp_path / ".env"
    env_file.write_text("APP_NAME=FromDotEnv\nPORT=8001\n", encoding="utf-8")
    monkeypatch.setenv("APP_NAME", "FromProcessEnv")

    settings = load_settings(env_file=env_file)
    assert settings.app_name == "FromProcessEnv"
    assert settings.port == 8001


@pytest.mark.parametrize(
    "raw_key",
    [None, "", "   ", "your_gemini_api_key_here", "CHANGEME", "placeholder"],
)
def test_missing_or_placeholder_api_key_scenarios(
    raw_key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing, blank, or placeholder API keys must be rejected cleanly."""
    if raw_key is not None:
        monkeypatch.setenv("GEMINI_API_KEY", raw_key)

    settings = load_settings(env_file=None)
    assert settings.is_gemini_configured is False

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is missing"):
        settings.require_gemini_api_key()

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is missing"):
        load_settings(env_file=None, strict=True)


def test_strict_config_validation_env_var_fails_when_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STRICT_CONFIG_VALIDATION=true must fail fast when GEMINI_API_KEY is unset."""
    monkeypatch.setenv("STRICT_CONFIG_VALIDATION", "true")
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is missing"):
        load_settings(env_file=None)


@pytest.mark.parametrize(
    ("env_var", "bad_value"),
    [
        ("LOG_LEVEL", "TRACE"),
        ("PORT", "70000"),
        ("CHROMA_COLLECTION_NAME", "a"),
        ("CHROMA_COLLECTION_NAME", "invalid collection!"),
        ("CHROMA_PERSIST_DIRECTORY", "   "),
        ("CHUNK_SIZE", "0"),
        ("CHUNK_OVERLAP", "-1"),
        ("EMBEDDING_OUTPUT_DIMENSIONALITY", "64"),
        ("EMBEDDING_OUTPUT_DIMENSIONALITY", "4096"),
        ("EMBEDDING_BATCH_SIZE", "0"),
        ("EMBEDDING_BATCH_SIZE", "101"),
        ("EMBEDDING_REQUEST_TIMEOUT_SECONDS", "0"),
        ("CHROMA_INSERT_BATCH_SIZE", "0"),
        ("CHROMA_DISTANCE_METRIC", "manhattan"),
        ("RETRIEVAL_TOP_K", "0"),
        ("RETRIEVAL_TOP_K", "101"),
        ("RETRIEVAL_MAX_DISTANCE", "-0.5"),
        ("RAG_TEMPERATURE", "2.5"),
        ("RAG_MAX_OUTPUT_TOKENS", "16"),
        ("RAG_MAX_CONTEXT_CHARS", "50"),
    ],
)
def test_invalid_configuration_values_raise_configuration_error(
    env_var: str, bad_value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid configuration values should raise an explicit ConfigurationError."""
    monkeypatch.setenv(env_var, bad_value)
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings(env_file=None)


def test_chunk_overlap_must_be_less_than_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Central settings must reject chunk_overlap >= chunk_size."""
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "500")
    with pytest.raises(ConfigurationError, match="CHUNK_OVERLAP"):
        load_settings(env_file=None)


def test_secrets_never_exposed_in_settings_representations() -> None:
    """Plaintext API keys must never appear in repr, str, or safe_summary."""
    secret = "AIzaSySuperSecretUnitTestKey987654321"
    settings = Settings(_env_file=None, gemini_api_key=secret)

    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert secret not in str(settings.safe_summary())
    assert settings.safe_summary()["gemini_api_key_configured"] is True
    assert settings.require_gemini_api_key() == secret


def test_logging_redacts_secrets_and_api_key_patterns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Configured logger and SecretRedactingFilter must scrub secrets from logs."""
    secret = "AIzaSySecretLogLeakTestKey1234567890"
    custom_secret = "custom-super-secret-value"
    logger = configure_logging(level="INFO", secrets=[secret, custom_secret])

    # Ensure caplog's handler also gets the SecretRedactingFilter just like root handlers.
    redacting_filter = SecretRedactingFilter([secret, custom_secret])
    caplog.handler.addFilter(redacting_filter)

    with caplog.at_level(logging.INFO, logger=logger.name):
        logger.info("Using key %s and %s", secret, custom_secret)
        logger.warning("Header Authorization=Bearer my-bearer-token-abc123")
        logger.error("GEMINI_API_KEY=another-leaked-key")

    log_output = caplog.text
    assert secret not in log_output
    assert custom_secret not in log_output
    assert "my-bearer-token-abc123" not in log_output
    assert "another-leaked-key" not in log_output
    assert REDACTED in log_output
