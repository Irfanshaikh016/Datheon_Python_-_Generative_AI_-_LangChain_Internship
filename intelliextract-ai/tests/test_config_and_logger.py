"""Unit tests for configuration management and structured sensitive-data logging."""

import io
import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import ConfigurationError, Settings
from app.utils.logger import get_logger, log_event, redact_text, sanitize_context


def test_settings_load_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=AIzaSyTestKey12345678901234567890",
                "GEMINI_MODEL=gemini-2.5-pro",
                "GEMINI_TEMPERATURE=0.2",
                "GEMINI_TIMEOUT_SECONDS=45",
                "GEMINI_MAX_RETRIES=4",
                "LOG_LEVEL=debug",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)
    assert settings.has_valid_gemini_api_key() is True
    assert settings.get_gemini_api_key() == "AIzaSyTestKey12345678901234567890"
    assert settings.gemini_model == "gemini-2.5-pro"
    assert settings.gemini_temperature == 0.2
    assert settings.gemini_timeout_seconds == 45
    assert settings.gemini_max_retries == 4
    assert settings.log_level == "DEBUG"
    # SecretStr must never reveal the raw key in repr()
    assert "AIzaSyTestKey" not in repr(settings)


@pytest.mark.parametrize("raw_key", [None, "", "your_gemini_api_key_here", "   "])
def test_missing_or_placeholder_api_key_raises_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_key: str | None
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("" if raw_key is None else f"GEMINI_API_KEY={raw_key}\n", encoding="utf-8")

    settings = Settings(_env_file=empty_env)
    assert settings.has_valid_gemini_api_key() is False
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        settings.get_gemini_api_key()


@pytest.mark.parametrize(
    "overrides",
    [
        {"gemini_temperature": -0.1},
        {"gemini_temperature": 2.5},
        {"gemini_timeout_seconds": 0},
        {"gemini_max_retries": 15},
        {"gemini_model": "   "},
        {"log_level": "TRACE"},
    ],
)
def test_invalid_settings_values_raise_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(ValidationError):
        Settings(_env_file=empty_env, **overrides)


def test_structured_logger_and_sensitive_data_redaction() -> None:
    stream = io.StringIO()
    logger = get_logger("test.intelliextract.redaction", level="INFO")
    logger.handlers.clear()

    from app.utils.logger import SensitiveDataFilter, StructuredJsonFormatter

    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredJsonFormatter())
    handler.addFilter(SensitiveDataFilter())
    logger.addHandler(handler)

    fake_google_key = "AIzaSyFakeSecretKeyValue1234567890"
    log_event(
        logger,
        logging.INFO,
        f"Using token Bearer abc.def.ghi and key {fake_google_key}",
        request_id="req-001",
        api_key=fake_google_key,
        document_text="CONFIDENTIAL RESUME CONTENT",
        email="candidate@example.com",
        latency_ms=123.4,
    )
    # DEBUG should be filtered out at INFO level
    log_event(logger, logging.DEBUG, "Hidden debug line", step="init")

    lines = [line for line in stream.getvalue().strip().splitlines() if line]
    assert len(lines) == 1

    record = json.loads(lines[0])
    assert record["level"] == "INFO"
    assert "timestamp" in record
    assert fake_google_key not in record["message"]
    assert "abc.def.ghi" not in record["message"]
    assert "[REDACTED]" in record["message"]
    assert record["context"]["request_id"] == "req-001"
    assert record["context"]["latency_ms"] == 123.4
    assert record["context"]["api_key"] == "[REDACTED]"
    assert record["context"]["document_text"] == "[REDACTED]"
    assert record["context"]["email"] == "[REDACTED]"


def test_redact_helpers_handle_nested_dicts() -> None:
    assert "[REDACTED]" in redact_text("key=AIzaSyAbcDef12345678901234567890")
    cleaned = sanitize_context(
        {
            "nested": {"raw_text": "secret doc", "model": "gemini-2.5-flash"},
            "status": "ok",
        }
    )
    assert cleaned["nested"]["raw_text"] == "[REDACTED]"
    assert cleaned["nested"]["model"] == "gemini-2.5-flash"
    assert cleaned["status"] == "ok"
