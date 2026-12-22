"""Unit tests (and conditional real smoke test) for GeminiService."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors as genai_errors

from app.config import Settings
from app.schemas import ResumeData
from app.services.gemini_service import (
    GeminiAuthenticationError,
    GeminiConfigurationError,
    GeminiInvalidRequestError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiService,
    GeminiServiceError,
    GeminiTimeoutError,
)


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    defaults = {
        "gemini_api_key": "AIzaSyTestFakeKey123456789012345678",
        "gemini_model": "gemini-2.5-flash",
        "gemini_temperature": 0.0,
        "gemini_timeout_seconds": 15,
        "gemini_max_retries": 2,
        "gemini_retry_base_delay_seconds": 0.5,
        "log_level": "INFO",
    }
    defaults.update(overrides)
    return Settings(_env_file=env_file, **defaults)


def _sample_resume_json() -> str:
    return json.dumps(
        {
            "full_name": "Aarav Mehta",
            "email": "aarav.mehta@example.com",
            "phone_number": "+91-9876543210",
            "location": "Bengaluru, India",
            "professional_summary": None,
            "technical_skills": {
                "value": ["Python", "FastAPI"],
                "source_quote": "Skills: Python, FastAPI",
                "is_ambiguous": False,
            },
            "education": [],
            "work_experience": [],
            "projects": [],
            "certifications": [],
            "languages": [],
            "ambiguities": [],
        }
    )


def test_client_initialization_uses_timeout_ms_and_reuses_client(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, gemini_timeout_seconds=25)
    fake_client = MagicMock()

    with patch("app.services.gemini_service.genai.Client", return_value=fake_client) as mock_cls:
        service = GeminiService(settings=settings)
        first = service._get_client()
        second = service._get_client()

    assert first is fake_client
    assert second is fake_client
    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args.kwargs
    assert call_kwargs["api_key"] == "AIzaSyTestFakeKey123456789012345678"
    assert call_kwargs["http_options"].timeout == 25000


def test_missing_api_key_raises_gemini_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = _make_settings(tmp_path, gemini_api_key=None)
    service = GeminiService(settings=settings)

    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        service.generate_structured(prompt="Extract resume", response_schema=ResumeData)


def test_generate_structured_success(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    settings = _make_settings(tmp_path)
    fake_response = SimpleNamespace(
        text=_sample_resume_json(),
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=85,
            total_token_count=205,
        ),
    )
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = fake_response

    service = GeminiService(settings=settings, client=fake_client)
    with caplog.at_level(logging.INFO, logger="intelliextract.gemini"):
        result = service.generate_structured(
            prompt="Extract data from resume",
            response_schema=ResumeData,
            system_instruction="Be strictly factual.",
            request_id="req-success",
        )

    assert result.model == "gemini-2.5-flash"
    assert result.attempts == 1
    assert result.latency_ms >= 0
    assert result.usage.total_tokens == 205
    validated = ResumeData.model_validate(result.parsed_json)
    assert validated.full_name == "Aarav Mehta"

    call_kwargs = fake_client.models.generate_content.call_args.kwargs
    assert call_kwargs["config"].response_mime_type == "application/json"
    assert call_kwargs["config"].response_schema is ResumeData
    assert call_kwargs["config"].system_instruction == "Be strictly factual."


def test_retries_transient_errors_with_exponential_backoff_then_succeeds(
    tmp_path: Path,
) -> None:
    settings = _make_settings(
        tmp_path, gemini_max_retries=2, gemini_retry_base_delay_seconds=0.5
    )
    sleep_calls: list[float] = []
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        genai_errors.ClientError(429, {"error": {"message": "Rate limit", "status": "RESOURCE_EXHAUSTED"}}),
        genai_errors.ServerError(503, {"error": {"message": "Service unavailable", "status": "UNAVAILABLE"}}),
        SimpleNamespace(text=_sample_resume_json(), usage_metadata=None),
    ]

    service = GeminiService(
        settings=settings, client=fake_client, sleep_fn=sleep_calls.append
    )
    result = service.generate_structured(
        prompt="Extract resume", response_schema=ResumeData
    )

    assert result.attempts == 3
    assert sleep_calls == [0.5, 1.0]
    assert fake_client.models.generate_content.call_count == 3


def test_rate_limit_exhausted_raises_gemini_rate_limit_error(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, gemini_max_retries=2)
    sleep_calls: list[float] = []
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = genai_errors.ClientError(
        429, {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}}
    )

    service = GeminiService(
        settings=settings, client=fake_client, sleep_fn=sleep_calls.append
    )
    with pytest.raises(GeminiRateLimitError, match="429"):
        service.generate_structured(prompt="Extract resume", response_schema=ResumeData)

    assert fake_client.models.generate_content.call_count == 3
    assert sleep_calls == [0.5, 1.0]


def test_timeout_retries_then_raises_gemini_timeout_error(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, gemini_max_retries=1)
    sleep_calls: list[float] = []
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = TimeoutError("Read timed out")

    service = GeminiService(
        settings=settings, client=fake_client, sleep_fn=sleep_calls.append
    )
    with pytest.raises(GeminiTimeoutError, match="timed out"):
        service.generate_structured(prompt="Extract resume", response_schema=ResumeData)

    assert fake_client.models.generate_content.call_count == 2
    assert sleep_calls == [0.5]


@pytest.mark.parametrize(
    "api_error,expected_exc",
    [
        (
            genai_errors.ClientError(401, {"error": {"message": "Unauthorized", "status": "UNAUTHENTICATED"}}),
            GeminiAuthenticationError,
        ),
        (
            genai_errors.ClientError(403, {"error": {"message": "Forbidden", "status": "PERMISSION_DENIED"}}),
            GeminiAuthenticationError,
        ),
        (
            genai_errors.ClientError(400, {"error": {"message": "API key not valid.", "status": "INVALID_ARGUMENT"}}),
            GeminiAuthenticationError,
        ),
        (
            genai_errors.ClientError(400, {"error": {"message": "Unsupported schema", "status": "INVALID_ARGUMENT"}}),
            GeminiInvalidRequestError,
        ),
        (
            genai_errors.ClientError(404, {"error": {"message": "Model not found", "status": "NOT_FOUND"}}),
            GeminiInvalidRequestError,
        ),
    ],
)
def test_permanent_errors_do_not_retry(
    tmp_path: Path,
    api_error: genai_errors.APIError,
    expected_exc: type[GeminiServiceError],
) -> None:
    settings = _make_settings(tmp_path, gemini_max_retries=3)
    sleep_calls: list[float] = []
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = api_error

    service = GeminiService(
        settings=settings, client=fake_client, sleep_fn=sleep_calls.append
    )
    with pytest.raises(expected_exc):
        service.generate_structured(prompt="Extract resume", response_schema=ResumeData)

    assert fake_client.models.generate_content.call_count == 1
    assert sleep_calls == []


@pytest.mark.parametrize("bad_text", ["", "   ", None, "{not valid json"])
def test_malformed_or_empty_response_raises_gemini_response_error(
    tmp_path: Path, bad_text: str | None
) -> None:
    settings = _make_settings(tmp_path, gemini_max_retries=2)
    sleep_calls: list[float] = []
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text=bad_text, usage_metadata=None
    )

    service = GeminiService(
        settings=settings, client=fake_client, sleep_fn=sleep_calls.append
    )
    with pytest.raises(GeminiResponseError):
        service.generate_structured(prompt="Extract resume", response_schema=ResumeData)

    assert fake_client.models.generate_content.call_count == 1
    assert sleep_calls == []


def test_empty_prompt_rejected_before_api_call(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    fake_client = MagicMock()
    service = GeminiService(settings=settings, client=fake_client)

    with pytest.raises(GeminiInvalidRequestError, match="Prompt cannot be empty"):
        service.generate_structured(prompt="   ", response_schema=ResumeData)

    fake_client.models.generate_content.assert_not_called()


# ---------------------------------------------------------------------------
# Conditional Real Gemini API Smoke Test
# ---------------------------------------------------------------------------

_real_settings = Settings()


@pytest.mark.skipif(
    not _real_settings.has_valid_gemini_api_key(),
    reason="Real Gemini API smoke test skipped: GEMINI_API_KEY is not configured in .env or environment.",
)
def test_real_gemini_structured_smoke() -> None:
    service = GeminiService(settings=_real_settings)
    result = service.generate_structured(
        prompt=(
            "Extract resume JSON from: "
            "Candidate: SmokeTest Dev | Email: smoke@example.com | Skills: Python, FastAPI"
        ),
        response_schema=ResumeData,
        system_instruction="Extract only explicitly stated fields. Use null for missing optional fields.",
        request_id="smoke-test",
    )
    resume = ResumeData.model_validate(result.parsed_json)
    assert resume.full_name == "SmokeTest Dev"
    assert "Python" in resume.technical_skills.value
