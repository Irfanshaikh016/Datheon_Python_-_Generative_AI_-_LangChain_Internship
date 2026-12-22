"""API endpoint tests for FastAPI Resume extraction backend using TestClient and mocked Gemini."""

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import docx
from fastapi.testclient import TestClient

from app.api.routes import API_VERSION
from app.config import Settings
from app.main import create_app
from app.services.extraction_service import ExtractionService
from app.services.gemini_service import (
    GeminiAuthenticationError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiService,
    GeminiTimeoutError,
)


def _make_settings(tmp_path: Path, max_upload_size_mb: int = 1) -> Settings:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    return Settings(
        _env_file=env_file,
        gemini_api_key="AIzaSyTestFakeApiKey1234567890123456",
        gemini_max_retries=0,
        max_upload_size_mb=max_upload_size_mb,
    )


def _resume_doc() -> str:
    return (
        "Ananya Sharma\n"
        "ananya.sharma@example.com | +91-9811122233 | Pune, India\n"
        "Technical Skills: Python, FastAPI, Pydantic V2\n"
        "Education: B.E. Computer Engineering, PICT (2019-08-01 to 2023-05-30)\n"
        "Experience: Junior ML Engineer, CloudVertex Systems (2025-07-01 to Present)"
    )


def _resume_payload() -> dict:
    return {
        "full_name": "Ananya Sharma",
        "email": "ananya.sharma@example.com",
        "phone_number": "+91-9811122233",
        "location": "Pune, India",
        "professional_summary": None,
        "technical_skills": {
            "value": ["Python", "FastAPI", "Pydantic V2"],
            "source_quote": "Technical Skills: Python, FastAPI, Pydantic V2",
            "is_ambiguous": False,
        },
        "education": [
            {
                "institution": "PICT",
                "degree": "B.E.",
                "field_of_study": "Computer Engineering",
                "start_date": "2019-08-01",
                "end_date": "2023-05-30",
                "grade_or_gpa": None,
                "source_quote": "B.E. Computer Engineering, PICT (2019-08-01 to 2023-05-30)",
            }
        ],
        "work_experience": [
            {
                "company": "CloudVertex Systems",
                "job_title": "Junior ML Engineer",
                "location": None,
                "start_date": "2025-07-01",
                "end_date": None,
                "is_current": True,
                "responsibilities": [],
                "source_quote": "Junior ML Engineer, CloudVertex Systems (2025-07-01 to Present)",
            }
        ],
        "projects": [],
        "certifications": [],
        "languages": [],
        "ambiguities": [],
    }


def _build_client(
    tmp_path: Path,
    *,
    response_payload: dict | None = None,
    side_effect: Exception | None = None,
    max_upload_size_mb: int = 1,
) -> TestClient:
    settings = _make_settings(tmp_path, max_upload_size_mb=max_upload_size_mb)
    fake_genai_client = MagicMock()
    if side_effect is not None:
        fake_genai_client.models.generate_content.side_effect = side_effect
    else:
        fake_genai_client.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps(response_payload or _resume_payload()),
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=80,
                total_token_count=180,
            ),
        )
    gemini = GeminiService(settings=settings, client=fake_genai_client)
    service = ExtractionService(settings=settings, gemini_service=gemini)
    app = create_app(settings=settings, extraction_service=service)
    return TestClient(app, raise_server_exceptions=False)


def test_health_endpoint_and_swagger_docs(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body == {
            "status": "healthy",
            "app_name": "IntelliExtract AI",
            "version": API_VERSION,
        }
        assert "gemini_api_key" not in resp.text.lower()
        assert "AIza" not in resp.text

        assert client.get("/docs").status_code == 200
        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        paths = openapi.json()["paths"]
        assert "/health" in paths
        assert "/extract/resume" in paths
        assert "/extract/invoice" not in paths


def test_extract_resume_raw_text_success(tmp_path: Path) -> None:
    with _build_client(tmp_path, response_payload=_resume_payload()) as client:
        resp = client.post("/extract/resume", data={"text": _resume_doc()})

    assert resp.status_code == 200
    body = resp.json()
    assert body["document_type"] == "resume"
    assert body["data"]["full_name"] == "Ananya Sharma"
    assert body["data"]["technical_skills"]["value"] == ["Python", "FastAPI", "Pydantic V2"]
    assert body["validation_report"]["is_valid"] is True
    assert body["metadata"]["source_file_type"] == "raw_text"


def test_extract_resume_txt_and_docx_upload_success(tmp_path: Path) -> None:
    with _build_client(tmp_path, response_payload=_resume_payload()) as client:
        txt_resp = client.post(
            "/extract/resume",
            files={"file": ("resume.txt", _resume_doc().encode("utf-8"), "text/plain")},
        )
        assert txt_resp.status_code == 200
        assert txt_resp.json()["metadata"]["source_file_type"] == "txt"

        doc = docx.Document()
        for line in _resume_doc().splitlines():
            doc.add_paragraph(line)
        buf = io.BytesIO()
        doc.save(buf)

        docx_resp = client.post(
            "/extract/resume",
            files={
                "file": (
                    "ananya_cv.docx",
                    buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert docx_resp.status_code == 200
        docx_body = docx_resp.json()
        assert docx_body["metadata"]["source_filename"] == "ananya_cv.docx"
        assert docx_body["metadata"]["source_file_type"] == "docx"


def test_missing_input_returns_400(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        resp = client.post("/extract/resume")

    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "MISSING_INPUT"


def test_both_file_and_text_supplied_returns_400(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        resp = client.post(
            "/extract/resume",
            data={"text": "Ananya Sharma"},
            files={"file": ("cv.txt", b"Ananya Sharma", "text/plain")},
        )

    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "AMBIGUOUS_INPUT"


def test_empty_file_returns_400(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        resp = client.post(
            "/extract/resume",
            files={"file": ("empty.txt", b"", "text/plain")},
        )

    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_DOCUMENT"


def test_unsupported_extension_returns_415(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        resp = client.post(
            "/extract/resume",
            files={"file": ("payload.exe", b"MZ...", "application/octet-stream")},
        )

    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"


def test_oversized_upload_returns_413(tmp_path: Path) -> None:
    oversized = b"A" * (1024 * 1024 + 128)
    with _build_client(tmp_path, max_upload_size_mb=1) as client:
        resp = client.post(
            "/extract/resume",
            files={"file": ("huge.txt", oversized, "text/plain")},
        )

    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_structural_validation_failure_returns_422(tmp_path: Path) -> None:
    bad_payload = _resume_payload()
    bad_payload["unexpected_key"] = "forbidden"
    bad_payload["email"] = "not-an-email"

    with _build_client(tmp_path, response_payload=bad_payload) as client:
        resp = client.post("/extract/resume", data={"text": _resume_doc()})

    assert resp.status_code == 422
    body = resp.json()
    assert body["error"]["code"] == "VALIDATION_FAILED"
    report = body["error"]["details"]["validation_report"]
    assert report["is_valid"] is False
    assert len(report["errors"]) >= 2


def test_gemini_rate_limit_maps_to_429(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        mock_service = MagicMock(spec=ExtractionService)
        mock_service.extract_resume_from_text.side_effect = GeminiRateLimitError(
            "429 RESOURCE_EXHAUSTED"
        )
        client.app.state.extraction_service = mock_service
        resp = client.post("/extract/resume", data={"text": _resume_doc()})

    assert resp.status_code == 429
    assert resp.json()["error"]["code"] == "UPSTREAM_RATE_LIMITED"


def test_gemini_unavailable_and_bad_response_mappings(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        mock_service = MagicMock(spec=ExtractionService)
        client.app.state.extraction_service = mock_service

        mock_service.extract_resume_from_text.side_effect = GeminiTimeoutError("Timed out")
        resp_timeout = client.post("/extract/resume", data={"text": _resume_doc()})
        assert resp_timeout.status_code == 503
        assert resp_timeout.json()["error"]["code"] == "UPSTREAM_SERVICE_UNAVAILABLE"

        mock_service.extract_resume_from_text.side_effect = GeminiResponseError("Malformed JSON")
        resp_bad = client.post("/extract/resume", data={"text": _resume_doc()})
        assert resp_bad.status_code == 502
        assert resp_bad.json()["error"]["code"] == "INVALID_UPSTREAM_RESPONSE"


def test_unexpected_internal_error_returns_500_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    with _build_client(tmp_path) as client:
        mock_service = MagicMock(spec=ExtractionService)
        mock_service.extract_resume_from_text.side_effect = RuntimeError(
            "Crash with AIzaSySecretKeyLeak123456789012345 at C:\\secret\\path"
        )
        client.app.state.extraction_service = mock_service
        resp = client.post("/extract/resume", data={"text": _resume_doc()})

    assert resp.status_code == 500
    body = resp.json()
    assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert "AIzaSy" not in resp.text
    assert "C:\\secret" not in resp.text
    assert "RuntimeError" not in resp.text


def test_auth_error_does_not_leak_sensitive_details(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        mock_service = MagicMock(spec=ExtractionService)
        mock_service.extract_resume_from_text.side_effect = GeminiAuthenticationError(
            "Invalid key AIzaSySecretKey123456789012345678 for ananya.sharma@example.com"
        )
        client.app.state.extraction_service = mock_service
        resp = client.post("/extract/resume", data={"text": _resume_doc()})

    assert resp.status_code == 503
    assert "AIzaSy" not in resp.text
    assert "ananya.sharma@example.com" not in resp.text


def test_validation_warnings_returned_in_200_response(tmp_path: Path) -> None:
    warning_payload = _resume_payload()
    warning_payload["work_experience"][0]["is_current"] = False
    warning_payload["work_experience"][0]["end_date"] = None
    with _build_client(tmp_path, response_payload=warning_payload) as client:
        resp = client.post("/extract/resume", data={"text": _resume_doc()})

    assert resp.status_code == 200
    body = resp.json()
    assert body["validation_report"]["is_valid"] is True
    assert any(
        w["code"] == "RESUME_NON_CURRENT_MISSING_END_DATE"
        for w in body["validation_report"]["warnings"]
    )


def test_extraction_runs_off_asyncio_event_loop(tmp_path: Path) -> None:
    with _build_client(tmp_path, response_payload=_resume_payload()) as client:
        service = client.app.state.extraction_service
        original_fn = service.extract_resume_from_text
        observed_running_loop: list[bool] = []

        def wrapped_extract(*args, **kwargs):
            try:
                asyncio.get_running_loop()
                observed_running_loop.append(True)
            except RuntimeError:
                observed_running_loop.append(False)
            return original_fn(*args, **kwargs)

        service.extract_resume_from_text = wrapped_extract  # type: ignore[method-assign]
        resp = client.post("/extract/resume", data={"text": _resume_doc()})

    assert resp.status_code == 200
    assert observed_running_loop == [False]
