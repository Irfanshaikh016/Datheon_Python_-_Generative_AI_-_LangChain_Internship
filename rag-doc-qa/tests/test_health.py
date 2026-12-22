"""FastAPI application, metadata, and endpoint tests."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from app.core.config import ConfigurationError, Environment, Settings
from app.core.logging import SecretRedactingFilter
from app.main import create_app


def test_root_endpoint_returns_application_metadata() -> None:
    """GET / should return 200 and accurate application metadata."""
    settings = Settings(
        _env_file=None,
        app_name="RAG Document QA Test",
        app_version="0.1.0",
        environment=Environment.TEST,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "RAG Document QA Test"
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "test"
    assert payload["status"] == "running"
    assert payload["docs_url"] == "/docs"
    assert payload["health_url"] == "/health"


def test_health_endpoint_when_api_key_missing() -> None:
    """GET /health should report degraded status cleanly when GEMINI_API_KEY is unset."""
    settings = Settings(_env_file=None, gemini_api_key=None)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["service"] == settings.app_name
    assert payload["version"] == settings.app_version
    assert payload["checks"]["gemini_api_key"] == "missing"
    assert payload["checks"]["chroma_collection"] == "documents"
    assert "timestamp" in payload


def test_health_endpoint_when_api_key_configured_and_never_leaks_secret() -> None:
    """GET /health should report healthy status without exposing the API key."""
    secret = "AIzaSyEndpointTestSecretValue1234567"
    settings = Settings(_env_file=None, gemini_api_key=secret)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert secret not in response.text
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["checks"]["gemini_api_key"] == "configured"


def test_openapi_metadata_and_registered_routes() -> None:
    """FastAPI OpenAPI schema should expose expected metadata and Phase 1 routes."""
    settings = Settings(_env_file=None)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == settings.app_name
    assert schema["info"]["version"] == settings.app_version
    assert schema["info"]["description"] == settings.app_description
    assert "/" in schema["paths"]
    assert "/health" in schema["paths"]


def test_create_app_fails_in_strict_mode_without_api_key() -> None:
    """create_app must fail fast when strict_config_validation=True and key is missing."""
    settings = Settings(
        _env_file=None,
        gemini_api_key=None,
        strict_config_validation=True,
    )
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is missing"):
        create_app(settings=settings)


def test_startup_and_request_logs_never_contain_secret(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Lifecycle and request logs must never contain the configured Gemini API key."""
    secret = "AIzaSyStartupSecretMustNotLeak999999"
    settings = Settings(_env_file=None, gemini_api_key=secret)
    app = create_app(settings=settings)

    caplog.handler.addFilter(SecretRedactingFilter([secret]))
    with caplog.at_level(logging.INFO):
        with TestClient(app) as client:
            client.get("/")
            client.get("/health")

    assert secret not in caplog.text
