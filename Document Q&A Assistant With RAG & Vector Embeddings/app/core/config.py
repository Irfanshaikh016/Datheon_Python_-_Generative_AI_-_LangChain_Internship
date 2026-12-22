"""Centralized configuration and secure environment variable management."""

from __future__ import annotations

import re
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = BASE_DIR / ".env"

_PLACEHOLDER_SECRETS = frozenset(
    {
        "",
        "your_gemini_api_key_here",
        "your-gemini-api-key",
        "your_api_key_here",
        "changeme",
        "replace_me",
        "placeholder",
        "none",
        "null",
    }
)
_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_CHROMA_COLLECTION_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


class Environment(str, Enum):
    """Supported deployment environments."""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TEST = "test"


class Settings(BaseSettings):
    """Validated, centralized application settings backed by environment variables."""

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application Metadata
    app_name: str = Field(
        default="RAG Document QA API",
        min_length=1,
        max_length=100,
        description="Human-readable service title exposed in OpenAPI metadata.",
    )
    app_version: str = Field(
        default="0.1.0",
        min_length=1,
        max_length=32,
        description="Semantic version of the API service.",
    )
    app_description: str = Field(
        default=(
            "Production-ready RAG Document Question Answering backend powered by "
            "FastAPI, LangChain, ChromaDB, and Google Gemini."
        ),
        min_length=1,
        max_length=500,
    )
    environment: Environment = Field(default=Environment.DEVELOPMENT)
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    # HTTP Server Settings
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)

    # Google Gemini API Settings
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)
    gemini_embedding_model: str = Field(default="gemini-embedding-001", min_length=1)

    # Embedding Generation Settings
    embedding_output_dimensionality: int | None = Field(default=None, ge=128, le=3072)
    embedding_batch_size: int = Field(default=100, ge=1, le=100)
    embedding_request_timeout_seconds: float = Field(default=30.0, gt=0.0)
    embedding_max_retries: int = Field(default=2, ge=0, le=5)

    # ChromaDB Vector Store Settings
    chroma_persist_directory: Path = Field(default=BASE_DIR / "data" / "chroma")
    chroma_collection_name: str = Field(default="documents")
    chroma_insert_batch_size: int = Field(default=100, ge=1, le=5000)
    chroma_distance_metric: Literal["cosine", "l2", "ip"] = Field(default="cosine")

    # Document Loading Settings
    max_file_size_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    default_text_encoding: str = Field(default="utf-8", min_length=1)

    # Text Chunking Settings (initial configurable defaults)
    chunk_size: int = Field(default=1000, ge=1)
    chunk_overlap: int = Field(default=200, ge=0)

    # Semantic Retrieval Settings
    retrieval_top_k: int = Field(default=5, ge=1, le=100)
    retrieval_max_distance: float | None = Field(default=None, ge=0.0)

    # RAG Answer Generation Settings
    rag_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    rag_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    rag_request_timeout_seconds: float = Field(default=30.0, gt=0.0)
    rag_max_retries: int = Field(default=2, ge=0, le=5)
    rag_max_context_chars: int = Field(default=12000, ge=200)

    # Runtime Validation Controls
    strict_config_validation: bool = Field(default=False)

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("LOG_LEVEL must be a non-empty logging level string.")
        normalized = value.strip().upper()
        if normalized not in _VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(_VALID_LOG_LEVELS))
            raise ValueError(f"Invalid LOG_LEVEL '{value}'. Must be one of: {allowed}.")
        return normalized

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _normalize_gemini_api_key(cls, value: Any) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        cleaned = raw.strip()
        if cleaned.lower() in _PLACEHOLDER_SECRETS:
            return None
        return SecretStr(cleaned)

    @field_validator("chroma_collection_name", mode="before")
    @classmethod
    def _validate_collection_name(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("CHROMA_COLLECTION_NAME must be a string.")
        cleaned = value.strip()
        if not _CHROMA_COLLECTION_PATTERN.match(cleaned):
            raise ValueError(
                "CHROMA_COLLECTION_NAME must be 3-63 characters, start and end with "
                "alphanumeric characters, and contain only [a-zA-Z0-9._-]."
            )
        return cleaned

    @field_validator("chroma_persist_directory", mode="before")
    @classmethod
    def _resolve_chroma_directory(cls, value: Any) -> Path:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError("CHROMA_PERSIST_DIRECTORY cannot be empty.")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        return path.resolve()

    @field_validator("embedding_output_dimensionality", "retrieval_max_distance", mode="before")
    @classmethod
    def _normalize_optional_numeric(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_chunking_bounds(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be strictly less than "
                f"CHUNK_SIZE ({self.chunk_size})."
            )
        return self

    @property
    def is_gemini_configured(self) -> bool:
        """Return True when a non-empty Gemini API key is present."""
        return (
            self.gemini_api_key is not None
            and bool(self.gemini_api_key.get_secret_value().strip())
        )

    def require_gemini_api_key(self) -> str:
        """Return the configured Gemini API key or raise an actionable ConfigurationError."""
        if not self.is_gemini_configured or self.gemini_api_key is None:
            raise ConfigurationError(
                "GEMINI_API_KEY is missing or unset. Set GEMINI_API_KEY in your "
                "environment or .env file before invoking Gemini services."
            )
        return self.gemini_api_key.get_secret_value()

    def validate_runtime(self, strict: bool | None = None) -> None:
        """Validate runtime readiness; fail fast when strict validation is enabled."""
        enforce_strict = self.strict_config_validation if strict is None else strict
        if enforce_strict:
            self.require_gemini_api_key()

    def safe_summary(self) -> dict[str, Any]:
        """Return a non-sensitive dictionary of configuration metadata for diagnostics."""
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "environment": self.environment.value,
            "debug": self.debug,
            "log_level": self.log_level,
            "gemini_api_key_configured": self.is_gemini_configured,
            "gemini_model": self.gemini_model,
            "gemini_embedding_model": self.gemini_embedding_model,
            "embedding_output_dimensionality": self.embedding_output_dimensionality,
            "embedding_batch_size": self.embedding_batch_size,
            "embedding_request_timeout_seconds": self.embedding_request_timeout_seconds,
            "embedding_max_retries": self.embedding_max_retries,
            "chroma_persist_directory": str(self.chroma_persist_directory),
            "chroma_collection_name": self.chroma_collection_name,
            "chroma_insert_batch_size": self.chroma_insert_batch_size,
            "chroma_distance_metric": self.chroma_distance_metric,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "retrieval_top_k": self.retrieval_top_k,
            "retrieval_max_distance": self.retrieval_max_distance,
            "rag_temperature": self.rag_temperature,
            "rag_max_output_tokens": self.rag_max_output_tokens,
            "rag_request_timeout_seconds": self.rag_request_timeout_seconds,
            "rag_max_retries": self.rag_max_retries,
            "rag_max_context_chars": self.rag_max_context_chars,
            "strict_config_validation": self.strict_config_validation,
        }


def load_settings(
    *,
    env_file: Path | None = DEFAULT_ENV_FILE,
    strict: bool | None = None,
) -> Settings:
    """Load environment variables via python-dotenv and construct validated Settings."""
    if env_file is not None and env_file.exists():
        # Never override explicit process environment variables.
        load_dotenv(dotenv_path=env_file, override=False)

    try:
        settings = Settings(_env_file=env_file)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid application configuration: {exc}") from exc

    settings.validate_runtime(strict=strict)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton Settings instance."""
    return load_settings()


def clear_settings_cache() -> None:
    """Clear the cached Settings instance (primarily for tests)."""
    get_settings.cache_clear()
