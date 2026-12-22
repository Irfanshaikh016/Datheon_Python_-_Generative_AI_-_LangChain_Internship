"""Application configuration management using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "replace_me",
    "changeme",
}


class ConfigurationError(RuntimeError):
    """Raised when required application configuration is missing or invalid."""


class Settings(BaseSettings):
    """Validated runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Gemini API credentials and model parameters
    gemini_api_key: Optional[SecretStr] = Field(
        default=None,
        description="Google Gemini API key loaded securely from environment.",
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        min_length=1,
        description="Default Gemini model identifier.",
    )
    gemini_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (0.0 for deterministic extraction).",
    )
    gemini_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=300,
        description="HTTP request timeout per Gemini API call in seconds.",
    )
    gemini_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum number of retries for transient Gemini API failures.",
    )
    gemini_retry_base_delay_seconds: float = Field(
        default=1.0,
        gt=0.0,
        le=30.0,
        description="Base delay in seconds for exponential backoff retries.",
    )

    # Application & logging settings
    app_name: str = Field(default="IntelliExtract AI", min_length=1)
    app_env: Literal["development", "staging", "production", "test"] = Field(
        default="development"
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )
    max_upload_size_mb: int = Field(default=10, ge=1, le=100)

    @field_validator("gemini_model", "app_name")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        """Ensure string configuration fields are not blank."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Configuration string cannot be empty or whitespace.")
        return cleaned

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        """Normalize log level to uppercase before Literal validation."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    def has_valid_gemini_api_key(self) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        if self.gemini_api_key is None:
            return False
        raw = self.gemini_api_key.get_secret_value().strip()
        return raw.lower() not in _PLACEHOLDER_KEYS

    def get_gemini_api_key(self) -> str:
        """Return the raw API key string or raise ConfigurationError if absent/placeholder."""
        if not self.has_valid_gemini_api_key():
            raise ConfigurationError(
                "GEMINI_API_KEY is missing or set to a placeholder. "
                "Copy .env.example to .env and configure a valid GEMINI_API_KEY."
            )
        assert self.gemini_api_key is not None
        return self.gemini_api_key.get_secret_value().strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance for application-wide reuse."""
    return Settings()
