"""Reusable Google Gemini API service built on the official google-genai SDK."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Type

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from app.config import ConfigurationError, Settings, get_settings
from app.utils.logger import get_logger, log_event


class GeminiServiceError(Exception):
    """Base exception for all Gemini integration failures."""


class GeminiConfigurationError(GeminiServiceError):
    """Raised when Gemini API credentials or client configuration are invalid."""


class GeminiAuthenticationError(GeminiServiceError):
    """Raised on permanent authentication or permission errors (401/403/invalid key)."""


class GeminiInvalidRequestError(GeminiServiceError):
    """Raised on permanent invalid-request or schema errors (400/404/422)."""


class GeminiRateLimitError(GeminiServiceError):
    """Raised when rate limits persist after exhausting configured retries."""


class GeminiTimeoutError(GeminiServiceError):
    """Raised when requests time out after exhausting configured retries."""


class GeminiResponseError(GeminiServiceError):
    """Raised when Gemini returns an empty or malformed JSON response."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by Gemini for observability."""

    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


@dataclass(frozen=True)
class GeminiGenerationResult:
    """Structured result returned by GeminiService."""

    raw_text: str
    parsed_json: Any
    model: str
    latency_ms: float
    attempts: int
    usage: TokenUsage


class GeminiService:
    """Reusable wrapper around google.genai.Client with retries, timeouts, and structured outputs."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[genai.Client] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = get_logger("intelliextract.gemini", level=self.settings.log_level)
        self._sleep = sleep_fn
        self._client = client

    def _get_client(self) -> genai.Client:
        """Lazily initialize and cache the reusable genai.Client."""
        if self._client is not None:
            return self._client

        try:
            api_key = self.settings.get_gemini_api_key()
        except ConfigurationError as exc:
            raise GeminiConfigurationError(str(exc)) from exc

        timeout_ms = self.settings.gemini_timeout_seconds * 1000
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    @staticmethod
    def _extract_usage(response: Any) -> TokenUsage:
        """Safely read token usage metadata from a Gemini response."""
        metadata = getattr(response, "usage_metadata", None)
        if metadata is None:
            return TokenUsage()
        return TokenUsage(
            prompt_tokens=getattr(metadata, "prompt_token_count", None),
            output_tokens=getattr(metadata, "candidates_token_count", None),
            total_tokens=getattr(metadata, "total_token_count", None),
        )

    @staticmethod
    def _classify_exception(exc: Exception) -> tuple[bool, GeminiServiceError]:
        """Determine whether an exception is transient (retryable) or permanent."""
        if isinstance(exc, TimeoutError):
            return True, GeminiTimeoutError(f"Gemini API request timed out: {exc}")

        if isinstance(exc, ConnectionError):
            return True, GeminiServiceError(f"Network error contacting Gemini API: {exc}")

        exc_name = type(exc).__name__.lower()
        exc_text = str(exc).lower()
        if "timeout" in exc_name or "timed out" in exc_text:
            return True, GeminiTimeoutError(f"Gemini API request timed out: {exc}")

        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            message = getattr(exc, "message", None) or str(exc)
            lowered_msg = message.lower()

            if code in (401, 403) or (code == 400 and "api key" in lowered_msg):
                return False, GeminiAuthenticationError(
                    f"Gemini authentication/permission failed (HTTP {code}): {message}"
                )
            if code == 429:
                return True, GeminiRateLimitError(
                    f"Gemini rate limit exceeded (HTTP 429): {message}"
                )
            if code in (408, 500, 502, 503, 504) or isinstance(
                exc, genai_errors.ServerError
            ):
                return True, GeminiServiceError(
                    f"Transient Gemini server error (HTTP {code}): {message}"
                )
            if code is not None and 400 <= code < 500:
                return False, GeminiInvalidRequestError(
                    f"Invalid Gemini request (HTTP {code}): {message}"
                )
            return True, GeminiServiceError(f"Gemini API error ({code}): {message}")

        return False, GeminiServiceError(f"Unexpected Gemini client error: {exc}")

    def generate_structured(
        self,
        *,
        prompt: str,
        response_schema: Type[BaseModel],
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        request_id: Optional[str] = None,
    ) -> GeminiGenerationResult:
        """Call Gemini to generate structured JSON constrained by a Pydantic schema."""
        if not prompt or not prompt.strip():
            raise GeminiInvalidRequestError("Prompt cannot be empty.")

        client = self._get_client()
        selected_model = model or self.settings.gemini_model
        selected_temp = (
            self.settings.gemini_temperature if temperature is None else temperature
        )
        max_attempts = self.settings.gemini_max_retries + 1

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=selected_temp,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        start_time = time.perf_counter()
        last_error: Optional[GeminiServiceError] = None

        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=selected_model,
                    contents=prompt,
                    config=config,
                )
                raw_text = getattr(response, "text", None)
                if not raw_text or not raw_text.strip():
                    raise GeminiResponseError(
                        "Gemini returned an empty response body."
                    )

                try:
                    parsed_json = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    raise GeminiResponseError(
                        f"Gemini returned malformed JSON: {exc}"
                    ) from exc

                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                usage = self._extract_usage(response)
                log_event(
                    self.logger,
                    logging.INFO,
                    "Gemini structured generation succeeded",
                    request_id=request_id,
                    status="success",
                    model=selected_model,
                    attempts=attempt,
                    latency_ms=latency_ms,
                    prompt_tokens=usage.prompt_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                )
                return GeminiGenerationResult(
                    raw_text=raw_text,
                    parsed_json=parsed_json,
                    model=selected_model,
                    latency_ms=latency_ms,
                    attempts=attempt,
                    usage=usage,
                )

            except GeminiResponseError as exc:
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                log_event(
                    self.logger,
                    logging.ERROR,
                    "Gemini returned invalid or malformed structured output",
                    request_id=request_id,
                    status="malformed_response",
                    model=selected_model,
                    attempts=attempt,
                    latency_ms=latency_ms,
                    error_type=type(exc).__name__,
                )
                raise

            except Exception as exc:
                is_transient, mapped_error = self._classify_exception(exc)
                last_error = mapped_error
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

                if not is_transient or attempt == max_attempts:
                    log_event(
                        self.logger,
                        logging.ERROR,
                        "Gemini generation failed",
                        request_id=request_id,
                        status="failed",
                        model=selected_model,
                        attempts=attempt,
                        latency_ms=latency_ms,
                        retryable=is_transient,
                        error_type=type(mapped_error).__name__,
                        error=str(mapped_error),
                    )
                    raise mapped_error from exc

                delay = self.settings.gemini_retry_base_delay_seconds * (2 ** (attempt - 1))
                log_event(
                    self.logger,
                    logging.WARNING,
                    "Transient Gemini error; retrying with exponential backoff",
                    request_id=request_id,
                    status="retrying",
                    model=selected_model,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    backoff_seconds=delay,
                    error_type=type(mapped_error).__name__,
                )
                self._sleep(delay)

        assert last_error is not None
        raise last_error
