"""Gemini LLM integration with retry handling, error classification, and JSON validation."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from google.genai.errors import APIError, ServerError
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr, ValidationError

from app.core.config import ConfigurationError, Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.rag.config import RAGConfig
from app.rag.exceptions import (
    MalformedLLMResponseError,
    RAGAuthenticationError,
    RAGConfigurationError,
    RAGError,
    RAGRateLimitError,
    RAGServerError,
    RAGTimeoutError,
)
from app.schemas.rag import LLMAnswerPayload

logger = get_logger("rag.generator")

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class GeminiAnswerGenerator:
    """Generates and validates structured answers using LangChain ChatGoogleGenerativeAI."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        config: RAGConfig | None = None,
        chat_model: BaseChatModel | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        active_settings = settings or get_settings()
        self.config = config or RAGConfig.from_settings(active_settings)
        self._sleep_fn = sleep_fn

        if chat_model is not None:
            if not isinstance(chat_model, BaseChatModel):
                raise TypeError(
                    "chat_model must implement langchain_core.language_models.chat_models.BaseChatModel."
                )
            self._chat_model = chat_model
            self._invokable = chat_model
        else:
            self._chat_model = self._create_gemini_chat_model(active_settings)
            self._invokable = self._chat_model.bind(
                response_mime_type="application/json",
                response_json_schema=LLMAnswerPayload.model_json_schema(),
            )

    def _create_gemini_chat_model(self, settings: Settings) -> ChatGoogleGenerativeAI:
        try:
            api_key = settings.require_gemini_api_key()
        except ConfigurationError as exc:
            raise RAGConfigurationError(str(exc)) from exc

        configure_logging(level=settings.log_level, secrets=[api_key])

        try:
            return ChatGoogleGenerativeAI(
                model=self.config.model_name,
                google_api_key=SecretStr(api_key),
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
                timeout=self.config.request_timeout_seconds,
                # Keep SDK retries at 1 attempt so our retry handler owns deterministic backoff.
                max_retries=1,
            )
        except Exception as exc:
            raise RAGConfigurationError(
                f"Failed to initialize Gemini chat model '{self.config.model_name}': {exc}"
            ) from exc

    def generate(self, messages: Sequence[BaseMessage]) -> LLMAnswerPayload:
        """Invoke the LLM with retries on transient errors and validate structured JSON output."""
        raw_response = self._execute_with_retry(
            operation=lambda: self._invokable.invoke(list(messages)),
        )
        return self.parse_response(raw_response)

    @staticmethod
    def parse_response(raw_response: Any) -> LLMAnswerPayload:
        """Extract text from *raw_response*, parse JSON, and validate LLMAnswerPayload."""
        raw_text = GeminiAnswerGenerator._extract_text_content(raw_response)
        if not raw_text or not raw_text.strip():
            raise MalformedLLMResponseError("Gemini returned an empty response.")

        cleaned = raw_text.strip()
        fence_match = _CODE_FENCE_RE.match(cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        try:
            parsed_json = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise MalformedLLMResponseError(
                f"Gemini returned invalid JSON output: {exc}"
            ) from exc

        if not isinstance(parsed_json, dict):
            raise MalformedLLMResponseError(
                f"Expected JSON object from Gemini, got {type(parsed_json).__name__}."
            )

        try:
            return LLMAnswerPayload.model_validate(parsed_json)
        except ValidationError as exc:
            raise MalformedLLMResponseError(
                f"Gemini JSON output failed schema validation: {exc}"
            ) from exc

    @staticmethod
    def _extract_text_content(raw_response: Any) -> str:
        if raw_response is None:
            return ""
        if isinstance(raw_response, str):
            return raw_response

        content = getattr(raw_response, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
            return "\n".join(parts)

        return ""

    def _execute_with_retry(self, *, operation: Callable[[], Any]) -> Any:
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            try:
                return operation()
            except Exception as exc:
                classified = self._classify_exception(exc)
                is_last = attempt >= attempts - 1
                if not classified.retryable or is_last:
                    logger.error(
                        "Gemini generation failed (error_type=%s, retryable=%s, attempt=%d/%d).",
                        type(classified).__name__,
                        classified.retryable,
                        attempt + 1,
                        attempts,
                    )
                    raise classified from exc

                delay = self.config.retry_base_delay_seconds * (2**attempt)
                logger.warning(
                    "Transient Gemini error (%s); retrying in %.2fs (attempt %d/%d).",
                    type(classified).__name__,
                    delay,
                    attempt + 1,
                    attempts,
                )
                if delay > 0:
                    self._sleep_fn(delay)

        raise AssertionError("Unreachable retry termination")  # pragma: no cover

    @classmethod
    def _classify_exception(cls, exc: Exception) -> RAGError:
        if isinstance(exc, RAGError):
            return exc

        for current in cls._iter_exception_chain(exc):
            if isinstance(current, (TimeoutError, httpx.TimeoutException)):
                return RAGTimeoutError(
                    "Gemini LLM request timed out.",
                )
            if isinstance(current, (ModelAuthenticationError, ModelPermissionDeniedError)):
                return RAGAuthenticationError(
                    "Gemini LLM authentication failed. Verify GEMINI_API_KEY.",
                    status_code=401,
                    retryable=False,
                )
            if isinstance(current, ModelRateLimitError):
                return RAGRateLimitError(
                    "Gemini LLM rate limit or quota exceeded (429).",
                )
            if isinstance(current, APIError):
                code = getattr(current, "code", None)
                status = str(getattr(current, "status", "") or "").upper()
                if code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
                    return RAGAuthenticationError(
                        "Gemini LLM authentication failed. Verify GEMINI_API_KEY.",
                        status_code=code,
                        retryable=False,
                    )
                if code == 429 or status == "RESOURCE_EXHAUSTED":
                    return RAGRateLimitError(
                        "Gemini LLM rate limit or quota exceeded (429).",
                    )
                if isinstance(current, ServerError) or (isinstance(code, int) and 500 <= code < 600):
                    return RAGServerError(
                        f"Gemini LLM upstream server error ({code or '5xx'}).",
                        status_code=code if isinstance(code, int) else 500,
                    )
                return RAGError(
                    f"Gemini LLM client error ({code or '4xx'}): {getattr(current, 'message', str(current))}",
                    status_code=code if isinstance(code, int) else None,
                    retryable=False,
                )
            if isinstance(current, ModelAPIError):
                status_code = getattr(current, "status_code", None)
                if isinstance(status_code, int) and 500 <= status_code < 600:
                    return RAGServerError(
                        f"Gemini LLM upstream server error ({status_code}).",
                        status_code=status_code,
                    )

        lowered = str(exc).lower()
        if any(tok in lowered for tok in ("timeout", "timed out", "deadline exceeded", "504")):
            return RAGTimeoutError("Gemini LLM request timed out.")
        if any(tok in lowered for tok in ("401", "403", "unauthenticated", "permission_denied", "api key not valid", "invalid api key")):
            return RAGAuthenticationError(
                "Gemini LLM authentication failed. Verify GEMINI_API_KEY.",
                status_code=401,
                retryable=False,
            )
        if any(tok in lowered for tok in ("429", "rate limit", "resource_exhausted", "quota")):
            return RAGRateLimitError("Gemini LLM rate limit or quota exceeded (429).")
        if any(tok in lowered for tok in ("500", "502", "503", "internal server error", "service unavailable")):
            return RAGServerError("Gemini LLM encountered an upstream server error.")

        return RAGError(f"Unexpected Gemini generation failure: {exc}", retryable=False)

    @staticmethod
    def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
        chain: list[BaseException] = []
        seen: set[int] = set()
        current: BaseException | None = exc
        while current is not None and id(current) not in seen:
            chain.append(current)
            seen.add(id(current))
            current = current.__cause__ or current.__context__
        return chain
