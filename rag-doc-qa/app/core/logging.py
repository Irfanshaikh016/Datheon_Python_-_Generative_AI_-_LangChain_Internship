"""Structured logging configuration with automatic secret redaction."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from threading import RLock

REDACTED = "[REDACTED]"

_DEFAULT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google API keys (e.g., AIza...)
    re.compile(r"AIza[0-9A-Za-z\-_]{10,}"),
    # Bearer authorization headers
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    # Key-value secret assignments in log messages
    re.compile(
        r"(?i)\b(gemini_api_key|api_key|secret_key|access_token|authorization)"
        r"(\s*[:=]\s*)(['\"]?)([^\s'\",;}{]+)\3"
    ),
)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs known API keys and registered secrets."""

    def __init__(self, secrets: Iterable[str] | None = None) -> None:
        super().__init__()
        self._lock = RLock()
        self._secrets: set[str] = set()
        if secrets:
            for secret in secrets:
                self.add_secret(secret)

    def add_secret(self, secret: str | None) -> None:
        """Register an explicit secret value to be redacted from all log lines."""
        if not secret:
            return
        cleaned = secret.strip()
        # Avoid redacting trivially short strings like single characters.
        if len(cleaned) >= 4:
            with self._lock:
                self._secrets.add(cleaned)

    def redact_text(self, text: str) -> str:
        """Return a copy of *text* with all known secrets replaced."""
        if not text:
            return text

        sanitized = text
        with self._lock:
            # Replace longer secrets first so partial substrings don't leak leftovers.
            ordered_secrets = sorted(self._secrets, key=len, reverse=True)

        for secret in ordered_secrets:
            if secret in sanitized:
                sanitized = sanitized.replace(secret, REDACTED)

        sanitized = _DEFAULT_PATTERNS[0].sub(REDACTED, sanitized)
        sanitized = _DEFAULT_PATTERNS[1].sub(rf"\1{REDACTED}", sanitized)
        sanitized = _DEFAULT_PATTERNS[2].sub(rf"\1\2{REDACTED}", sanitized)
        return sanitized

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact formatted log messages and exception text in place."""
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)

        redacted = self.redact_text(rendered)
        if redacted != rendered or record.args:
            record.msg = redacted
            record.args = ()

        if record.exc_text:
            record.exc_text = self.redact_text(record.exc_text)

        return True


_APP_LOGGER_NAME = "rag_doc_qa"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_SHARED_FILTER = SecretRedactingFilter()


def configure_logging(
    level: str = "INFO",
    secrets: Iterable[str] | None = None,
) -> logging.Logger:
    """Configure application logging with secret redaction on root and app handlers."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    if secrets:
        for secret in secrets:
            _SHARED_FILTER.add_secret(secret)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root_logger.addHandler(handler)

    for handler in root_logger.handlers:
        if _SHARED_FILTER not in handler.filters:
            handler.addFilter(_SHARED_FILTER)

    app_logger = logging.getLogger(_APP_LOGGER_NAME)
    app_logger.setLevel(numeric_level)
    if _SHARED_FILTER not in app_logger.filters:
        app_logger.addFilter(_SHARED_FILTER)

    return app_logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return an application-scoped logger."""
    if not name:
        return logging.getLogger(_APP_LOGGER_NAME)
    if name.startswith(_APP_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{_APP_LOGGER_NAME}.{name}")
