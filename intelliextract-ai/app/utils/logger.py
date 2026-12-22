"""Structured logging utilities with automatic sensitive-data redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

_REDACTED = "[REDACTED]"

# Patterns for secrets that must never appear in logs
_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),  # Google / Gemini API keys
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),  # OpenAI-style keys
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]+"),
]

# Context field names whose values must always be redacted
_SENSITIVE_FIELD_NAMES = {
    "api_key",
    "gemini_api_key",
    "authorization",
    "secret",
    "password",
    "token",
    "document_text",
    "raw_text",
    "prompt",
    "email",
    "phone",
    "phone_number",
    "full_name",
}


def redact_text(value: str) -> str:
    """Mask known API key or bearer-token patterns inside a string."""
    masked = value
    for pattern in _SECRET_PATTERNS:
        if pattern.pattern.startswith("(?i)(bearer"):
            masked = pattern.sub(rf"\1{_REDACTED}", masked)
        else:
            masked = pattern.sub(_REDACTED, masked)
    return masked


def sanitize_context(context: dict[str, Any]) -> dict[str, Any]:
    """Recursively redact sensitive keys and secret patterns in log context."""
    sanitized: dict[str, Any] = {}
    for key, value in context.items():
        if key.lower() in _SENSITIVE_FIELD_NAMES:
            sanitized[key] = _REDACTED
        elif isinstance(value, dict):
            sanitized[key] = sanitize_context(value)
        elif isinstance(value, str):
            sanitized[key] = redact_text(value)
        else:
            sanitized[key] = value
    return sanitized


class SensitiveDataFilter(logging.Filter):
    """Logging filter that scrubs secrets from log messages and extra context."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_text(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = sanitize_context(record.args)

        context = getattr(record, "context", None)
        if isinstance(context, dict):
            record.context = sanitize_context(context)
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as single-line JSON with UTC timestamps and context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        context = getattr(record, "context", None)
        if isinstance(context, dict) and context:
            payload["context"] = context
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Configure and return a structured logger with redaction enabled."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter())
        handler.addFilter(SensitiveDataFilter())
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            handler.setLevel(numeric_level)

    return logger


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    **context: Any,
) -> None:
    """Emit a structured log record with sanitized key-value context."""
    logger.log(level, message, extra={"context": sanitize_context(context)})
