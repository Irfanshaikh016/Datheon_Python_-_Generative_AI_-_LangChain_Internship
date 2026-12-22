"""Shared strict types, evidence wrappers, and ambiguity models for Pydantic V2."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Annotated, Any, Generic, Optional, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    WithJsonSchema,
    model_validator,
)

T = TypeVar("T")

_EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_ISO_DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_strict_text(value: Any) -> str:
    """Ensure value is a genuine string (not int/bool) and strip surrounding whitespace."""
    if not isinstance(value, str):
        raise ValueError("Value must be a string, not a number, boolean, or object.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Text value cannot be empty or whitespace-only.")
    return cleaned


def _validate_strict_iso_date(value: Any) -> date:
    """Parse strict YYYY-MM-DD strings (or date objects), rejecting ambiguous formats and timestamps."""
    if isinstance(value, datetime):
        raise ValueError("Date must be a calendar date (YYYY-MM-DD), not a datetime.")
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise ValueError("Date must be an ISO 8601 string in YYYY-MM-DD format.")
    cleaned = value.strip()
    if not _ISO_DATE_REGEX.match(cleaned):
        raise ValueError(f"Invalid date format '{value}'. Expected YYYY-MM-DD.")
    try:
        return date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date '{value}': {exc}") from exc


def _validate_email(value: str) -> str:
    """Validate basic email address syntax after strict text validation."""
    if not _EMAIL_REGEX.match(value):
        raise ValueError(f"Invalid email format: '{value}'.")
    return value


# Annotated strict reusable types with explicit Gemini-compatible JSON Schema hints
StrictText = Annotated[
    str,
    BeforeValidator(_validate_strict_text),
    WithJsonSchema({"type": "string"}),
]

StrictISODate = Annotated[
    date,
    BeforeValidator(_validate_strict_iso_date),
    WithJsonSchema({"type": "string", "format": "date"}),
]

StrictEmail = Annotated[
    str,
    BeforeValidator(_validate_strict_text),
    AfterValidator(_validate_email),
    WithJsonSchema({"type": "string"}),
]


class StrictBaseModel(BaseModel):
    """Base schema enforcing extra='forbid' across all IntelliExtract models."""

    model_config = ConfigDict(extra="forbid")


class _EvidenceBase(StrictBaseModel):
    """Shared evidence metadata and ambiguity consistency validation."""

    source_quote: Optional[StrictText] = Field(
        default=None,
        description="Exact supporting snippet copied from the source document.",
    )
    is_ambiguous: StrictBool = Field(
        default=False,
        description="True if the source document contains conflicting or unclear evidence for this field.",
    )
    ambiguity_reason: Optional[StrictText] = Field(
        default=None,
        description="Explanation of why this field was flagged as ambiguous.",
    )

    @model_validator(mode="after")
    def check_ambiguity_explanation(self) -> "_EvidenceBase":
        if self.is_ambiguous and not self.ambiguity_reason:
            raise ValueError(
                "ambiguity_reason must be provided when is_ambiguous is True."
            )
        return self


class RequiredEvidence(_EvidenceBase, Generic[T]):
    """Evidence-tracked wrapper for a required (non-null) extracted field."""

    value: T


class AmbiguityIndicator(StrictBaseModel):
    """Document-level ambiguity note for unclear, conflicting, or partial information."""

    field_name: StrictText = Field(
        description="Name of the schema field affected by ambiguity."
    )
    reason: StrictText = Field(
        description="Clear description of the ambiguity or conflicting evidence."
    )
    source_excerpt: Optional[StrictText] = Field(
        default=None,
        description="Relevant text excerpt from the document showing the ambiguity.",
    )
