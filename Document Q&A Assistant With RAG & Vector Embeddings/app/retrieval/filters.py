"""Safe metadata filter validation and ChromaDB `where` clause compilation."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from app.retrieval.exceptions import InvalidMetadataFilterError
from app.retrieval.schemas import RetrievalFilters

_SAFE_KEY_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]+$")


class MetadataFilterBuilder:
    """Validates retrieval filters and compiles safe ChromaDB `where` clauses."""

    @classmethod
    def normalize_filters(
        cls,
        filters: RetrievalFilters | dict[str, Any] | None,
    ) -> RetrievalFilters | None:
        """Validate raw dicts or RetrievalFilters into a normalized RetrievalFilters model."""
        if filters is None:
            return None
        if isinstance(filters, RetrievalFilters):
            return filters
        if isinstance(filters, dict):
            return cls._validate_raw_dict_or_model(filters)
        raise InvalidMetadataFilterError(
            f"filters must be RetrievalFilters, dict, or None; got {type(filters).__name__}."
        )

    @classmethod
    def build_where_clause(
        cls,
        filters: RetrievalFilters | dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Convert validated filters into a ChromaDB `where` dict, or None if unfiltered."""
        normalized = cls.normalize_filters(filters)
        if normalized is None:
            return None

        clauses: list[dict[str, Any]] = []

        if normalized.document_ids:
            clauses.append(
                cls._build_string_match_clause("parent_document_id", normalized.document_ids)
            )

        if normalized.source_filenames:
            clauses.append(
                cls._build_string_match_clause("source_filename", normalized.source_filenames)
            )

        if normalized.extra_metadata:
            for key, value in normalized.extra_metadata.items():
                clauses.append({key: value})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @classmethod
    def _validate_raw_dict_or_model(cls, raw_dict: dict[str, Any]) -> RetrievalFilters:
        if not raw_dict:
            raise InvalidMetadataFilterError(
                "Filter dictionary cannot be empty; pass None for unfiltered retrieval."
            )

        # Reject Chroma operator injection (e.g. {"$where": ...}, {"$ne": ...}) in raw dicts.
        for key in raw_dict:
            if not isinstance(key, str) or key.startswith("$") or not _SAFE_KEY_PATTERN.match(key):
                raise InvalidMetadataFilterError(
                    f"Unsupported or unsafe filter key {key!r}."
                )

        # Allow structured RetrievalFilters keys OR flat primitive key/value filters.
        structured_keys = {"document_ids", "source_filenames", "extra_metadata"}
        if set(raw_dict).issubset(structured_keys):
            try:
                return RetrievalFilters.model_validate(raw_dict)
            except ValidationError as exc:
                raise InvalidMetadataFilterError(f"Invalid retrieval filters: {exc}") from exc

        extra: dict[str, str | int | float | bool] = {}
        for key, value in raw_dict.items():
            if isinstance(value, (str, int, float, bool)):
                extra[key] = value
            else:
                raise InvalidMetadataFilterError(
                    f"Unsupported filter value for '{key}': expected str, int, float, or bool, "
                    f"got {type(value).__name__}."
                )
        try:
            return RetrievalFilters(extra_metadata=extra)
        except ValidationError as exc:
            raise InvalidMetadataFilterError(f"Invalid retrieval filters: {exc}") from exc

    @staticmethod
    def _build_string_match_clause(field: str, values: list[str]) -> dict[str, Any]:
        if len(values) == 1:
            return {field: values[0]}
        return {field: {"$in": values}}
