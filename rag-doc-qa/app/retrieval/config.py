"""Centralized configuration for semantic document retrieval."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import Settings
from app.retrieval.exceptions import InvalidRetrievalConfigError


class RetrievalConfig(BaseModel):
    """Validated retrieval settings controlling top-K, relevance cutoff, and target collection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Maximum number of nearest-neighbor chunks to retrieve per query.",
    )
    max_distance: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Optional maximum Chroma distance threshold. Smaller distances indicate closer "
            "matches; candidates with distance > max_distance are filtered out."
        ),
    )
    collection_name: str = Field(
        default="documents",
        min_length=1,
        description="Target ChromaDB collection name to search.",
    )

    @classmethod
    def from_settings(cls, settings: Settings) -> RetrievalConfig:
        """Build a RetrievalConfig instance from centralized application Settings."""
        try:
            return cls(
                top_k=settings.retrieval_top_k,
                max_distance=settings.retrieval_max_distance,
                collection_name=settings.chroma_collection_name,
            )
        except ValidationError as exc:
            raise InvalidRetrievalConfigError(
                f"Invalid retrieval configuration: {exc}"
            ) from exc
