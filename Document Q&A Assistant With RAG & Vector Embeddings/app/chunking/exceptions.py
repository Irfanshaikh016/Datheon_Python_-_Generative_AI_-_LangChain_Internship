"""Dedicated exceptions for recursive text splitting and chunk management."""

from __future__ import annotations


class ChunkingError(Exception):
    """Base exception for text chunking failures."""


class InvalidChunkConfigError(ChunkingError, ValueError):
    """Raised when chunk_size, chunk_overlap, or separators are invalid."""


class EmptyChunkInputError(ChunkingError, ValueError):
    """Raised when strict mode encounters an empty or whitespace-only document."""
