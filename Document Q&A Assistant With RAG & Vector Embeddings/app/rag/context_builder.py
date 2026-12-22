"""Context assembly from retrieved chunks with provenance, deduplication, and size limits."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.rag.exceptions import ContextConstructionError
from app.schemas.retrieval import RetrievedChunk

_DELIMITER_ESCAPE_RE = re.compile(
    r"</?\s*(?:UNTRUSTED_DOCUMENT_CONTEXT|USER_QUESTION)\s*>|\[/?CHUNK[^\]]*\]",
    re.IGNORECASE,
)


def neutralize_context_delimiters(text: str) -> str:
    """Escape prompt-boundary tags embedded inside untrusted document text."""
    return _DELIMITER_ESCAPE_RE.sub("[ESCAPED_CONTEXT_TAG]", text)


@dataclass(frozen=True, slots=True)
class BuiltContext:
    """Assembled context payload and lookup index for citation verification."""

    formatted_context: str
    included_chunks: list[RetrievedChunk]
    chunks_by_id: dict[str, RetrievedChunk]
    total_chars: int
    truncated: bool


class ContextBuilder:
    """Builds bounded, deduplicated, provenance-preserving LLM context from retrieved chunks."""

    def __init__(self, *, max_context_chars: int = 12000) -> None:
        if max_context_chars < 100:
            raise ContextConstructionError(
                f"max_context_chars must be >= 100, got {max_context_chars}."
            )
        self.max_context_chars = max_context_chars

    def build(
        self,
        chunks: Sequence[RetrievedChunk],
        *,
        max_context_chars: int | None = None,
    ) -> BuiltContext:
        """Assemble *chunks* into formatted context respecting *max_context_chars*."""
        budget = max_context_chars if max_context_chars is not None else self.max_context_chars
        if budget < 100:
            raise ContextConstructionError(
                f"max_context_chars must be >= 100, got {budget}."
            )

        if not chunks:
            return BuiltContext(
                formatted_context="",
                included_chunks=[],
                chunks_by_id={},
                total_chars=0,
                truncated=False,
            )

        deduped = self._deduplicate_chunks(chunks)
        blocks: list[str] = []
        included: list[RetrievedChunk] = []
        chunks_by_id: dict[str, RetrievedChunk] = {}
        current_chars = 0
        truncated = False

        for chunk in deduped:
            formatted_block = self._format_chunk_block(chunk)
            separator_len = 2 if blocks else 0
            projected_len = current_chars + separator_len + len(formatted_block)

            if projected_len <= budget:
                blocks.append(formatted_block)
                included.append(chunk)
                chunks_by_id[chunk.chunk_id] = chunk
                current_chars = projected_len
                continue

            # If even the top-ranked chunk exceeds the budget, fit a truncated prefix of it
            # rather than returning empty context when evidence actually exists.
            if not blocks:
                truncated_block = self._fit_first_chunk_to_budget(chunk, budget=budget)
                if truncated_block is not None:
                    blocks.append(truncated_block)
                    included.append(chunk)
                    chunks_by_id[chunk.chunk_id] = chunk
                    current_chars = len(truncated_block)

            truncated = True
            break

        assembled = "\n\n".join(blocks)
        return BuiltContext(
            formatted_context=assembled,
            included_chunks=included,
            chunks_by_id=chunks_by_id,
            total_chars=len(assembled),
            truncated=truncated,
        )

    @staticmethod
    def _deduplicate_chunks(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Remove duplicate chunk IDs or identical (source, page, normalized content) entries."""
        seen_ids: set[str] = set()
        seen_fingerprints: set[tuple[str, int | None, str]] = set()
        unique: list[RetrievedChunk] = []

        for chunk in chunks:
            if chunk.chunk_id in seen_ids:
                continue
            source_name = chunk.resolved_filename or chunk.source_filename or "unknown"
            normalized_text = " ".join(chunk.content.split())
            fingerprint = (source_name, chunk.page, normalized_text)
            if fingerprint in seen_fingerprints:
                continue
            seen_ids.add(chunk.chunk_id)
            seen_fingerprints.add(fingerprint)
            unique.append(chunk)

        return unique

    @staticmethod
    def _format_chunk_block(chunk: RetrievedChunk, *, content_override: str | None = None) -> str:
        source_label = chunk.resolved_filename or chunk.source_filename or "unknown"
        page_str = str(chunk.page_number) if chunk.page_number is not None else "unavailable"
        doc_id = chunk.parent_document_id or "unknown"
        body = neutralize_context_delimiters(
            content_override if content_override is not None else chunk.content.strip()
        )
        return (
            f'[CHUNK id="{chunk.chunk_id}" source="{source_label}" '
            f'page="{page_str}" doc_id="{doc_id}"]\n'
            f"{body}\n"
            f"[/CHUNK]"
        )

    def _fit_first_chunk_to_budget(
        self,
        chunk: RetrievedChunk,
        *,
        budget: int,
    ) -> str | None:
        empty_shell = self._format_chunk_block(chunk, content_override="")
        overhead = len(empty_shell)
        ellipsis = "..."
        available_for_text = budget - overhead - len(ellipsis)
        if available_for_text <= 10:
            raise ContextConstructionError(
                f"max_context_chars ({budget}) is too small to fit even the chunk metadata header."
            )
        safe_body = neutralize_context_delimiters(chunk.content.strip())
        clipped = safe_body[:available_for_text].rstrip() + ellipsis
        return self._format_chunk_block(chunk, content_override=clipped)
