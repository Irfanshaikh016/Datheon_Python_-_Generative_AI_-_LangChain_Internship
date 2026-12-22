"""Reusable recursive text splitting and chunk metadata management service."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.chunking.exceptions import EmptyChunkInputError, InvalidChunkConfigError
from app.schemas.chunk import ChunkingConfig, ChunkingResult, ChunkMetadata

logger = get_logger("chunking")


class TextChunkerService:
    """Splits LangChain Documents into structured, traceable, non-empty chunks."""

    def __init__(
        self,
        config: ChunkingConfig | None = None,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        separators: Sequence[str] | None = None,
        settings: Settings | None = None,
    ) -> None:
        base_config = self._resolve_base_config(config=config, settings=settings)
        overrides: dict[str, Any] = {}
        if chunk_size is not None:
            overrides["chunk_size"] = chunk_size
        if chunk_overlap is not None:
            overrides["chunk_overlap"] = chunk_overlap
        if separators is not None:
            overrides["separators"] = tuple(separators)

        try:
            self.config = (
                base_config.model_copy(update=overrides)
                if overrides
                else base_config
            )
            # Re-validate after model_copy because Pydantic model_copy skips validators.
            self.config = ChunkingConfig.model_validate(self.config.model_dump())
        except ValidationError as exc:
            raise InvalidChunkConfigError(f"Invalid chunking configuration: {exc}") from exc

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=list(self.config.separators),
            keep_separator=self.config.keep_separator,
            strip_whitespace=self.config.strip_whitespace,
            add_start_index=self.config.add_start_index,
        )

    @staticmethod
    def _resolve_base_config(
        *,
        config: ChunkingConfig | None,
        settings: Settings | None,
    ) -> ChunkingConfig:
        if config is not None:
            return config
        active_settings = settings or get_settings()
        return ChunkingConfig(
            chunk_size=active_settings.chunk_size,
            chunk_overlap=active_settings.chunk_overlap,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> TextChunkerService:
        """Construct a TextChunkerService from centralized application Settings."""
        return cls(settings=settings)

    def with_config(self, **overrides: Any) -> TextChunkerService:
        """Return a new TextChunkerService instance with adjusted chunking parameters."""
        try:
            updated = ChunkingConfig.model_validate(
                {**self.config.model_dump(), **overrides}
            )
        except ValidationError as exc:
            raise InvalidChunkConfigError(f"Invalid chunking configuration: {exc}") from exc
        return TextChunkerService(config=updated)

    def split_document(
        self,
        document: Document,
        *,
        raise_on_empty: bool = False,
    ) -> list[Document]:
        """Split a single LangChain Document into structured chunk Documents."""
        if not isinstance(document, Document):
            raise TypeError(f"Expected langchain_core.documents.Document, got {type(document).__name__}.")
        return self.split_documents([document], raise_on_empty=raise_on_empty)

    def split_documents(
        self,
        documents: Sequence[Document],
        *,
        raise_on_empty: bool = False,
    ) -> list[Document]:
        """Split multiple LangChain Documents into structured, traceable chunk Documents."""
        return self.split_documents_structured(
            documents,
            raise_on_empty=raise_on_empty,
        ).chunks

    def split_documents_structured(
        self,
        documents: Sequence[Document],
        *,
        raise_on_empty: bool = False,
    ) -> ChunkingResult:
        """Split multiple Documents and return structured chunks plus batch statistics."""
        if not documents:
            return ChunkingResult(
                chunks=[],
                total_input_documents=0,
                total_chunks=0,
                skipped_empty_documents=0,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )

        doc_chunk_counters: Counter[str] = Counter()
        seen_chunk_ids: set[str] = set()
        pending_entries: list[tuple[str, dict[str, Any], str]] = []
        skipped_empty = 0

        for input_idx, doc in enumerate(documents):
            if not isinstance(doc, Document):
                raise TypeError(
                    f"Document at index {input_idx} must be a LangChain Document, "
                    f"got {type(doc).__name__}."
                )

            raw_text = doc.page_content or ""
            if not raw_text.strip():
                source_label = doc.metadata.get("resolved_filename") or doc.metadata.get("source") or f"index={input_idx}"
                if raise_on_empty:
                    raise EmptyChunkInputError(
                        f"Cannot chunk empty document ({source_label})."
                    )
                logger.warning("Skipping empty document during chunking (%s).", source_label)
                skipped_empty += 1
                continue

            parent_doc_id = self._resolve_parent_document_id(doc.metadata)
            # Copy input Document metadata so caller objects are never mutated.
            safe_input_doc = Document(page_content=raw_text, metadata=dict(doc.metadata))
            split_docs = self._splitter.split_documents([safe_input_doc])

            page_chunk_idx = 0
            for raw_chunk in split_docs:
                chunk_text = raw_chunk.page_content
                if not chunk_text or not chunk_text.strip():
                    continue

                doc_chunk_idx = doc_chunk_counters[parent_doc_id]
                doc_chunk_counters[parent_doc_id] += 1

                chunk_id = self._allocate_unique_chunk_id(
                    parent_doc_id,
                    doc_chunk_idx,
                    seen_chunk_ids,
                )

                merged_meta = self._build_raw_chunk_metadata(
                    source_meta=raw_chunk.metadata,
                    chunk_id=chunk_id,
                    parent_document_id=parent_doc_id,
                    doc_chunk_index=doc_chunk_idx,
                    page_chunk_index=page_chunk_idx,
                    chunk_text=chunk_text,
                )
                pending_entries.append((chunk_text, merged_meta, parent_doc_id))
                page_chunk_idx += 1

        final_chunks: list[Document] = []
        for chunk_text, meta, parent_doc_id in pending_entries:
            meta["total_document_chunks"] = doc_chunk_counters[parent_doc_id]
            validated_meta = ChunkMetadata(**meta)
            final_chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata=validated_meta.model_dump(mode="json"),
                )
            )

        logger.info(
            "Chunked %d document(s) into %d chunk(s) (chunk_size=%d, chunk_overlap=%d, skipped_empty=%d).",
            len(documents),
            len(final_chunks),
            self.config.chunk_size,
            self.config.chunk_overlap,
            skipped_empty,
        )

        return ChunkingResult(
            chunks=final_chunks,
            total_input_documents=len(documents),
            total_chunks=len(final_chunks),
            skipped_empty_documents=skipped_empty,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

    @staticmethod
    def _resolve_parent_document_id(metadata: dict[str, Any]) -> str:
        existing_id = metadata.get("document_id")
        if isinstance(existing_id, str) and existing_id.strip():
            return existing_id.strip()
        return uuid4().hex

    @staticmethod
    def _allocate_unique_chunk_id(
        parent_doc_id: str,
        doc_chunk_index: int,
        seen_ids: set[str],
    ) -> str:
        candidate = f"{parent_doc_id}:c{doc_chunk_index}"
        if candidate in seen_ids:
            candidate = f"{parent_doc_id}:c{doc_chunk_index}:{uuid4().hex[:8]}"
        seen_ids.add(candidate)
        return candidate

    def _build_raw_chunk_metadata(
        self,
        *,
        source_meta: dict[str, Any],
        chunk_id: str,
        parent_document_id: str,
        doc_chunk_index: int,
        page_chunk_index: int,
        chunk_text: str,
    ) -> dict[str, Any]:
        meta = dict(source_meta)
        meta["chunk_id"] = chunk_id
        meta["parent_document_id"] = parent_document_id
        meta["document_id"] = parent_document_id
        meta["chunk_index"] = doc_chunk_index
        meta["page_chunk_index"] = page_chunk_index
        meta["chunk_char_count"] = len(chunk_text)
        meta["chunk_size_config"] = self.config.chunk_size
        meta["chunk_overlap_config"] = self.config.chunk_overlap

        raw_page = meta.get("page")
        if isinstance(raw_page, int) and raw_page >= 0 and "page_number" not in meta:
            meta["page_number"] = raw_page + 1

        raw_start = meta.get("start_index")
        if isinstance(raw_start, int) and raw_start < 0:
            meta["start_index"] = None

        return meta
