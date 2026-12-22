"""ChromaDB vector insertion, conflict resolution, rollback, deletion, and record lookup."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import chromadb
from chromadb.errors import InvalidArgumentError
from langchain_core.documents import Document

from app.core.logging import get_logger
from app.schemas.embedding import DocumentEmbeddingResult, EmbeddedChunkRecord
from app.schemas.vectorstore import (
    ConflictPolicy,
    DocumentDeletionResult,
    StoredChunkRecord,
    VectorIndexResult,
)
from app.vectorstore.exceptions import (
    DocumentNotIndexedError,
    DuplicateChunkError,
    DuplicateDocumentError,
    InvalidVectorRecordError,
    PartialInsertionError,
    VectorDimensionMismatchError,
    VectorPersistenceError,
)

logger = get_logger("vectorstore.repository")


@dataclass(frozen=True, slots=True)
class _PreparedVectorEntry:
    chunk_id: str
    parent_document_id: str
    content_sha256: str | None
    document_text: str
    embedding: list[float]
    dimension: int
    metadata: dict[str, str | int | float | bool]


def sanitize_metadata_for_chroma(
    metadata: dict[str, Any],
) -> dict[str, str | int | float | bool]:
    """Convert chunk metadata into ChromaDB-compatible primitive key-value pairs."""
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        str_key = str(key)
        if isinstance(value, bool):
            cleaned[str_key] = value
        elif isinstance(value, (str, int, float)):
            cleaned[str_key] = value
        elif isinstance(value, Enum):
            cleaned[str_key] = str(value.value)
        elif isinstance(value, Path):
            cleaned[str_key] = str(value)
        else:
            cleaned[str_key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return cleaned


class ChromaVectorRepository:
    """Handles validated batch persistence, conflict safety, and deletion on a Chroma collection."""

    def insert_embedded_chunks(
        self,
        collection: chromadb.Collection,
        chunks: Sequence[Document],
        embedding_result: DocumentEmbeddingResult,
        *,
        batch_size: int = 100,
        conflict_policy: ConflictPolicy = ConflictPolicy.REJECT,
    ) -> VectorIndexResult:
        """Persist pre-computed chunk embeddings and texts into *collection*."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        entries = self._prepare_entries(chunks, embedding_result)
        incoming_dim = entries[0].dimension
        self._validate_collection_dimension(collection, incoming_dim)

        entries_to_insert, skipped_ids, replaced_count = self._resolve_conflicts(
            collection,
            entries,
            conflict_policy=conflict_policy,
        )

        if not entries_to_insert:
            logger.info(
                "Skipped all %d duplicate chunk(s) in collection '%s' (policy=%s).",
                len(skipped_ids),
                collection.name,
                conflict_policy.value,
            )
            return VectorIndexResult(
                collection_name=collection.name,
                conflict_policy=conflict_policy,
                inserted_count=0,
                skipped_count=len(skipped_ids),
                replaced_count=replaced_count,
                batch_count=0,
                dimension=incoming_dim,
                inserted_chunk_ids=[],
                skipped_chunk_ids=skipped_ids,
                parent_document_ids=sorted({e.parent_document_id for e in entries}),
            )

        batches = [
            entries_to_insert[start : start + batch_size]
            for start in range(0, len(entries_to_insert), batch_size)
        ]
        inserted_ids: list[str] = []

        for batch_idx, batch in enumerate(batches):
            batch_ids = [item.chunk_id for item in batch]
            try:
                collection.add(
                    ids=batch_ids,
                    documents=[item.document_text for item in batch],
                    embeddings=[item.embedding for item in batch],
                    metadatas=[item.metadata for item in batch],
                )
                inserted_ids.extend(batch_ids)
            except Exception as exc:
                if not inserted_ids and self._is_dimension_error(exc):
                    raise VectorDimensionMismatchError(
                        f"Vector dimension mismatch for collection '{collection.name}': {exc}"
                    ) from exc

                if inserted_ids:
                    rolled_back = self._rollback_ids(collection, inserted_ids)
                    raise PartialInsertionError(
                        f"Partial insertion failure on batch {batch_idx} of {len(batches)} "
                        f"({len(inserted_ids)} record(s) rolled back={rolled_back}): {exc}",
                        failed_batch_index=batch_idx,
                        inserted_ids_before_failure=inserted_ids,
                        rolled_back=rolled_back,
                    ) from exc

                raise VectorPersistenceError(
                    f"Failed to insert batch {batch_idx} into collection '{collection.name}': {exc}"
                ) from exc

        parent_ids = sorted({e.parent_document_id for e in entries_to_insert})
        logger.info(
            "Persisted %d chunk vector(s) to collection '%s' (batches=%d, replaced=%d, skipped=%d, dimension=%d).",
            len(inserted_ids),
            collection.name,
            len(batches),
            replaced_count,
            len(skipped_ids),
            incoming_dim,
        )

        return VectorIndexResult(
            collection_name=collection.name,
            conflict_policy=conflict_policy,
            inserted_count=len(inserted_ids),
            skipped_count=len(skipped_ids),
            replaced_count=replaced_count,
            batch_count=len(batches),
            dimension=incoming_dim,
            inserted_chunk_ids=inserted_ids,
            skipped_chunk_ids=skipped_ids,
            parent_document_ids=parent_ids,
        )

    def delete_document(
        self,
        collection: chromadb.Collection,
        parent_document_id: str,
        *,
        missing_ok: bool = True,
    ) -> DocumentDeletionResult:
        """Delete all stored chunks and vectors belonging to *parent_document_id*."""
        if not isinstance(parent_document_id, str) or not parent_document_id.strip():
            raise InvalidVectorRecordError("parent_document_id must be a non-empty string.")

        doc_id = parent_document_id.strip()
        try:
            existing = collection.get(
                where={"parent_document_id": doc_id},
                include=[],
            )
            matching_ids = list(existing.get("ids") or [])
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to query document '{doc_id}' prior to deletion: {exc}"
            ) from exc

        if not matching_ids:
            if not missing_ok:
                raise DocumentNotIndexedError(
                    f"Document '{doc_id}' does not exist in collection '{collection.name}'."
                )
            logger.info(
                "No stored vectors found for document '%s' in collection '%s'.",
                doc_id,
                collection.name,
            )
            return DocumentDeletionResult(
                collection_name=collection.name,
                parent_document_id=doc_id,
                deleted=False,
                deleted_chunk_count=0,
                deleted_chunk_ids=[],
            )

        try:
            collection.delete(ids=matching_ids)
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to delete document '{doc_id}' from collection '{collection.name}': {exc}"
            ) from exc

        logger.info(
            "Deleted %d chunk vector(s) for document '%s' from collection '%s'.",
            len(matching_ids),
            doc_id,
            collection.name,
        )
        return DocumentDeletionResult(
            collection_name=collection.name,
            parent_document_id=doc_id,
            deleted=True,
            deleted_chunk_count=len(matching_ids),
            deleted_chunk_ids=matching_ids,
        )

    def get_document_chunks(
        self,
        collection: chromadb.Collection,
        parent_document_id: str,
        *,
        include_embeddings: bool = True,
    ) -> list[StoredChunkRecord]:
        """Inspect stored records for *parent_document_id* using exact metadata lookup."""
        if not isinstance(parent_document_id, str) or not parent_document_id.strip():
            raise InvalidVectorRecordError("parent_document_id must be a non-empty string.")

        include = ["documents", "metadatas"]
        if include_embeddings:
            include.append("embeddings")

        try:
            raw = collection.get(
                where={"parent_document_id": parent_document_id.strip()},
                include=include,
            )
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to inspect document '{parent_document_id}' in '{collection.name}': {exc}"
            ) from exc

        return self._to_stored_records(raw, include_embeddings=include_embeddings)

    def get_chunks_by_ids(
        self,
        collection: chromadb.Collection,
        chunk_ids: Sequence[str],
        *,
        include_embeddings: bool = True,
    ) -> list[StoredChunkRecord]:
        """Inspect stored records by exact chunk IDs."""
        if not chunk_ids:
            return []

        include = ["documents", "metadatas"]
        if include_embeddings:
            include.append("embeddings")

        try:
            raw = collection.get(ids=list(chunk_ids), include=include)
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to fetch chunk IDs from '{collection.name}': {exc}"
            ) from exc

        return self._to_stored_records(raw, include_embeddings=include_embeddings)

    @staticmethod
    def _prepare_entries(
        chunks: Sequence[Document],
        embedding_result: DocumentEmbeddingResult,
    ) -> list[_PreparedVectorEntry]:
        if not chunks:
            raise InvalidVectorRecordError("Cannot insert an empty chunk sequence.")
        if len(chunks) != len(embedding_result.records):
            raise InvalidVectorRecordError(
                f"Chunk count ({len(chunks)}) does not match embedded record count "
                f"({len(embedding_result.records)})."
            )

        entries: list[_PreparedVectorEntry] = []
        seen_chunk_ids: set[str] = set()
        expected_dim = embedding_result.dimension

        for idx, (chunk, record) in enumerate(zip(chunks, embedding_result.records)):
            if not isinstance(chunk, Document):
                raise InvalidVectorRecordError(
                    f"Chunk at index {idx} must be a LangChain Document."
                )
            if not isinstance(record, EmbeddedChunkRecord):
                raise InvalidVectorRecordError(
                    f"Record at index {idx} must be an EmbeddedChunkRecord."
                )

            text = chunk.page_content or ""
            if not text.strip():
                raise InvalidVectorRecordError(
                    f"Chunk '{record.chunk_id}' has empty or whitespace-only text."
                )
            if len(text) != record.text_char_count:
                raise InvalidVectorRecordError(
                    f"Text length mismatch for chunk '{record.chunk_id}': "
                    f"chunk has {len(text)} chars, embedding record expects {record.text_char_count}."
                )

            chunk_meta_id = chunk.metadata.get("chunk_id")
            if isinstance(chunk_meta_id, str) and chunk_meta_id.strip():
                if chunk_meta_id.strip() != record.chunk_id:
                    raise InvalidVectorRecordError(
                        f"Chunk ID mismatch at index {idx}: chunk metadata has "
                        f"'{chunk_meta_id}', embedding record has '{record.chunk_id}'."
                    )

            if record.chunk_id in seen_chunk_ids:
                raise DuplicateChunkError(
                    f"Duplicate chunk_id '{record.chunk_id}' within the same insertion batch."
                )
            seen_chunk_ids.add(record.chunk_id)

            if record.dimension != expected_dim:
                raise VectorDimensionMismatchError(
                    f"Chunk '{record.chunk_id}' embedding dimension {record.dimension} "
                    f"does not match batch dimension {expected_dim}."
                )

            merged_meta = {**dict(chunk.metadata), **dict(record.metadata)}
            parent_doc_id = (
                record.parent_document_id
                or merged_meta.get("parent_document_id")
                or merged_meta.get("document_id")
            )
            if not isinstance(parent_doc_id, str) or not parent_doc_id.strip():
                raise InvalidVectorRecordError(
                    f"Chunk '{record.chunk_id}' is missing required 'parent_document_id' "
                    "(or 'document_id') metadata for document traceability."
                )
            parent_doc_id = parent_doc_id.strip()

            merged_meta["chunk_id"] = record.chunk_id
            merged_meta["parent_document_id"] = parent_doc_id
            merged_meta.setdefault("document_id", parent_doc_id)

            sanitized_meta = sanitize_metadata_for_chroma(merged_meta)
            raw_sha = sanitized_meta.get("content_sha256")
            content_sha256 = raw_sha if isinstance(raw_sha, str) and raw_sha else None

            entries.append(
                _PreparedVectorEntry(
                    chunk_id=record.chunk_id,
                    parent_document_id=parent_doc_id,
                    content_sha256=content_sha256,
                    document_text=text,
                    embedding=list(record.embedding),
                    dimension=record.dimension,
                    metadata=sanitized_meta,
                )
            )

        return entries

    @staticmethod
    def _validate_collection_dimension(
        collection: chromadb.Collection,
        incoming_dim: int,
    ) -> None:
        if collection.count() == 0:
            return
        sample = collection.get(limit=1, include=["embeddings"])
        embeddings = sample.get("embeddings")
        if embeddings is not None and len(embeddings) > 0:
            existing_dim = len(embeddings[0])
            if existing_dim != incoming_dim:
                raise VectorDimensionMismatchError(
                    f"Collection '{collection.name}' expects {existing_dim}-dimensional "
                    f"embeddings, received {incoming_dim}."
                )

    def _resolve_conflicts(
        self,
        collection: chromadb.Collection,
        entries: list[_PreparedVectorEntry],
        *,
        conflict_policy: ConflictPolicy,
    ) -> tuple[list[_PreparedVectorEntry], list[str], int]:
        if collection.count() == 0:
            return entries, [], 0

        existing_chunk_ids = self._find_existing_chunk_ids(
            collection,
            [e.chunk_id for e in entries],
        )
        existing_doc_ids = self._find_existing_ids_by_field(
            collection,
            field="parent_document_id",
            values={e.parent_document_id for e in entries},
        )
        existing_sha_ids = self._find_existing_ids_by_field(
            collection,
            field="content_sha256",
            values={e.content_sha256 for e in entries if e.content_sha256},
        )

        if conflict_policy == ConflictPolicy.REJECT:
            if existing_doc_ids:
                raise DuplicateDocumentError(
                    f"Document ID(s) already indexed in collection '{collection.name}': "
                    f"{sorted(existing_doc_ids)}."
                )
            if existing_sha_ids:
                raise DuplicateDocumentError(
                    f"Document(s) with matching content SHA-256 already exist in "
                    f"collection '{collection.name}'."
                )
            if existing_chunk_ids:
                raise DuplicateChunkError(
                    f"Chunk ID(s) already exist in collection '{collection.name}': "
                    f"{sorted(existing_chunk_ids)[:5]}."
                )
            return entries, [], 0

        if conflict_policy == ConflictPolicy.SKIP_EXISTING:
            to_insert: list[_PreparedVectorEntry] = []
            skipped: list[str] = []
            for entry in entries:
                has_conflict = (
                    entry.chunk_id in existing_chunk_ids
                    or entry.parent_document_id in existing_doc_ids
                    or (
                        entry.content_sha256 is not None
                        and entry.content_sha256 in existing_sha_ids
                    )
                )
                if has_conflict:
                    skipped.append(entry.chunk_id)
                else:
                    to_insert.append(entry)
            return to_insert, skipped, 0

        # ConflictPolicy.REPLACE: remove all stale chunks tied to incoming doc IDs, SHA-256, or chunk IDs.
        ids_to_delete: set[str] = set(existing_chunk_ids)
        for doc_id in existing_doc_ids:
            ids_to_delete.update(existing_doc_ids[doc_id])
        for sha in existing_sha_ids:
            ids_to_delete.update(existing_sha_ids[sha])

        replaced_count = len(ids_to_delete)
        if ids_to_delete:
            collection.delete(ids=sorted(ids_to_delete))
            logger.info(
                "Removed %d stale chunk(s) from '%s' prior to re-indexing.",
                replaced_count,
                collection.name,
            )
        return entries, [], replaced_count

    @staticmethod
    def _find_existing_chunk_ids(
        collection: chromadb.Collection,
        chunk_ids: Sequence[str],
    ) -> set[str]:
        if not chunk_ids:
            return set()
        result = collection.get(ids=list(chunk_ids), include=[])
        return set(result.get("ids") or [])

    @staticmethod
    def _find_existing_ids_by_field(
        collection: chromadb.Collection,
        *,
        field: str,
        values: set[str],
    ) -> dict[str, list[str]]:
        matches: dict[str, list[str]] = {}
        for value in sorted(values):
            res = collection.get(where={field: value}, include=[])
            found_ids = list(res.get("ids") or [])
            if found_ids:
                matches[value] = found_ids
        return matches

    @staticmethod
    def _rollback_ids(collection: chromadb.Collection, ids: Sequence[str]) -> bool:
        try:
            collection.delete(ids=list(ids))
            return True
        except Exception as rollback_exc:  # pragma: no cover - defensive cleanup
            logger.error(
                "Rollback failed for %d inserted chunk(s) in '%s': %s",
                len(ids),
                collection.name,
                rollback_exc,
            )
            return False

    @staticmethod
    def _is_dimension_error(exc: Exception) -> bool:
        return isinstance(exc, InvalidArgumentError) and "dimension" in str(exc).lower()

    @staticmethod
    def _to_stored_records(
        raw: dict[str, Any],
        *,
        include_embeddings: bool,
    ) -> list[StoredChunkRecord]:
        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []
        embeddings = raw.get("embeddings")

        records: list[StoredChunkRecord] = []
        for idx, chunk_id in enumerate(ids):
            text = documents[idx] if idx < len(documents) and documents[idx] is not None else ""
            meta = dict(metadatas[idx]) if idx < len(metadatas) and metadatas[idx] else {}
            parent_id = meta.get("parent_document_id") or meta.get("document_id")

            vector_list: list[float] | None = None
            dim: int | None = None
            if include_embeddings and embeddings is not None and idx < len(embeddings):
                vector_list = [float(v) for v in embeddings[idx]]
                dim = len(vector_list)

            records.append(
                StoredChunkRecord(
                    chunk_id=str(chunk_id),
                    parent_document_id=str(parent_id) if parent_id is not None else None,
                    page_content=str(text),
                    metadata=meta,
                    embedding=vector_list,
                    dimension=dim,
                )
            )
        return records
