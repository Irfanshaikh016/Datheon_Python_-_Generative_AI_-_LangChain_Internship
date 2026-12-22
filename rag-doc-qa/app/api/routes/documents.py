"""Document upload, listing, and deletion endpoints."""

from __future__ import annotations

import threading
from collections import OrderedDict

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.dependencies import (
    get_app_settings,
    get_document_loader_service,
    get_embedding_service,
    get_text_chunker_service,
    get_vectorstore_lock,
    get_vectorstore_service,
)
from app.chunking import TextChunkerService
from app.core.config import Settings
from app.core.logging import get_logger
from app.document_loader import DocumentLoaderService, EmptyDocumentError, FileSizeExceededError
from app.embeddings import GeminiEmbeddingService
from app.schemas.api import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentUploadResponse,
    UploadedDocumentSummary,
)
from app.schemas.document import UploadedDocumentInput
from app.schemas.vectorstore import ConflictPolicy
from app.vectorstore import ChromaVectorStoreService

router = APIRouter(prefix="/documents", tags=["Documents"])
logger = get_logger("api.documents")

_READ_CHUNK_BYTES = 64 * 1024


async def _read_upload_bounded(
    upload_file: UploadFile,
    *,
    max_bytes: int,
) -> UploadedDocumentInput:
    """Stream UploadFile in bounded chunks so oversized payloads fail fast with 413."""
    filename = upload_file.filename or ""
    chunks: list[bytes] = []
    total_size = 0

    while True:
        part = await upload_file.read(_READ_CHUNK_BYTES)
        if not part:
            break
        total_size += len(part)
        if total_size > max_bytes:
            raise FileSizeExceededError(
                f"Uploaded file '{filename or 'unknown'}' exceeds maximum allowed size of "
                f"{max_bytes} bytes.",
                filename=filename or None,
            )
        chunks.append(part)

    content = b"".join(chunks)
    if len(content) == 0:
        raise EmptyDocumentError(
            f"Uploaded file '{filename or 'unknown'}' is empty (0 bytes).",
            filename=filename or None,
        )

    return UploadedDocumentInput(
        filename=filename,
        content=content,
        content_type=upload_file.content_type,
    )


def _ingest_uploads_sync(
    *,
    payloads: list[UploadedDocumentInput],
    conflict_policy: ConflictPolicy,
    loader: DocumentLoaderService,
    chunker: TextChunkerService,
    embedding_service: GeminiEmbeddingService,
    vectorstore_service: ChromaVectorStoreService,
    vectorstore_lock: threading.RLock,
) -> DocumentUploadResponse:
    """Run existing Phases 2-5 pipeline synchronously inside worker thread."""
    loaded_docs = loader.load_uploads(payloads)
    chunks = chunker.split_documents(loaded_docs)
    embedding_result = embedding_service.embed_chunks(chunks)

    with vectorstore_lock:
        index_result = vectorstore_service.store_embedded_chunks(
            chunks,
            embedding_result,
            conflict_policy=conflict_policy,
        )

    skipped_set = set(index_result.skipped_chunk_ids)
    grouped: OrderedDict[str, dict[str, object]] = OrderedDict()

    for chunk in chunks:
        meta = chunk.metadata
        doc_id = str(meta.get("parent_document_id") or meta.get("document_id"))
        entry = grouped.get(doc_id)
        if entry is None:
            entry = {
                "document_id": doc_id,
                "source_filename": str(meta.get("source_filename") or "unknown"),
                "resolved_filename": str(
                    meta.get("resolved_filename") or meta.get("source_filename") or "unknown"
                ),
                "file_type": str(meta.get("file_type") or "unknown"),
                "pages": set(),
                "chunk_count": 0,
                "skipped_chunks": 0,
            }
            grouped[doc_id] = entry

        pages_set = entry["pages"]
        assert isinstance(pages_set, set)
        pages_set.add(meta.get("page", 0))
        entry["chunk_count"] = int(entry["chunk_count"]) + 1  # type: ignore[arg-type]
        if str(meta.get("chunk_id")) in skipped_set:
            entry["skipped_chunks"] = int(entry["skipped_chunks"]) + 1  # type: ignore[arg-type]

    summaries: list[UploadedDocumentSummary] = []
    for entry in grouped.values():
        pages_set = entry["pages"]
        assert isinstance(pages_set, set)
        chunk_count = int(entry["chunk_count"])  # type: ignore[arg-type]
        skipped_chunks = int(entry["skipped_chunks"])  # type: ignore[arg-type]
        summaries.append(
            UploadedDocumentSummary(
                document_id=str(entry["document_id"]),
                source_filename=str(entry["source_filename"]),
                resolved_filename=str(entry["resolved_filename"]),
                file_type=str(entry["file_type"]),
                page_count=max(1, len(pages_set)),
                chunk_count=chunk_count,
                status="skipped" if skipped_chunks == chunk_count else "indexed",
            )
        )

    return DocumentUploadResponse(
        collection_name=index_result.collection_name,
        conflict_policy=conflict_policy,
        total_files_processed=len(summaries),
        total_chunks_indexed=index_result.inserted_count,
        total_chunks_skipped=index_result.skipped_count,
        total_chunks_replaced=index_result.replaced_count,
        documents=summaries,
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and Index Documents",
    description="Upload one or more PDF/TXT documents, chunk them, generate Gemini embeddings, and store vectors in ChromaDB.",
)
async def upload_documents(
    files: list[UploadFile] = File(..., description="One or more PDF or TXT documents."),
    conflict_policy: ConflictPolicy = Query(
        default=ConflictPolicy.REJECT,
        description="Conflict handling policy when document or chunk IDs already exist.",
    ),
    settings: Settings = Depends(get_app_settings),
    loader: DocumentLoaderService = Depends(get_document_loader_service),
    chunker: TextChunkerService = Depends(get_text_chunker_service),
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vectorstore_service: ChromaVectorStoreService = Depends(get_vectorstore_service),
    vectorstore_lock: threading.RLock = Depends(get_vectorstore_lock),
) -> DocumentUploadResponse:
    """Validate, load, chunk, embed, and persist uploaded PDF/TXT documents."""
    if not files:
        raise EmptyDocumentError("At least one document file must be provided.")

    payloads: list[UploadedDocumentInput] = []
    try:
        for upload_file in files:
            payload = await _read_upload_bounded(
                upload_file,
                max_bytes=settings.max_file_size_bytes,
            )
            payloads.append(payload)
    finally:
        for upload_file in files:
            await upload_file.close()

    response = await run_in_threadpool(
        _ingest_uploads_sync,
        payloads=payloads,
        conflict_policy=conflict_policy,
        loader=loader,
        chunker=chunker,
        embedding_service=embedding_service,
        vectorstore_service=vectorstore_service,
        vectorstore_lock=vectorstore_lock,
    )
    logger.info(
        "Uploaded %d document(s) (indexed_chunks=%d, collection=%s).",
        response.total_files_processed,
        response.total_chunks_indexed,
        response.collection_name,
    )
    return response


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List Indexed Documents",
    description="Return metadata summaries and chunk counts for all indexed documents without raw text.",
)
async def list_documents(
    vectorstore_service: ChromaVectorStoreService = Depends(get_vectorstore_service),
    vectorstore_lock: threading.RLock = Depends(get_vectorstore_lock),
) -> DocumentListResponse:
    """List indexed documents from ChromaDB metadata."""

    def _list_sync():
        with vectorstore_lock:
            return vectorstore_service.list_documents()

    docs = await run_in_threadpool(_list_sync)
    total_chunks = sum(doc.chunk_count for doc in docs)
    return DocumentListResponse(
        collection_name=vectorstore_service.config.collection_name,
        total_documents=len(docs),
        total_chunks=total_chunks,
        documents=docs,
    )


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete Indexed Document",
    description="Delete all chunks and vectors belonging to *document_id* from ChromaDB.",
)
async def delete_document(
    document_id: str,
    vectorstore_service: ChromaVectorStoreService = Depends(get_vectorstore_service),
    vectorstore_lock: threading.RLock = Depends(get_vectorstore_lock),
) -> DeleteDocumentResponse:
    """Delete a document and its vectors by parent_document_id."""

    def _delete_sync():
        with vectorstore_lock:
            return vectorstore_service.delete_document(document_id, missing_ok=False)

    result = await run_in_threadpool(_delete_sync)
    return DeleteDocumentResponse(
        document_id=result.parent_document_id,
        collection_name=result.collection_name,
        deleted=result.deleted,
        deleted_chunk_count=result.deleted_chunk_count,
        message=(
            f"Deleted {result.deleted_chunk_count} chunk(s) for document "
            f"'{result.parent_document_id}'."
        ),
    )
