"""Modular Google Gemini embedding generation service built on LangChain Embeddings."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any
from uuid import uuid4

import httpx
from google.genai.errors import APIError, ServerError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr, ValidationError

from app.core.config import ConfigurationError, Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.embeddings.exceptions import (
    EmbeddingAuthenticationError,
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingRateLimitError,
    EmbeddingServerError,
    EmbeddingTimeoutError,
    EmptyEmbeddingInputError,
    InvalidEmbeddingResponseError,
)
from app.schemas.embedding import (
    DocumentEmbeddingResult,
    EmbeddedChunkRecord,
    EmbeddingConfig,
    EmbeddingTaskType,
    QueryEmbeddingResult,
)

logger = get_logger("embeddings")


class GeminiEmbeddingService:
    """Generates validated document and query embeddings via LangChain and Google Gemini."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        config: EmbeddingConfig | None = None,
        embeddings_client: Embeddings | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        active_settings = settings or get_settings()
        self.config = self._build_config(config=config, settings=active_settings)
        self._sleep_fn = sleep_fn

        if embeddings_client is not None:
            if not isinstance(embeddings_client, Embeddings):
                raise TypeError(
                    "embeddings_client must implement langchain_core.embeddings.Embeddings."
                )
            self._client: Embeddings = embeddings_client
        else:
            self._client = self._create_gemini_client(active_settings)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        **kwargs: Any,
    ) -> GeminiEmbeddingService:
        """Construct a GeminiEmbeddingService directly from centralized Settings."""
        return cls(settings=settings, **kwargs)

    @property
    def client(self) -> Embeddings:
        """Return the underlying LangChain Embeddings interface instance."""
        return self._client

    @staticmethod
    def _build_config(
        *,
        config: EmbeddingConfig | None,
        settings: Settings,
    ) -> EmbeddingConfig:
        if config is not None:
            return config
        try:
            return EmbeddingConfig(
                model_name=settings.gemini_embedding_model,
                output_dimensionality=settings.embedding_output_dimensionality,
                batch_size=settings.embedding_batch_size,
                request_timeout_seconds=settings.embedding_request_timeout_seconds,
                max_retries=settings.embedding_max_retries,
            )
        except ValidationError as exc:
            raise EmbeddingConfigurationError(
                f"Invalid embedding configuration: {exc}"
            ) from exc

    def _create_gemini_client(self, settings: Settings) -> GoogleGenerativeAIEmbeddings:
        try:
            api_key = settings.require_gemini_api_key()
        except ConfigurationError as exc:
            raise EmbeddingConfigurationError(str(exc)) from exc

        configure_logging(level=settings.log_level, secrets=[api_key])

        try:
            return GoogleGenerativeAIEmbeddings(
                model=self.config.model_name,
                google_api_key=SecretStr(api_key),
                output_dimensionality=self.config.output_dimensionality,
                client_args={"timeout": self.config.request_timeout_seconds},
            )
        except Exception as exc:
            raise EmbeddingConfigurationError(
                f"Failed to initialize Gemini embedding client for model '{self.config.model_name}': {exc}"
            ) from exc

    def embed_query(self, query: str) -> QueryEmbeddingResult:
        """Generate and validate an embedding vector for a single retrieval query."""
        if not isinstance(query, str) or not query.strip():
            raise EmptyEmbeddingInputError("Query text must be a non-empty string.")

        raw_vector = self._execute_with_retry(
            operation=lambda: self._client.embed_query(query),
            operation_name="embed_query",
        )
        vector = self._validate_vector(
            raw_vector,
            expected_dimension=self.config.output_dimensionality,
            context="query embedding",
        )

        logger.info(
            "Generated query embedding (model=%s, dimension=%d, query_chars=%d).",
            self.config.model_name,
            len(vector),
            len(query),
        )

        return QueryEmbeddingResult(
            model=self.config.model_name,
            task_type=EmbeddingTaskType.RETRIEVAL_QUERY,
            dimension=len(vector),
            embedding=vector,
            query_char_count=len(query),
        )

    def embed_chunks(self, chunks: Sequence[Document]) -> DocumentEmbeddingResult:
        """Generate and validate batched embeddings for document chunks with full metadata mapping."""
        if not chunks:
            raise EmptyEmbeddingInputError(
                "At least one Document chunk is required to generate embeddings."
            )

        prepared_chunks: list[tuple[str, str | None, str, dict[str, Any]]] = []
        seen_chunk_ids: set[str] = set()

        for idx, chunk in enumerate(chunks):
            if not isinstance(chunk, Document):
                raise TypeError(
                    f"Chunk at index {idx} must be a LangChain Document, got {type(chunk).__name__}."
                )
            text = chunk.page_content or ""
            if not text.strip():
                raise EmptyEmbeddingInputError(
                    f"Chunk at index {idx} contains empty or whitespace-only text."
                )

            meta_copy = dict(chunk.metadata)
            raw_chunk_id = meta_copy.get("chunk_id")
            if isinstance(raw_chunk_id, str) and raw_chunk_id.strip():
                chunk_id = raw_chunk_id.strip()
            else:
                chunk_id = f"chunk_{uuid4().hex}"
                meta_copy["chunk_id"] = chunk_id

            if chunk_id in seen_chunk_ids:
                raise EmptyEmbeddingInputError(
                    f"Duplicate chunk_id '{chunk_id}' detected in embedding batch."
                )
            seen_chunk_ids.add(chunk_id)

            raw_parent = meta_copy.get("parent_document_id") or meta_copy.get("document_id")
            parent_doc_id = str(raw_parent) if raw_parent is not None else None

            prepared_chunks.append((chunk_id, parent_doc_id, text, meta_copy))

        batch_size = self.config.batch_size
        batches = [
            prepared_chunks[start : start + batch_size]
            for start in range(0, len(prepared_chunks), batch_size)
        ]

        expected_dim: int | None = self.config.output_dimensionality
        records: list[EmbeddedChunkRecord] = []

        for batch_idx, batch in enumerate(batches):
            batch_texts = [item[2] for item in batch]
            raw_vectors = self._execute_with_retry(
                operation=lambda texts=batch_texts: self._client.embed_documents(texts),
                operation_name="embed_documents",
                batch_index=batch_idx,
            )

            if not isinstance(raw_vectors, Sequence) or isinstance(raw_vectors, (str, bytes)):
                raise InvalidEmbeddingResponseError(
                    f"Embedding response for batch {batch_idx} must be a sequence of vectors.",
                    batch_index=batch_idx,
                )
            if len(raw_vectors) != len(batch):
                raise InvalidEmbeddingResponseError(
                    f"Embedding count mismatch in batch {batch_idx}: "
                    f"expected {len(batch)}, got {len(raw_vectors)}.",
                    batch_index=batch_idx,
                )

            for item, raw_vec in zip(batch, raw_vectors):
                chunk_id, parent_doc_id, text, meta_copy = item
                validated_vec = self._validate_vector(
                    raw_vec,
                    expected_dimension=expected_dim,
                    context=f"chunk '{chunk_id}'",
                    batch_index=batch_idx,
                )
                if expected_dim is None:
                    expected_dim = len(validated_vec)

                records.append(
                    EmbeddedChunkRecord(
                        chunk_id=chunk_id,
                        parent_document_id=parent_doc_id,
                        embedding=validated_vec,
                        dimension=len(validated_vec),
                        text_char_count=len(text),
                        metadata=meta_copy,
                    )
                )

        assert expected_dim is not None
        logger.info(
            "Generated document embeddings (model=%s, chunks=%d, batches=%d, dimension=%d).",
            self.config.model_name,
            len(records),
            len(batches),
            expected_dim,
        )

        return DocumentEmbeddingResult(
            model=self.config.model_name,
            task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT,
            dimension=expected_dim,
            total_chunks=len(records),
            batch_count=len(batches),
            records=records,
        )

    @staticmethod
    def _validate_vector(
        raw_vector: Any,
        *,
        expected_dimension: int | None,
        context: str,
        batch_index: int | None = None,
    ) -> list[float]:
        if (
            not isinstance(raw_vector, Sequence)
            or isinstance(raw_vector, (str, bytes, bytearray))
        ):
            raise InvalidEmbeddingResponseError(
                f"Invalid {context}: expected sequence of floats, got {type(raw_vector).__name__}.",
                batch_index=batch_index,
            )

        if len(raw_vector) == 0:
            raise InvalidEmbeddingResponseError(
                f"Invalid {context}: received an empty embedding vector.",
                batch_index=batch_index,
            )

        validated: list[float] = []
        for idx, value in enumerate(raw_vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidEmbeddingResponseError(
                    f"Invalid {context}: non-numeric element at index {idx} ({type(value).__name__}).",
                    batch_index=batch_index,
                )
            numeric = float(value)
            if not math.isfinite(numeric):
                raise InvalidEmbeddingResponseError(
                    f"Invalid {context}: non-finite value at index {idx} ({value!r}).",
                    batch_index=batch_index,
                )
            validated.append(numeric)

        if expected_dimension is not None and len(validated) != expected_dimension:
            raise InvalidEmbeddingResponseError(
                f"Dimension mismatch for {context}: expected {expected_dimension}, "
                f"got {len(validated)}.",
                batch_index=batch_index,
            )

        return validated

    def _execute_with_retry(
        self,
        *,
        operation: Callable[[], Any],
        operation_name: str,
        batch_index: int | None = None,
    ) -> Any:
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            try:
                return operation()
            except Exception as exc:
                classified = self._classify_exception(exc, batch_index=batch_index)
                is_last_attempt = attempt >= attempts - 1
                if not classified.retryable or is_last_attempt:
                    logger.error(
                        "Embedding %s failed (error_type=%s, retryable=%s, attempt=%d/%d, batch_index=%s).",
                        operation_name,
                        type(classified).__name__,
                        classified.retryable,
                        attempt + 1,
                        attempts,
                        batch_index,
                    )
                    raise classified from exc

                delay = self.config.retry_base_delay_seconds * (2**attempt)
                logger.warning(
                    "Transient embedding %s failure (%s); retrying in %.2fs (attempt %d/%d, batch_index=%s).",
                    operation_name,
                    type(classified).__name__,
                    delay,
                    attempt + 1,
                    attempts,
                    batch_index,
                )
                if delay > 0:
                    self._sleep_fn(delay)

        raise AssertionError("Unreachable retry termination")  # pragma: no cover

    @classmethod
    def _classify_exception(
        cls,
        exc: Exception,
        *,
        batch_index: int | None = None,
    ) -> EmbeddingError:
        """Map SDK, HTTP, and LangChain exceptions into structured EmbeddingError subclasses."""
        if isinstance(exc, EmbeddingError):
            if exc.batch_index is None and batch_index is not None:
                exc.batch_index = batch_index
            return exc

        for current in cls._iter_exception_chain(exc):
            if isinstance(current, (TimeoutError, httpx.TimeoutException)):
                return EmbeddingTimeoutError(
                    "Embedding request timed out while communicating with Gemini API.",
                    batch_index=batch_index,
                )

            if isinstance(current, APIError):
                code = getattr(current, "code", None)
                status = str(getattr(current, "status", "") or "").upper()
                if code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
                    return EmbeddingAuthenticationError(
                        "Gemini API authentication failed. Verify GEMINI_API_KEY permissions and validity.",
                        status_code=code,
                        retryable=False,
                        batch_index=batch_index,
                    )
                if code == 429 or status == "RESOURCE_EXHAUSTED":
                    return EmbeddingRateLimitError(
                        "Gemini embedding API rate limit or quota exceeded (429).",
                        status_code=429,
                        retryable=True,
                        batch_index=batch_index,
                    )
                if isinstance(current, ServerError) or (isinstance(code, int) and 500 <= code < 600):
                    return EmbeddingServerError(
                        f"Gemini embedding API server error ({code or '5xx'}).",
                        status_code=code if isinstance(code, int) else 500,
                        retryable=True,
                        batch_index=batch_index,
                    )
                return EmbeddingError(
                    f"Gemini embedding API client error ({code or '4xx'}): {getattr(current, 'message', str(current))}",
                    status_code=code if isinstance(code, int) else None,
                    retryable=False,
                    batch_index=batch_index,
                )

        message = str(exc)
        lowered = message.lower()
        if any(tok in lowered for tok in ("timeout", "timed out", "deadline exceeded", "504")):
            return EmbeddingTimeoutError(
                "Embedding request timed out while communicating with Gemini API.",
                batch_index=batch_index,
            )
        if any(tok in lowered for tok in ("401", "403", "unauthenticated", "permission_denied", "api key not valid", "invalid api key")):
            return EmbeddingAuthenticationError(
                "Gemini API authentication failed. Verify GEMINI_API_KEY permissions and validity.",
                status_code=401,
                retryable=False,
                batch_index=batch_index,
            )
        if any(tok in lowered for tok in ("429", "rate limit", "resource_exhausted", "quota")):
            return EmbeddingRateLimitError(
                "Gemini embedding API rate limit or quota exceeded (429).",
                status_code=429,
                retryable=True,
                batch_index=batch_index,
            )
        if any(tok in lowered for tok in ("500", "502", "503", "internal server error", "service unavailable")):
            return EmbeddingServerError(
                "Gemini embedding API encountered an upstream server error.",
                status_code=503,
                retryable=True,
                batch_index=batch_index,
            )

        return EmbeddingError(
            f"Unexpected embedding failure: {message}",
            retryable=False,
            batch_index=batch_index,
        )

    @staticmethod
    def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
        chain: list[BaseException] = []
        seen: set[int] = set()
        current: BaseException | None = exc
        while current is not None and id(current) not in seen:
            chain.append(current)
            seen.add(id(current))
            current = current.__cause__ or current.__context__
        return chain
