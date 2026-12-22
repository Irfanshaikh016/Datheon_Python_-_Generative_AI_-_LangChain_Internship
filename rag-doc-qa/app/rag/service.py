"""End-to-end RAG question-answering orchestration service."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.rag.config import RAGConfig
from app.rag.context_builder import ContextBuilder
from app.rag.exceptions import (
    InvalidQuestionError,
    InvalidRAGConfigError,
    MalformedLLMResponseError,
    RAGRetrievalError,
)
from app.rag.generator import GeminiAnswerGenerator
from app.rag.prompt import PromptBuilder
from app.retrieval.exceptions import EmptyQueryError, RetrievalError
from app.retrieval.service import SemanticRetrievalService
from app.schemas.rag import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    LLMAnswerPayload,
    RAGCitation,
    RAGRequest,
    RAGResponse,
)
from app.schemas.retrieval import RetrievalFilters, RetrievalRequest, RetrievedChunk

logger = get_logger("rag.service")


class RAGService:
    """Orchestrates retrieval, context assembly, grounded Gemini generation, and citations."""

    def __init__(
        self,
        *,
        retrieval_service: SemanticRetrievalService,
        answer_generator: GeminiAnswerGenerator | None = None,
        config: RAGConfig | None = None,
        settings: Settings | None = None,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        if not isinstance(retrieval_service, SemanticRetrievalService):
            raise TypeError(
                "retrieval_service must be an instance of SemanticRetrievalService."
            )
        active_settings = settings or get_settings()
        self.config = config or RAGConfig.from_settings(active_settings)
        self.retrieval_service = retrieval_service
        self.context_builder = context_builder or ContextBuilder(
            max_context_chars=self.config.max_context_chars
        )
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.answer_generator = answer_generator or GeminiAnswerGenerator(
            settings=active_settings,
            config=self.config,
            chat_model=chat_model,
        )

    def answer_question(self, request: RAGRequest) -> RAGResponse:
        """Execute the full RAG QA pipeline for a structured RAGRequest."""
        if not isinstance(request.question, str) or not request.question.strip():
            raise InvalidQuestionError("Question must be a non-empty string.")

        cleaned_question = request.question.strip()
        effective_top_k = request.top_k if request.top_k is not None else self.config.top_k
        effective_max_distance = (
            request.max_distance
            if request.max_distance is not None
            else self.config.max_distance
        )
        effective_context_chars = (
            request.max_context_chars
            if request.max_context_chars is not None
            else self.config.max_context_chars
        )

        retrieval_request = RetrievalRequest(
            query=cleaned_question,
            top_k=effective_top_k,
            max_distance=effective_max_distance,
            filters=request.filters,
            collection_name=request.collection_name,
        )
        try:
            retrieval_response = self.retrieval_service.retrieve(retrieval_request)
        except EmptyQueryError as exc:
            raise InvalidQuestionError(str(exc)) from exc
        except RetrievalError as exc:
            raise RAGRetrievalError(f"Retrieval stage failed: {exc}") from exc

        # Short-circuit cleanly when no chunks were retrieved (prevents hallucination & saves LLM call).
        if retrieval_response.retrieval_count == 0 or not retrieval_response.chunks:
            logger.info(
                "RAG pipeline short-circuited with insufficient evidence (0 retrieved chunks)."
            )
            return RAGResponse(
                question=cleaned_question,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                citations=[],
                retrieval_count=0,
                context_chunks_used=0,
                context_truncated=False,
                insufficient_evidence=True,
                has_conflicting_evidence=False,
                model=self.config.model_name,
                collection_name=retrieval_response.collection_name,
                applied_filters=retrieval_response.applied_filters,
            )

        built_context = self.context_builder.build(
            retrieval_response.chunks,
            max_context_chars=effective_context_chars,
        )
        messages = self.prompt_builder.build_messages(
            question=cleaned_question,
            context=built_context,
        )
        llm_payload = self.answer_generator.generate(messages)

        citations = self._verify_and_build_citations(
            llm_payload=llm_payload,
            chunks_by_id=built_context.chunks_by_id,
        )

        if llm_payload.insufficient_evidence:
            final_answer = INSUFFICIENT_EVIDENCE_ANSWER
            citations = []
        else:
            final_answer = llm_payload.answer.strip()

        logger.info(
            "RAG pipeline completed (model=%s, retrieved=%d, used=%d, citations=%d, insufficient=%s, conflict=%s).",
            self.config.model_name,
            retrieval_response.retrieval_count,
            len(built_context.included_chunks),
            len(citations),
            llm_payload.insufficient_evidence,
            llm_payload.has_conflicting_evidence,
        )

        return RAGResponse(
            question=cleaned_question,
            answer=final_answer,
            citations=citations,
            retrieval_count=retrieval_response.retrieval_count,
            context_chunks_used=len(built_context.included_chunks),
            context_truncated=built_context.truncated,
            insufficient_evidence=llm_payload.insufficient_evidence,
            has_conflicting_evidence=llm_payload.has_conflicting_evidence,
            model=self.config.model_name,
            collection_name=retrieval_response.collection_name,
            applied_filters=retrieval_response.applied_filters,
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        max_distance: float | None = None,
        document_ids: list[str] | None = None,
        source_filenames: list[str] | None = None,
        filters: RetrievalFilters | None = None,
        collection_name: str | None = None,
        max_context_chars: int | None = None,
    ) -> RAGResponse:
        """Convenience wrapper accepting a question string and optional retrieval parameters."""
        if not isinstance(question, str) or not question.strip():
            raise InvalidQuestionError("Question must be a non-empty string.")
        if filters is not None and (document_ids is not None or source_filenames is not None):
            raise InvalidRAGConfigError(
                "Provide either 'filters' or 'document_ids'/'source_filenames', not both."
            )

        resolved_filters = filters
        if resolved_filters is None and (
            document_ids is not None or source_filenames is not None
        ):
            resolved_filters = RetrievalFilters(
                document_ids=document_ids,
                source_filenames=source_filenames,
            )

        request = RAGRequest(
            question=question,
            top_k=top_k,
            max_distance=max_distance,
            filters=resolved_filters,
            collection_name=collection_name,
            max_context_chars=max_context_chars,
        )
        return self.answer_question(request)

    @staticmethod
    def _verify_and_build_citations(
        *,
        llm_payload: LLMAnswerPayload,
        chunks_by_id: dict[str, RetrievedChunk],
    ) -> list[RAGCitation]:
        """Validate cited chunk IDs strictly against retrieved context chunks."""
        if llm_payload.insufficient_evidence:
            return []

        verified: list[RAGCitation] = []
        seen_ids: set[str] = set()
        invalid_ids: list[str] = []

        for raw_id in llm_payload.cited_chunk_ids:
            cleaned_id = raw_id.strip()
            if not cleaned_id:
                continue
            chunk = chunks_by_id.get(cleaned_id)
            if chunk is None:
                invalid_ids.append(cleaned_id)
                continue
            if cleaned_id in seen_ids:
                continue
            seen_ids.add(cleaned_id)
            verified.append(RAGService._chunk_to_citation(chunk))

        if invalid_ids:
            logger.warning(
                "Dropped %d unverified citation chunk_id(s) not present in retrieved context: %s",
                len(invalid_ids),
                invalid_ids,
            )

        # If the LLM cited chunk IDs and none of them matched retrieved context, reject output.
        if llm_payload.cited_chunk_ids and not verified:
            raise MalformedLLMResponseError(
                "LLM cited chunk IDs that do not match any retrieved context chunks."
            )

        return verified

    @staticmethod
    def _chunk_to_citation(chunk: RetrievedChunk) -> RAGCitation:
        source_filename = chunk.source_filename or chunk.resolved_filename or "unknown"
        if chunk.page_number is not None:
            page_status = "available"
            citation_label = (
                chunk.citation_label
                or f"{chunk.resolved_filename or source_filename} (page {chunk.page_number})"
            )
        else:
            page_status = "unavailable"
            citation_label = f"{chunk.resolved_filename or source_filename} (page unavailable)"

        return RAGCitation(
            chunk_id=chunk.chunk_id,
            parent_document_id=chunk.parent_document_id,
            source_filename=source_filename,
            resolved_filename=chunk.resolved_filename,
            page=chunk.page,
            page_number=chunk.page_number,
            page_status=page_status,
            citation_label=citation_label,
            distance=chunk.distance,
        )
