"""Dedicated RAG question-answering pipeline module."""

from app.rag.config import RAGConfig
from app.rag.context_builder import BuiltContext, ContextBuilder, neutralize_context_delimiters
from app.rag.exceptions import (
    ContextConstructionError,
    InvalidQuestionError,
    InvalidRAGConfigError,
    MalformedLLMResponseError,
    RAGAuthenticationError,
    RAGConfigurationError,
    RAGError,
    RAGRateLimitError,
    RAGRetrievalError,
    RAGServerError,
    RAGTimeoutError,
)
from app.rag.generator import GeminiAnswerGenerator
from app.rag.prompt import SYSTEM_INSTRUCTIONS, PromptBuilder
from app.rag.service import RAGService

__all__ = [
    "BuiltContext",
    "ContextBuilder",
    "ContextConstructionError",
    "GeminiAnswerGenerator",
    "InvalidQuestionError",
    "InvalidRAGConfigError",
    "MalformedLLMResponseError",
    "PromptBuilder",
    "RAGAuthenticationError",
    "RAGConfig",
    "RAGConfigurationError",
    "RAGError",
    "RAGRateLimitError",
    "RAGRetrievalError",
    "RAGServerError",
    "RAGService",
    "RAGTimeoutError",
    "SYSTEM_INSTRUCTIONS",
    "neutralize_context_delimiters",
]
