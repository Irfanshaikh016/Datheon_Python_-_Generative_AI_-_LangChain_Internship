"""Retrieval, answer quality, citation, and latency metrics for RAG evaluation."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.rag import INSUFFICIENT_EVIDENCE_ANSWER, RAGResponse
from app.schemas.retrieval import RetrievedChunk


class ExpectedSource(BaseModel):
    """Ground-truth supporting source definition for an evaluation question."""

    model_config = ConfigDict(extra="forbid")

    source_filename: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    evidence_snippet: str = Field(..., min_length=1)


class EvaluationQuestion(BaseModel):
    """Single manually curated evaluation item."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    expected_answer: str = Field(..., min_length=1)
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    answerable: bool
    expect_conflict: bool = False


class RetrievalMetricsAtK(BaseModel):
    """Aggregated retrieval metrics at a specific cutoff K."""

    model_config = ConfigDict(extra="forbid")

    k: int = Field(..., ge=1)
    evaluated_queries: int = Field(..., ge=1)
    precision_at_k: float = Field(..., ge=0.0, le=1.0)
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    mrr: float = Field(..., ge=0.0, le=1.0)
    hit_rate_at_k: float = Field(..., ge=0.0, le=1.0)


class LatencyStats(BaseModel):
    """Latency distribution summary in milliseconds."""

    model_config = ConfigDict(extra="forbid")

    sample_count: int = Field(..., ge=0)
    mean_ms: float = Field(..., ge=0.0)
    median_ms: float = Field(..., ge=0.0)
    p95_ms: float = Field(..., ge=0.0)
    min_ms: float = Field(..., ge=0.0)
    max_ms: float = Field(..., ge=0.0)


def chunk_matches_expected_source(
    chunk: RetrievedChunk,
    expected: ExpectedSource,
) -> bool:
    """Return True if *chunk* comes from the expected file/page and contains the snippet."""
    if chunk.source_filename != expected.source_filename:
        return False
    if chunk.page_number != expected.page_number:
        return False
    return expected.evidence_snippet.lower() in chunk.content.lower()


def compute_retrieval_metrics_for_k(
    *,
    k: int,
    questions: Sequence[EvaluationQuestion],
    retrieved_by_qid: dict[str, list[RetrievedChunk]],
) -> RetrievalMetricsAtK:
    """Compute Precision@K, Recall@K, MRR, and Hit Rate@K across answerable questions."""
    answerable_items = [q for q in questions if q.answerable and q.expected_sources]
    if not answerable_items:
        raise ValueError("At least one answerable question with expected_sources is required.")

    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    hits: list[float] = []

    for item in answerable_items:
        top_chunks = retrieved_by_qid.get(item.id, [])[:k]
        relevant_chunk_count = 0
        matched_source_indices: set[int] = set()
        first_relevant_rank: int | None = None

        for rank_idx, chunk in enumerate(top_chunks, start=1):
            matched_here = [
                src_idx
                for src_idx, expected_src in enumerate(item.expected_sources)
                if chunk_matches_expected_source(chunk, expected_src)
            ]
            if matched_here:
                relevant_chunk_count += 1
                matched_source_indices.update(matched_here)
                if first_relevant_rank is None:
                    first_relevant_rank = rank_idx

        denom = min(k, len(top_chunks))
        precisions.append(relevant_chunk_count / denom if denom > 0 else 0.0)
        recalls.append(len(matched_source_indices) / len(item.expected_sources))
        reciprocal_ranks.append(1.0 / first_relevant_rank if first_relevant_rank is not None else 0.0)
        hits.append(1.0 if first_relevant_rank is not None else 0.0)

    n = len(answerable_items)
    return RetrievalMetricsAtK(
        k=k,
        evaluated_queries=n,
        precision_at_k=round(sum(precisions) / n, 4),
        recall_at_k=round(sum(recalls) / n, 4),
        mrr=round(sum(reciprocal_ranks) / n, 4),
        hit_rate_at_k=round(sum(hits) / n, 4),
    )


_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "at",
        "of",
        "to",
        "for",
        "and",
        "or",
        "by",
        "with",
        "per",
        "from",
        "that",
        "this",
        "it",
        "be",
        "as",
    }
)


def _content_tokens(text: str) -> set[str]:
    raw_tokens = re.findall(r"[a-z0-9%.$-]+", text.lower())
    return {tok for tok in raw_tokens if tok not in _STOPWORDS and len(tok) > 1}


def _numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?", text.lower()))


def evaluate_answer_quality(
    *,
    question: EvaluationQuestion,
    response: RAGResponse,
    context_chunks: Sequence[RetrievedChunk],
) -> dict[str, float | bool]:
    """Compute deterministic answer correctness, faithfulness, citation, insufficiency, and conflict checks."""
    if not question.answerable:
        insufficient_ok = (
            response.insufficient_evidence is True
            and response.answer.strip() == INSUFFICIENT_EVIDENCE_ANSWER
            and len(response.citations) == 0
        )
        return {
            "answerable": False,
            "answer_correct": insufficient_ok,
            "answer_token_f1": 1.0 if insufficient_ok else 0.0,
            "faithful": insufficient_ok,
            "citation_accuracy": 1.0 if len(response.citations) == 0 else 0.0,
            "citation_completeness": 1.0,
            "insufficient_handled": insufficient_ok,
            "conflict_handled": True,
        }

    # Answerable question checks
    ref_tokens = _content_tokens(question.expected_answer)
    ans_tokens = _content_tokens(response.answer)
    overlap = len(ref_tokens & ans_tokens)
    precision = overlap / len(ans_tokens) if ans_tokens else 0.0
    recall = overlap / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Key evidence snippets / numeric anchors present in expected_sources
    snippet_hits = sum(
        1
        for src in question.expected_sources
        if src.evidence_snippet.lower() in response.answer.lower()
        or _numeric_tokens(src.evidence_snippet).issubset(_numeric_tokens(response.answer))
    )
    snippet_ratio = (
        snippet_hits / len(question.expected_sources) if question.expected_sources else 1.0
    )

    answer_correct = (
        not response.insufficient_evidence
        and (f1 >= 0.35 or snippet_ratio >= 0.5)
    )

    # Faithfulness: numeric tokens and major answer words supported by context chunks
    context_text = "\n".join(c.content for c in context_chunks)
    ctx_tokens = _content_tokens(context_text)
    ctx_numbers = _numeric_tokens(context_text)
    ans_numbers = _numeric_tokens(response.answer)

    unsupported_numbers = ans_numbers - ctx_numbers
    # Allow reasoning numbers in cross_evidence_reasoning if derived from context numbers,
    # while flagging completely ungrounded numbers on factual questions.
    if question.category == "cross_evidence_reasoning":
        numbers_grounded = len(ctx_numbers) > 0
    else:
        numbers_grounded = len(unsupported_numbers) == 0

    token_support = len(ans_tokens & ctx_tokens) / len(ans_tokens) if ans_tokens else 0.0
    faithful = (
        not response.insufficient_evidence
        and numbers_grounded
        and token_support >= 0.45
    )

    # Citation accuracy & completeness against expected_sources
    expected_pairs = {(s.source_filename, s.page_number) for s in question.expected_sources}
    if response.citations:
        accurate_count = sum(
            1
            for cit in response.citations
            if (cit.source_filename, cit.page_number) in expected_pairs
        )
        citation_accuracy = accurate_count / len(response.citations)
    else:
        citation_accuracy = 0.0

    cited_pairs = {(c.source_filename, c.page_number) for c in response.citations}
    citation_completeness = (
        len(expected_pairs & cited_pairs) / len(expected_pairs)
        if expected_pairs
        else 1.0
    )

    conflict_handled = (
        (response.has_conflicting_evidence and citation_completeness == 1.0)
        if question.expect_conflict
        else True
    )

    return {
        "answerable": True,
        "answer_correct": answer_correct,
        "answer_token_f1": round(f1, 4),
        "faithful": faithful,
        "citation_accuracy": round(citation_accuracy, 4),
        "citation_completeness": round(citation_completeness, 4),
        "insufficient_handled": not response.insufficient_evidence,
        "conflict_handled": conflict_handled,
    }


def summarize_latencies(samples_ms: Sequence[float]) -> LatencyStats:
    """Compute mean, median, p95, min, and max latency in milliseconds."""
    if not samples_ms:
        return LatencyStats(
            sample_count=0,
            mean_ms=0.0,
            median_ms=0.0,
            p95_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
        )
    ordered = sorted(float(x) for x in samples_ms)
    n = len(ordered)
    mid = n // 2
    median = ordered[mid] if n % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return LatencyStats(
        sample_count=n,
        mean_ms=round(sum(ordered) / n, 3),
        median_ms=round(median, 3),
        p95_ms=round(ordered[p95_idx], 3),
        min_ms=round(ordered[0], 3),
        max_ms=round(ordered[-1], 3),
    )
