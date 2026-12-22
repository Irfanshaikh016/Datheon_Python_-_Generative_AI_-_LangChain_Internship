"""Tests verifying the Phase 9 RAG evaluation dataset, metrics, and offline runner."""

from __future__ import annotations

from pathlib import Path

from app.schemas.rag import INSUFFICIENT_EVIDENCE_ANSWER, RAGCitation, RAGResponse
from app.schemas.retrieval import RetrievedChunk
from evaluation.metrics import (
    EvaluationQuestion,
    ExpectedSource,
    compute_retrieval_metrics_for_k,
    evaluate_answer_quality,
    summarize_latencies,
)
from evaluation.runner import load_evaluation_questions, run_evaluation


def test_evaluation_dataset_covers_all_required_categories() -> None:
    """Dataset must contain >= 30 manually curated questions covering all 10 categories."""
    questions = load_evaluation_questions()
    assert len(questions) >= 30

    expected_categories = {
        "direct_factual",
        "multi_chunk",
        "multi_document",
        "specific_page",
        "similar_terminology",
        "cross_evidence_reasoning",
        "conflicting_information",
        "unanswerable",
        "misleading_assumption",
        "insufficient_evidence",
    }
    present_categories = {q.category for q in questions}
    assert expected_categories.issubset(present_categories)

    # Every answerable question must declare at least one expected source; unanswerable must not.
    for q in questions:
        if q.answerable:
            assert len(q.expected_sources) >= 1, f"{q.id} missing expected_sources"
        else:
            assert q.expected_answer == INSUFFICIENT_EVIDENCE_ANSWER
            assert q.expected_sources == []


def test_retrieval_and_latency_metric_calculations() -> None:
    """Precision@K, Recall@K, MRR, Hit Rate@K, and latency percentiles must compute accurately."""
    q1 = EvaluationQuestion(
        id="Q1",
        category="direct_factual",
        question="q1",
        expected_answer="a1",
        expected_sources=[
            ExpectedSource(source_filename="a.pdf", page_number=2, evidence_snippet="fact alpha")
        ],
        answerable=True,
    )
    q2 = EvaluationQuestion(
        id="Q2",
        category="multi_document",
        question="q2",
        expected_answer="a2",
        expected_sources=[
            ExpectedSource(source_filename="a.pdf", page_number=1, evidence_snippet="fact beta"),
            ExpectedSource(source_filename="b.txt", page_number=1, evidence_snippet="fact gamma"),
        ],
        answerable=True,
    )

    def _chunk(cid: str, src: str, page_num: int, text: str, rank: int) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=cid,
            parent_document_id="doc",
            content=text,
            source_filename=src,
            page=page_num - 1,
            page_number=page_num,
            distance=0.1 * rank,
            distance_metric="cosine",
            rank=rank,
        )

    retrieved = {
        "Q1": [
            _chunk("c1", "a.pdf", 1, "irrelevant", 1),
            _chunk("c2", "a.pdf", 2, "Contains fact alpha here.", 2),
        ],
        "Q2": [
            _chunk("c3", "a.pdf", 1, "Contains fact beta.", 1),
            _chunk("c4", "other.txt", 1, "noise", 2),
            _chunk("c5", "b.txt", 1, "Contains fact gamma.", 3),
        ],
    }

    metrics = compute_retrieval_metrics_for_k(
        k=3,
        questions=[q1, q2],
        retrieved_by_qid=retrieved,
    )
    # Q1: 1/2 relevant in top 2, recall 1.0, rr 0.5, hit 1.0
    # Q2: 2/3 relevant in top 3, recall 1.0, rr 1.0, hit 1.0
    assert metrics.precision_at_k == round((0.5 + (2.0 / 3.0)) / 2.0, 4)
    assert metrics.recall_at_k == 1.0
    assert metrics.mrr == 0.75
    assert metrics.hit_rate_at_k == 1.0

    lat = summarize_latencies([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat.sample_count == 5
    assert lat.median_ms == 30.0
    assert lat.min_ms == 10.0
    assert lat.max_ms == 100.0
    assert lat.p95_ms == 100.0


def test_answer_quality_evaluator_checks_unanswerable_and_citations() -> None:
    """Answer evaluator must validate insufficient-evidence responses and citation matches."""
    q_unans = EvaluationQuestion(
        id="QU",
        category="unanswerable",
        question="Unknown?",
        expected_answer=INSUFFICIENT_EVIDENCE_ANSWER,
        expected_sources=[],
        answerable=False,
    )
    resp_ok = RAGResponse(
        question="Unknown?",
        answer=INSUFFICIENT_EVIDENCE_ANSWER,
        citations=[],
        retrieval_count=2,
        context_chunks_used=2,
        insufficient_evidence=True,
        model="gemini-2.5-flash",
        collection_name="docs",
    )
    res = evaluate_answer_quality(question=q_unans, response=resp_ok, context_chunks=[])
    assert res["insufficient_handled"] is True
    assert res["answer_correct"] is True

    q_ans = EvaluationQuestion(
        id="QA",
        category="direct_factual",
        question="How many days?",
        expected_answer="20 days annual PTO.",
        expected_sources=[
            ExpectedSource(source_filename="hr.pdf", page_number=2, evidence_snippet="20 days")
        ],
        answerable=True,
    )
    ctx_chunk = RetrievedChunk(
        chunk_id="hr:c1",
        parent_document_id="hr",
        content="Employees get 20 days annual PTO.",
        source_filename="hr.pdf",
        page=1,
        page_number=2,
        distance=0.05,
        distance_metric="cosine",
        rank=1,
    )
    resp_ans = RAGResponse(
        question="How many days?",
        answer="Employees receive 20 days annual PTO.",
        citations=[
            RAGCitation(
                chunk_id="hr:c1",
                source_filename="hr.pdf",
                page=1,
                page_number=2,
                page_status="available",
                citation_label="hr.pdf (page 2)",
            )
        ],
        retrieval_count=1,
        context_chunks_used=1,
        insufficient_evidence=False,
        model="gemini-2.5-flash",
        collection_name="docs",
    )
    res_ans = evaluate_answer_quality(
        question=q_ans,
        response=resp_ans,
        context_chunks=[ctx_chunk],
    )
    assert res_ans["answer_correct"] is True
    assert res_ans["faithful"] is True
    assert res_ans["citation_accuracy"] == 1.0
    assert res_ans["citation_completeness"] == 1.0


def test_offline_evaluation_runner_completes_cleanly(tmp_path: Path) -> None:
    """Offline evaluation runner must execute end-to-end and write report JSON to tmp_path."""
    report = run_evaluation(mode="offline", results_dir=tmp_path)
    assert report["mode"] == "offline"
    assert len(report["retrieval_metrics"]) == 3
    assert report["answer_quality"]["total_questions"] == 32
    assert report["performance"]["retrieval_error_rate"] == 0.0
    assert report["performance"]["rag_error_rate"] == 0.0
    assert (tmp_path / "latest_report.json").exists()
