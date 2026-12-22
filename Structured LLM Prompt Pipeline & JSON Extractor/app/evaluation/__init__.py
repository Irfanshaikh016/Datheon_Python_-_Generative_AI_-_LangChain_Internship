"""Public exports for IntelliExtract AI evaluation module."""

from app.evaluation.evaluator import (
    DatasetEvaluationReport,
    DatasetEvaluator,
    DatasetSample,
    FailedCaseDetail,
    SampleEvaluationResult,
    create_mock_extraction_service,
    load_sample_dataset,
)
from app.evaluation.metrics import (
    EvaluationConfig,
    FieldCounts,
    FieldEvaluationDetail,
    MetricSummary,
    evaluate_document_fields,
    is_empty_or_null,
    normalize_text,
    summarize_counts,
    values_match,
)

__all__ = [
    "DatasetEvaluationReport",
    "DatasetEvaluator",
    "DatasetSample",
    "EvaluationConfig",
    "FailedCaseDetail",
    "FieldCounts",
    "FieldEvaluationDetail",
    "MetricSummary",
    "SampleEvaluationResult",
    "create_mock_extraction_service",
    "evaluate_document_fields",
    "is_empty_or_null",
    "load_sample_dataset",
    "normalize_text",
    "summarize_counts",
    "values_match",
]
