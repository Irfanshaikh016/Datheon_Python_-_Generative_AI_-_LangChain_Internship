"""Resume dataset loader, extraction evaluator, and deterministic mock harness."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.config import PROJECT_ROOT, Settings
from app.evaluation.metrics import (
    EvaluationConfig,
    FieldCounts,
    FieldEvaluationDetail,
    MetricSummary,
    evaluate_document_fields,
    summarize_counts,
)
from app.schemas.resume import ResumeData
from app.services.extraction_service import ExtractionService
from app.services.gemini_service import GeminiService
from app.utils.document_reader import DocumentReader

DocumentCategory = Literal["resume"]
EvaluationMode = Literal["mock", "live"]


@dataclass(frozen=True)
class DatasetSample:
    """Pairs a synthetic resume document with its independently authored expected JSON."""

    sample_id: str
    document_type: DocumentCategory
    document_path: Path
    expected_path: Path
    expected_data: dict[str, Any]


class FailedCaseDetail(BaseModel):
    """Details recorded when a sample fails extraction, validation, or exact match."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    document_type: DocumentCategory
    failure_stage: Literal["extraction_error", "validation_error", "field_mismatch"]
    error_message: Optional[str] = None
    mismatched_fields: list[FieldEvaluationDetail] = Field(default_factory=list)


class SampleEvaluationResult(BaseModel):
    """Evaluation output for a single sample resume."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    document_type: DocumentCategory
    extraction_succeeded: bool
    validation_is_valid: bool
    validation_error_count: int = 0
    validation_warning_count: int = 0
    exact_match: bool = False
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    field_details: list[FieldEvaluationDetail] = Field(default_factory=list)


class DatasetEvaluationReport(BaseModel):
    """Complete evaluation report across resume samples, fields, and overall dataset."""

    model_config = ConfigDict(extra="forbid")

    evaluation_mode: EvaluationMode
    mode_disclaimer: str
    model_name: str
    configuration: dict[str, Any]
    dataset_size: int
    successful_extractions: int
    failed_extractions: int
    validation_error_count: int
    validation_warning_count: int
    resume_metrics: MetricSummary
    overall_metrics: MetricSummary
    field_metrics: dict[str, MetricSummary]
    failed_cases: list[FailedCaseDetail] = Field(default_factory=list)
    sample_results: list[SampleEvaluationResult] = Field(default_factory=list)


def load_sample_dataset(dataset_dir: Optional[Path] = None) -> list[DatasetSample]:
    """Load synthetic resume samples paired with their expected JSON files."""
    base_dir = Path(dataset_dir) if dataset_dir else PROJECT_ROOT / "sample_documents"
    if not base_dir.exists():
        raise FileNotFoundError(f"Sample dataset directory not found: {base_dir}")

    docs_dir = base_dir / "resumes"
    expected_dir = base_dir / "expected" / "resumes"
    samples: list[DatasetSample] = []

    if docs_dir.exists() and expected_dir.exists():
        for doc_path in sorted(docs_dir.iterdir()):
            if not doc_path.is_file() or doc_path.name.startswith("."):
                continue
            expected_path = expected_dir / f"{doc_path.stem}.json"
            if not expected_path.exists():
                raise FileNotFoundError(
                    f"Missing expected JSON file for sample '{doc_path.name}': {expected_path}"
                )
            raw_expected = json.loads(expected_path.read_text(encoding="utf-8"))
            ResumeData.model_validate(raw_expected)
            samples.append(
                DatasetSample(
                    sample_id=doc_path.stem,
                    document_type="resume",
                    document_path=doc_path,
                    expected_path=expected_path,
                    expected_data=raw_expected,
                )
            )

    if not samples:
        raise ValueError(f"No resume evaluation samples found in {base_dir}")
    return samples


class _DeterministicMockGenAIClient:
    """Offline mock GenAI client returning pre-registered JSON per sample document."""

    def __init__(self, predictions_by_filename: dict[str, dict[str, Any]]) -> None:
        self._predictions = predictions_by_filename
        self.models = self

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        for filename, payload in self._predictions.items():
            if f"filename={filename}" in contents:
                return SimpleNamespace(
                    text=json.dumps(payload),
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=100,
                        candidates_token_count=80,
                        total_token_count=180,
                    ),
                )
        raise RuntimeError("No deterministic mock prediction registered for prompt.")


def create_mock_extraction_service(
    samples: list[DatasetSample],
    *,
    settings: Optional[Settings] = None,
    override_predictions: Optional[dict[str, dict[str, Any]]] = None,
) -> ExtractionService:
    """Build an offline ExtractionService backed by deterministic mock predictions."""
    resolved_settings = settings or Settings(
        _env_file=None,
        gemini_api_key="AIzaSyMockEvalKey123456789012345678",
        gemini_max_retries=0,
    )
    overrides = override_predictions or {}
    predictions_map = {
        sample.document_path.name: overrides.get(sample.sample_id, sample.expected_data)
        for sample in samples
    }
    mock_client = _DeterministicMockGenAIClient(predictions_map)
    gemini = GeminiService(settings=resolved_settings, client=mock_client)  # type: ignore[arg-type]
    return ExtractionService(
        settings=resolved_settings,
        document_reader=DocumentReader(settings=resolved_settings),
        gemini_service=gemini,
    )


class DatasetEvaluator:
    """Runs ExtractionService across a ground-truth resume dataset and computes metrics."""

    def __init__(
        self,
        extraction_service: ExtractionService,
        config: Optional[EvaluationConfig] = None,
    ) -> None:
        self.extraction_service = extraction_service
        self.config = config or EvaluationConfig()

    @staticmethod
    def _record_field_details(
        *,
        details: list[FieldEvaluationDetail],
        per_field_counts: dict[str, FieldCounts],
        per_field_raw: dict[str, FieldCounts],
    ) -> None:
        """Update per-field and macro-averaging accumulators consistently."""
        for detail in details:
            scoped_key = f"resume.{detail.field_name}"
            per_field_counts.setdefault(scoped_key, FieldCounts()).add_outcome(
                detail.status
            )
            per_field_raw.setdefault(detail.field_name, FieldCounts()).add_outcome(
                detail.status
            )

    def evaluate(
        self,
        samples: list[DatasetSample],
        *,
        mode: EvaluationMode,
    ) -> DatasetEvaluationReport:
        overall_counts = FieldCounts()
        per_field_counts: dict[str, FieldCounts] = {}
        per_field_raw: dict[str, FieldCounts] = {}

        exact_docs = 0
        successful = 0
        failed = 0
        val_errors = 0
        val_warnings = 0
        sample_results: list[SampleEvaluationResult] = []
        failed_cases: list[FailedCaseDetail] = []

        for sample in samples:
            try:
                res = self.extraction_service.extract_resume_from_file(
                    sample.document_path, include_few_shot=True
                )
            except Exception as exc:
                failed += 1
                err_report = getattr(exc, "report", None)
                err_count = len(err_report.errors) if err_report is not None else 0
                val_errors += err_count
                stage: Literal["extraction_error", "validation_error"] = (
                    "validation_error" if err_report is not None else "extraction_error"
                )
                sample_results.append(
                    SampleEvaluationResult(
                        sample_id=sample.sample_id,
                        document_type="resume",
                        extraction_succeeded=False,
                        validation_is_valid=False,
                        validation_error_count=err_count,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )
                )
                failed_cases.append(
                    FailedCaseDetail(
                        sample_id=sample.sample_id,
                        document_type="resume",
                        failure_stage=stage,
                        error_message=str(exc),
                    )
                )
                missed_details, missed_counts, _ = evaluate_document_fields(
                    sample.expected_data, {}, self.config
                )
                overall_counts.merge(missed_counts)
                self._record_field_details(
                    details=missed_details,
                    per_field_counts=per_field_counts,
                    per_field_raw=per_field_raw,
                )
                continue

            successful += 1
            val_errors += len(res.validation_report.errors)
            val_warnings += len(res.validation_report.warnings)

            extracted_dict = res.data.model_dump(mode="json")
            details, doc_counts, exact_match = evaluate_document_fields(
                sample.expected_data, extracted_dict, self.config
            )

            overall_counts.merge(doc_counts)
            if exact_match:
                exact_docs += 1

            self._record_field_details(
                details=details,
                per_field_counts=per_field_counts,
                per_field_raw=per_field_raw,
            )

            sample_results.append(
                SampleEvaluationResult(
                    sample_id=sample.sample_id,
                    document_type="resume",
                    extraction_succeeded=True,
                    validation_is_valid=res.validation_report.is_valid,
                    validation_error_count=len(res.validation_report.errors),
                    validation_warning_count=len(res.validation_report.warnings),
                    exact_match=exact_match,
                    field_details=details,
                )
            )

            mismatches = [d for d in details if d.status not in {"tp", "tn"}]
            if mismatches:
                failed_cases.append(
                    FailedCaseDetail(
                        sample_id=sample.sample_id,
                        document_type="resume",
                        failure_stage="field_mismatch",
                        mismatched_fields=mismatches,
                    )
                )

        resume_summary = summarize_counts(
            overall_counts,
            per_field_counts=per_field_raw,
            total_documents=len(samples),
            exact_match_documents=exact_docs,
        )
        overall_summary = summarize_counts(
            overall_counts,
            per_field_counts=per_field_counts,
            total_documents=len(samples),
            exact_match_documents=exact_docs,
        )

        field_summaries: dict[str, MetricSummary] = {
            field_key: summarize_counts(fc, total_documents=len(samples))
            for field_key, fc in sorted(per_field_counts.items())
        }

        disclaimer = (
            "MOCK MODE: Uses deterministic synthetic mock outputs to verify pipeline wiring and "
            "metric computation. Mock scores DO NOT represent real Gemini extraction accuracy."
            if mode == "mock"
            else "LIVE MODE: Evaluated against live Google Gemini API responses."
        )

        settings = self.extraction_service.settings
        return DatasetEvaluationReport(
            evaluation_mode=mode,
            mode_disclaimer=disclaimer,
            model_name=(
                "mock-deterministic-extractor"
                if mode == "mock"
                else settings.gemini_model
            ),
            configuration={
                "numeric_tolerance": self.config.numeric_tolerance,
                "normalize_text_case": self.config.normalize_text_case,
                "collapse_whitespace": self.config.collapse_whitespace,
                "temperature": settings.gemini_temperature,
            },
            dataset_size=len(samples),
            successful_extractions=successful,
            failed_extractions=failed,
            validation_error_count=val_errors,
            validation_warning_count=val_warnings,
            resume_metrics=resume_summary,
            overall_metrics=overall_summary,
            field_metrics=field_summaries,
            failed_cases=failed_cases,
            sample_results=sample_results,
        )
