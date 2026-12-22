"""Command-line evaluation runner supporting strict mock and live modes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from app.config import PROJECT_ROOT, Settings
from app.evaluation.evaluator import (
    DatasetEvaluationReport,
    DatasetEvaluator,
    EvaluationMode,
    create_mock_extraction_service,
    load_sample_dataset,
)
from app.evaluation.metrics import EvaluationConfig
from app.services.extraction_service import ExtractionService


def format_summary_text(report: DatasetEvaluationReport) -> str:
    """Render a clean human-readable summary of an evaluation run."""
    lines = [
        f"=== IntelliExtract AI Evaluation Report ({report.evaluation_mode.upper()} MODE) ===",
        report.mode_disclaimer,
        f"Model: {report.model_name}",
        (
            f"Dataset Size: {report.dataset_size} | "
            f"Succeeded: {report.successful_extractions} | "
            f"Failed: {report.failed_extractions}"
        ),
        (
            f"Validation Errors: {report.validation_error_count} | "
            f"Validation Warnings: {report.validation_warning_count}"
        ),
        "",
        "--- Overall Metrics ---",
        (
            f"Micro P/R/F1: {report.overall_metrics.precision:.4f} / "
            f"{report.overall_metrics.recall:.4f} / {report.overall_metrics.f1:.4f}"
        ),
        (
            f"Macro P/R/F1: {report.overall_metrics.macro_precision:.4f} / "
            f"{report.overall_metrics.macro_recall:.4f} / {report.overall_metrics.macro_f1:.4f}"
        ),
        (
            f"Exact-Match Acc: {report.overall_metrics.exact_match_accuracy:.4f} | "
            f"Field Acc: {report.overall_metrics.field_level_accuracy:.4f}"
        ),
        (
            f"Missing-Field Rate: {report.overall_metrics.missing_field_rate:.4f} | "
            f"Unexpected-Field Rate: {report.overall_metrics.unexpected_field_rate:.4f}"
        ),
        "",
        f"Resumes ({report.resume_metrics.total_documents} docs) -> "
        f"F1={report.resume_metrics.f1:.4f}, ExactMatch={report.resume_metrics.exact_match_accuracy:.4f}",
    ]
    if report.failed_cases:
        lines.append("")
        lines.append(f"Failed / Mismatched Cases ({len(report.failed_cases)}):")
        for case in report.failed_cases:
            lines.append(f"  - {case.sample_id} ({case.document_type}): {case.failure_stage}")
    return "\n".join(lines)


def run_evaluation(
    *,
    mode: EvaluationMode = "mock",
    dataset_dir: Optional[Path] = None,
    output_json: Optional[Path] = None,
    numeric_tolerance: float = 0.01,
) -> DatasetEvaluationReport:
    """Execute evaluation dataset in explicit mock or live mode without silent fallback."""
    samples = load_sample_dataset(dataset_dir)
    eval_config = EvaluationConfig(numeric_tolerance=numeric_tolerance)

    if mode == "live":
        settings = Settings()
        if not settings.has_valid_gemini_api_key():
            raise RuntimeError(
                "Live evaluation requested, but GEMINI_API_KEY is not configured. "
                "Configure .env or pass --mode mock explicitly (never falling back silently)."
            )
        service = ExtractionService(settings=settings)
    else:
        service = create_mock_extraction_service(samples)

    evaluator = DatasetEvaluator(extraction_service=service, config=eval_config)
    report = evaluator.evaluate(samples, mode=mode)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(report.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run IntelliExtract AI field-level extraction evaluation."
    )
    parser.add_argument(
        "--mode",
        choices=("mock", "live"),
        default="mock",
        help="Evaluation mode: deterministic 'mock' or 'live' Gemini API.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "sample_documents",
        help="Path to sample_documents directory.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the JSON evaluation report.",
    )
    parser.add_argument(
        "--numeric-tolerance",
        type=float,
        default=0.01,
        help="Numeric comparison tolerance.",
    )
    args = parser.parse_args(argv)

    try:
        report = run_evaluation(
            mode=args.mode,
            dataset_dir=args.dataset_dir,
            output_json=args.output_json,
            numeric_tolerance=args.numeric_tolerance,
        )
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(format_summary_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
