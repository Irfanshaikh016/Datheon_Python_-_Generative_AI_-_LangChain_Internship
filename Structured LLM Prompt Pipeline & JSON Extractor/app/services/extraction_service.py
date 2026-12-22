"""Reusable document extraction orchestration service for Resume analysis."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from app.config import Settings, get_settings
from app.prompts.resume_prompt import build_resume_prompt
from app.schemas.resume import ResumeData
from app.services.gemini_service import GeminiService, GeminiServiceError, TokenUsage
from app.utils.document_reader import DocumentContent, DocumentReader
from app.utils.logger import get_logger, log_event
from app.validators.validator import (
    ExtractionValidationError,
    ExtractionValidator,
    ValidationReport,
)


@dataclass(frozen=True)
class ExtractionMetadata:
    """Operational metadata recorded for each extraction run."""

    request_id: str
    model: str
    latency_ms: float
    attempts: int
    token_usage: TokenUsage
    source_filename: Optional[str]
    source_file_type: str
    source_metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ResumeExtractionResult:
    """Complete validated output and validation report for resume extraction."""

    document_type: Literal["resume"]
    data: ResumeData
    metadata: ExtractionMetadata
    validation_report: ValidationReport


class ExtractionService:
    """Orchestrates document reading, prompt construction, Gemini calls, and centralized validation."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        document_reader: Optional[DocumentReader] = None,
        gemini_service: Optional[GeminiService] = None,
        validator: Optional[ExtractionValidator] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.document_reader = document_reader or DocumentReader(settings=self.settings)
        self.gemini_service = gemini_service or GeminiService(settings=self.settings)
        self.validator = validator or ExtractionValidator()
        self.logger = get_logger(
            "intelliextract.extraction", level=self.settings.log_level
        )

    def extract_resume_from_text(
        self,
        text: str,
        *,
        source_name: Optional[str] = None,
        include_few_shot: bool = True,
        extra_instructions: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> ResumeExtractionResult:
        """Extract and validate resume data from raw text input."""
        req_id = request_id or uuid.uuid4().hex[:12]
        document = self.document_reader.read_raw_text(text, source_name=source_name)
        return self._run_resume_pipeline(
            document,
            include_few_shot=include_few_shot,
            extra_instructions=extra_instructions,
            request_id=req_id,
        )

    def extract_resume_from_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        include_few_shot: bool = True,
        extra_instructions: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> ResumeExtractionResult:
        """Extract and validate resume data from an uploaded file payload."""
        req_id = request_id or uuid.uuid4().hex[:12]
        document = self.document_reader.read_bytes(data, filename=filename)
        return self._run_resume_pipeline(
            document,
            include_few_shot=include_few_shot,
            extra_instructions=extra_instructions,
            request_id=req_id,
        )

    def extract_resume_from_file(
        self,
        file_path: Path | str,
        *,
        include_few_shot: bool = True,
        extra_instructions: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> ResumeExtractionResult:
        """Extract and validate resume data from a file path on disk."""
        req_id = request_id or uuid.uuid4().hex[:12]
        document = self.document_reader.read_file(file_path)
        return self._run_resume_pipeline(
            document,
            include_few_shot=include_few_shot,
            extra_instructions=extra_instructions,
            request_id=req_id,
        )

    def _run_resume_pipeline(
        self,
        document: DocumentContent,
        *,
        include_few_shot: bool,
        extra_instructions: Optional[str],
        request_id: str,
    ) -> ResumeExtractionResult:
        """Execute prompt build -> Gemini structured output -> centralized resume validation."""
        log_event(
            self.logger,
            logging.INFO,
            "Starting resume extraction pipeline",
            request_id=request_id,
            document_type="resume",
            file_type=document.file_type,
            filename=document.filename,
            char_count=document.metadata.get("char_count"),
        )

        prompt_bundle = build_resume_prompt(
            document.text,
            include_few_shot=include_few_shot,
            source_filename=document.filename,
            extra_instructions=extra_instructions,
        )

        try:
            gemini_result = self.gemini_service.generate_structured(
                prompt=prompt_bundle.user_prompt,
                response_schema=prompt_bundle.response_schema,
                system_instruction=prompt_bundle.system_instruction,
                request_id=request_id,
            )
        except GeminiServiceError as exc:
            log_event(
                self.logger,
                logging.ERROR,
                "Resume extraction failed at Gemini API stage",
                request_id=request_id,
                document_type="resume",
                status="gemini_api_error",
                error_type=type(exc).__name__,
            )
            raise

        validated_model, report = self.validator.validate_resume_payload(
            gemini_result.parsed_json, document_text=document.text
        )
        if not report.is_valid or validated_model is None:
            formatted_errors = [err.to_error_dict() for err in report.errors]
            log_event(
                self.logger,
                logging.ERROR,
                "Resume extraction failed validation",
                request_id=request_id,
                document_type="resume",
                status="validation_error",
                error_count=len(formatted_errors),
            )
            raise ExtractionValidationError(
                f"Extracted resume data failed validation ({len(formatted_errors)} error(s)).",
                errors=formatted_errors,
                report=report,
            )

        warnings: list[str] = []
        if validated_model.ambiguities or validated_model.technical_skills.is_ambiguous:
            warnings.append(
                "One or more fields were flagged as ambiguous; review source quotes before downstream processing."
            )

        log_event(
            self.logger,
            logging.INFO,
            "Resume extraction completed successfully",
            request_id=request_id,
            document_type="resume",
            status="success",
            model=gemini_result.model,
            latency_ms=gemini_result.latency_ms,
            attempts=gemini_result.attempts,
            validation_warning_count=len(report.warnings),
        )

        metadata = ExtractionMetadata(
            request_id=request_id,
            model=gemini_result.model,
            latency_ms=gemini_result.latency_ms,
            attempts=gemini_result.attempts,
            token_usage=gemini_result.usage,
            source_filename=document.filename,
            source_file_type=document.file_type,
            source_metadata=document.metadata,
            warnings=warnings,
        )
        return ResumeExtractionResult(
            document_type="resume",
            data=validated_model,
            metadata=metadata,
            validation_report=report,
        )
