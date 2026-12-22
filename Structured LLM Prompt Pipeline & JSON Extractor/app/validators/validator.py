"""Centralized 3-layer validation engine (structural, semantic, evidence) for Resume analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.schemas.common import AmbiguityIndicator, RequiredEvidence
from app.schemas.resume import ResumeData

DocumentType = Literal["resume"]
ValidationSeverity = Literal["error", "warning"]
ValidationCategory = Literal["structural", "semantic", "evidence", "ambiguity"]

_WHITESPACE_COLLAPSE = re.compile(r"\s+")


@dataclass(frozen=True)
class ValidatorConfig:
    """Configurable business-rule strictness toggles for resume validation."""

    strict_url_validation: bool = False
    require_evidence_quotes: bool = True


class ValidationIssue(BaseModel):
    """Single structured error or warning emitted by the validation pipeline."""

    model_config = ConfigDict(extra="forbid")

    code: str
    field: str
    message: str
    severity: ValidationSeverity
    category: ValidationCategory
    details: Optional[dict[str, Any]] = None

    def to_error_dict(self) -> dict[str, Any]:
        """Convert issue into a dictionary backward-compatible with ExtractionValidationError."""
        return {
            "field": self.field,
            "message": self.message,
            "type": self.code.lower(),
            "code": self.code,
            "severity": self.severity,
            "category": self.category,
        }


class ValidationReport(BaseModel):
    """Structured report summarizing structural, semantic, evidence, and ambiguity checks."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    document_type: DocumentType
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    checks_performed: list[str] = Field(default_factory=list)


class ExtractionValidationError(Exception):
    """Raised when extracted output fails hard structural or configured semantic validation."""

    def __init__(
        self,
        message: str,
        errors: list[dict[str, Any]],
        report: Optional[ValidationReport] = None,
    ) -> None:
        super().__init__(message)
        self.errors = errors
        self.report = report


def _normalize_for_quote_match(text: str) -> str:
    """Collapse runs of whitespace and lowercase for resilient verbatim quote checking."""
    return _WHITESPACE_COLLAPSE.sub(" ", text).strip().lower()


def _quote_exists_in_document(quote: str, document_text: str) -> bool:
    """Return True if normalized quote appears in normalized source text (provenance only)."""
    norm_quote = _normalize_for_quote_match(quote)
    norm_doc = _normalize_for_quote_match(document_text)
    if not norm_quote or not norm_doc:
        return False
    return norm_quote in norm_doc


def _is_valid_http_url(url: str) -> bool:
    """Validate that a URL has an http/https scheme and a plausible network host."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = parsed.netloc
    if not host or " " in host:
        return False
    return "." in host or host.startswith("localhost")


class ExtractionValidator:
    """Centralized 3-layer validator for ResumeData."""

    def __init__(self, config: Optional[ValidatorConfig] = None) -> None:
        self.config = config or ValidatorConfig()

    def validate_resume_payload(
        self,
        payload: Any,
        *,
        document_text: Optional[str] = None,
    ) -> tuple[Optional[ResumeData], ValidationReport]:
        """Run structural, semantic, evidence, and ambiguity validation on raw resume JSON."""
        model, issues, checks = self._validate_structural(payload)
        if model is None:
            return None, self._build_report(issues, checks)

        self._validate_resume_semantics(model, issues, checks)
        self._validate_resume_evidence_and_ambiguities(
            model, issues, checks, document_text
        )
        return model, self._build_report(issues, checks)

    def validate_resume_model(
        self,
        resume: ResumeData,
        *,
        document_text: Optional[str] = None,
    ) -> ValidationReport:
        """Run semantic, evidence, and ambiguity checks on an already-constructed ResumeData."""
        issues: list[ValidationIssue] = []
        checks: list[str] = ["structural_schema_validation"]
        self._validate_resume_semantics(resume, issues, checks)
        self._validate_resume_evidence_and_ambiguities(
            resume, issues, checks, document_text
        )
        return self._build_report(issues, checks)

    # ------------------------------------------------------------------
    # Layer 1: Structural Validation
    # ------------------------------------------------------------------

    def _validate_structural(
        self,
        payload: Any,
    ) -> tuple[Optional[ResumeData], list[ValidationIssue], list[str]]:
        checks = ["structural_schema_validation"]
        issues: list[ValidationIssue] = []
        try:
            model = ResumeData.model_validate(payload)
            return model, issues, checks
        except ValidationError as exc:
            for err in exc.errors():
                field_path = ".".join(str(part) for part in err.get("loc", ())) or "__root__"
                issues.append(
                    ValidationIssue(
                        code="STRUCTURAL_SCHEMA_ERROR",
                        field=field_path,
                        message=err.get("msg", "Structural validation failed."),
                        severity="error",
                        category="structural",
                        details={"pydantic_type": err.get("type", "value_error")},
                    )
                )
            return None, issues, checks

    # ------------------------------------------------------------------
    # Layer 2: Resume Semantic Business Rules
    # ------------------------------------------------------------------

    def _validate_resume_semantics(
        self,
        resume: ResumeData,
        issues: list[ValidationIssue],
        checks: list[str],
    ) -> None:
        url_severity: ValidationSeverity = (
            "error" if self.config.strict_url_validation else "warning"
        )

        # 1. Non-current employment missing end_date
        checks.append("resume_employment_consistency")
        for idx, exp in enumerate(resume.work_experience):
            if exp.is_current is False and exp.end_date is None:
                issues.append(
                    ValidationIssue(
                        code="RESUME_NON_CURRENT_MISSING_END_DATE",
                        field=f"work_experience[{idx}].end_date",
                        message=(
                            f"Work experience at '{exp.company}' is marked non-current "
                            "(is_current=False) without an end_date."
                        ),
                        severity="warning",
                        category="semantic",
                    )
                )

        # 2. Project URL validation
        checks.append("resume_project_urls")
        for idx, project in enumerate(resume.projects):
            if project.url is not None and not _is_valid_http_url(project.url):
                issues.append(
                    ValidationIssue(
                        code="RESUME_INVALID_URL",
                        field=f"projects[{idx}].url",
                        message=f"Project '{project.name}' has an invalid or malformed URL: '{project.url}'.",
                        severity=url_severity,
                        category="semantic",
                        details={"url": project.url},
                    )
                )

        # 3. Duplicate detection across skills, education, work experience, certifications
        checks.append("resume_duplicate_detection")
        seen_skills: set[str] = set()
        for idx, skill in enumerate(resume.technical_skills.value):
            norm_skill = skill.strip().lower()
            if norm_skill in seen_skills:
                issues.append(
                    ValidationIssue(
                        code="RESUME_DUPLICATE_SKILL",
                        field=f"technical_skills.value[{idx}]",
                        message=f"Duplicate technical skill detected: '{skill}'.",
                        severity="warning",
                        category="semantic",
                    )
                )
            seen_skills.add(norm_skill)

        seen_edu: set[tuple[str, str, Any, Any]] = set()
        for idx, edu in enumerate(resume.education):
            key = (
                edu.institution.lower(),
                (edu.degree or "").lower(),
                edu.start_date,
                edu.end_date,
            )
            if key in seen_edu:
                issues.append(
                    ValidationIssue(
                        code="RESUME_DUPLICATE_EDUCATION",
                        field=f"education[{idx}]",
                        message=f"Duplicate education entry detected for '{edu.institution}'.",
                        severity="warning",
                        category="semantic",
                    )
                )
            seen_edu.add(key)

        seen_exp: set[tuple[str, str, Any, Any]] = set()
        for idx, exp in enumerate(resume.work_experience):
            key = (exp.company.lower(), exp.job_title.lower(), exp.start_date, exp.end_date)
            if key in seen_exp:
                issues.append(
                    ValidationIssue(
                        code="RESUME_DUPLICATE_EXPERIENCE",
                        field=f"work_experience[{idx}]",
                        message=f"Duplicate work experience entry detected at '{exp.company}' ({exp.job_title}).",
                        severity="warning",
                        category="semantic",
                    )
                )
            seen_exp.add(key)

        seen_certs: set[tuple[str, str]] = set()
        for idx, cert in enumerate(resume.certifications):
            key = (cert.name.lower(), (cert.issuer or "").lower())
            if key in seen_certs:
                issues.append(
                    ValidationIssue(
                        code="RESUME_DUPLICATE_CERTIFICATION",
                        field=f"certifications[{idx}]",
                        message=f"Duplicate certification entry detected: '{cert.name}'.",
                        severity="warning",
                        category="semantic",
                    )
                )
            seen_certs.add(key)

    # ------------------------------------------------------------------
    # Layer 3: Evidence Grounding & Ambiguity Preservation
    # ------------------------------------------------------------------

    def _check_evidence_wrapper(
        self,
        *,
        field_name: str,
        wrapper: RequiredEvidence[Any],
        require_quote: bool,
        document_text: Optional[str],
        issues: list[ValidationIssue],
    ) -> None:
        has_value = wrapper.value is not None and wrapper.value != []
        if require_quote and has_value and not wrapper.source_quote:
            issues.append(
                ValidationIssue(
                    code="EVIDENCE_MISSING_QUOTE",
                    field=f"{field_name}.source_quote",
                    message=f"No supporting source_quote was provided for '{field_name}'.",
                    severity="warning",
                    category="evidence",
                )
            )
        elif wrapper.source_quote and document_text is not None:
            if not _quote_exists_in_document(wrapper.source_quote, document_text):
                issues.append(
                    ValidationIssue(
                        code="EVIDENCE_QUOTE_MISMATCH",
                        field=f"{field_name}.source_quote",
                        message=(
                            f"source_quote for '{field_name}' was not found verbatim in the source document."
                        ),
                        severity="warning",
                        category="evidence",
                        details={"source_quote": wrapper.source_quote},
                    )
                )

        if wrapper.is_ambiguous:
            issues.append(
                ValidationIssue(
                    code="MODEL_REPORTED_AMBIGUITY",
                    field=field_name,
                    message=wrapper.ambiguity_reason or f"Field '{field_name}' marked ambiguous.",
                    severity="warning",
                    category="ambiguity",
                )
            )

    def _check_entry_quote(
        self,
        *,
        field_name: str,
        source_quote: Optional[str],
        require_quote: bool,
        document_text: Optional[str],
        issues: list[ValidationIssue],
    ) -> None:
        if require_quote and not source_quote:
            issues.append(
                ValidationIssue(
                    code="EVIDENCE_MISSING_QUOTE",
                    field=f"{field_name}.source_quote",
                    message=f"No supporting source_quote was provided for '{field_name}'.",
                    severity="warning",
                    category="evidence",
                )
            )
        elif source_quote and document_text is not None:
            if not _quote_exists_in_document(source_quote, document_text):
                issues.append(
                    ValidationIssue(
                        code="EVIDENCE_QUOTE_MISMATCH",
                        field=f"{field_name}.source_quote",
                        message=(
                            f"source_quote for '{field_name}' was not found verbatim in the source document."
                        ),
                        severity="warning",
                        category="evidence",
                        details={"source_quote": source_quote},
                    )
                )

    def _append_document_ambiguities(
        self,
        ambiguities: list[AmbiguityIndicator],
        issues: list[ValidationIssue],
    ) -> None:
        for item in ambiguities:
            issues.append(
                ValidationIssue(
                    code="MODEL_REPORTED_AMBIGUITY",
                    field=item.field_name,
                    message=item.reason,
                    severity="warning",
                    category="ambiguity",
                    details=(
                        {"source_excerpt": item.source_excerpt}
                        if item.source_excerpt
                        else None
                    ),
                )
            )

    def _validate_resume_evidence_and_ambiguities(
        self,
        resume: ResumeData,
        issues: list[ValidationIssue],
        checks: list[str],
        document_text: Optional[str],
    ) -> None:
        checks.extend(["evidence_quote_verification", "ambiguity_preservation"])
        req = self.config.require_evidence_quotes

        self._check_evidence_wrapper(
            field_name="technical_skills",
            wrapper=resume.technical_skills,
            require_quote=req,
            document_text=document_text,
            issues=issues,
        )

        for idx, edu in enumerate(resume.education):
            self._check_entry_quote(
                field_name=f"education[{idx}]",
                source_quote=edu.source_quote,
                require_quote=req,
                document_text=document_text,
                issues=issues,
            )
        for idx, exp in enumerate(resume.work_experience):
            self._check_entry_quote(
                field_name=f"work_experience[{idx}]",
                source_quote=exp.source_quote,
                require_quote=req,
                document_text=document_text,
                issues=issues,
            )
        for idx, proj in enumerate(resume.projects):
            self._check_entry_quote(
                field_name=f"projects[{idx}]",
                source_quote=proj.source_quote,
                require_quote=req,
                document_text=document_text,
                issues=issues,
            )
        for idx, cert in enumerate(resume.certifications):
            self._check_entry_quote(
                field_name=f"certifications[{idx}]",
                source_quote=cert.source_quote,
                require_quote=req,
                document_text=document_text,
                issues=issues,
            )

        self._append_document_ambiguities(resume.ambiguities, issues)

    @staticmethod
    def _build_report(
        issues: list[ValidationIssue],
        checks: list[str],
    ) -> ValidationReport:
        errors = [issue for issue in issues if issue.severity == "error"]
        warnings = [issue for issue in issues if issue.severity == "warning"]
        return ValidationReport(
            is_valid=len(errors) == 0,
            document_type="resume",
            errors=errors,
            warnings=warnings,
            checks_performed=checks,
        )
