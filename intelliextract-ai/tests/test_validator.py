"""Unit and integration tests for centralized Resume ExtractionValidator."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.config import Settings
from app.services.extraction_service import (
    ExtractionService,
    ExtractionValidationError,
)
from app.services.gemini_service import GeminiService
from app.validators import (
    ExtractionValidator,
    ValidationReport,
    ValidatorConfig,
)


def _sample_resume_doc() -> str:
    return (
        "Ananya Sharma\n"
        "ananya.sharma@example.com | +91-9811122233 | Pune, India\n"
        "Technical Skills: Python, FastAPI, Pydantic V2\n"
        "Education: B.E. Computer Engineering, PICT (2019-08-01 to 2023-05-30)\n"
        "Experience: Junior ML Engineer, CloudVertex Systems (2025-07-01 to Present)\n"
        "Projects: IntelliExtract AI (https://github.com/example/intelliextract-ai)\n"
        "Certifications: GCP ML Engineer (2025-09-01)"
    )


def _sample_resume_payload() -> dict:
    return {
        "full_name": "Ananya Sharma",
        "email": "ananya.sharma@example.com",
        "phone_number": "+91-9811122233",
        "location": "Pune, India",
        "professional_summary": None,
        "technical_skills": {
            "value": ["Python", "FastAPI", "Pydantic V2"],
            "source_quote": "Technical Skills: Python, FastAPI, Pydantic V2",
            "is_ambiguous": False,
        },
        "education": [
            {
                "institution": "PICT",
                "degree": "B.E.",
                "field_of_study": "Computer Engineering",
                "start_date": "2019-08-01",
                "end_date": "2023-05-30",
                "grade_or_gpa": None,
                "source_quote": "B.E. Computer Engineering, PICT (2019-08-01 to 2023-05-30)",
            }
        ],
        "work_experience": [
            {
                "company": "CloudVertex Systems",
                "job_title": "Junior ML Engineer",
                "location": None,
                "start_date": "2025-07-01",
                "end_date": None,
                "is_current": True,
                "responsibilities": [],
                "source_quote": "Junior ML Engineer, CloudVertex Systems (2025-07-01 to Present)",
            }
        ],
        "projects": [
            {
                "name": "IntelliExtract AI",
                "description": None,
                "technologies": ["Python", "FastAPI"],
                "url": "https://github.com/example/intelliextract-ai",
                "source_quote": "IntelliExtract AI (https://github.com/example/intelliextract-ai)",
            }
        ],
        "certifications": [
            {
                "name": "GCP ML Engineer",
                "issuer": "Google Cloud",
                "issue_date": "2025-09-01",
                "expiry_date": None,
                "credential_id": None,
                "source_quote": "GCP ML Engineer (2025-09-01)",
            }
        ],
        "languages": [],
        "ambiguities": [],
    }


def test_valid_resume_produces_clean_validation_report() -> None:
    validator = ExtractionValidator()
    model, report = validator.validate_resume_payload(
        _sample_resume_payload(), document_text=_sample_resume_doc()
    )

    assert model is not None
    assert isinstance(report, ValidationReport)
    assert report.is_valid is True
    assert report.document_type == "resume"
    assert report.errors == []
    assert report.warnings == []
    assert "structural_schema_validation" in report.checks_performed
    assert "resume_employment_consistency" in report.checks_performed
    assert "evidence_quote_verification" in report.checks_performed


def test_resume_invalid_employment_and_current_dates_are_structural_errors() -> None:
    payload = _sample_resume_payload()
    payload["work_experience"][0]["end_date"] = "2026-01-01"
    model, report = ExtractionValidator().validate_resume_payload(payload)

    assert model is None
    assert report.is_valid is False
    assert report.errors[0].code == "STRUCTURAL_SCHEMA_ERROR"
    assert report.errors[0].category == "structural"
    assert report.errors[0].severity == "error"

    payload2 = _sample_resume_payload()
    payload2["work_experience"][0]["is_current"] = False
    payload2["work_experience"][0]["start_date"] = "2025-07-01"
    payload2["work_experience"][0]["end_date"] = "2024-01-01"
    model2, report2 = ExtractionValidator().validate_resume_payload(payload2)
    assert model2 is None
    assert report2.is_valid is False


def test_resume_non_current_missing_end_date_emits_warning() -> None:
    payload = _sample_resume_payload()
    payload["work_experience"][0]["is_current"] = False
    payload["work_experience"][0]["end_date"] = None
    _, report = ExtractionValidator().validate_resume_payload(
        payload, document_text=_sample_resume_doc()
    )

    assert report.is_valid is True
    assert any(w.code == "RESUME_NON_CURRENT_MISSING_END_DATE" for w in report.warnings)


def test_resume_invalid_url_and_strict_mode() -> None:
    payload = _sample_resume_payload()
    payload["projects"][0]["url"] = "not-a-valid-url"

    _, warn_report = ExtractionValidator().validate_resume_payload(
        payload, document_text=_sample_resume_doc()
    )
    assert warn_report.is_valid is True
    assert any(
        w.code == "RESUME_INVALID_URL" and w.field == "projects[0].url"
        for w in warn_report.warnings
    )

    strict_validator = ExtractionValidator(ValidatorConfig(strict_url_validation=True))
    _, err_report = strict_validator.validate_resume_payload(
        payload, document_text=_sample_resume_doc()
    )
    assert err_report.is_valid is False
    assert any(
        e.code == "RESUME_INVALID_URL" and e.severity == "error"
        for e in err_report.errors
    )


def test_resume_missing_optional_fields_still_valid() -> None:
    sparse_payload = {
        "full_name": "Kiran Patel",
        "email": None,
        "phone_number": None,
        "location": None,
        "professional_summary": None,
        "technical_skills": {"value": [], "source_quote": None, "is_ambiguous": False},
        "education": [],
        "work_experience": [],
        "projects": [],
        "certifications": [],
        "languages": [],
        "ambiguities": [],
    }
    model, report = ExtractionValidator().validate_resume_payload(
        sparse_payload, document_text="Kiran Patel"
    )
    assert model is not None
    assert report.is_valid is True
    assert report.errors == []


def test_resume_duplicate_entries_detected() -> None:
    payload = _sample_resume_payload()
    payload["technical_skills"]["value"] = ["Python", "python", "FastAPI"]
    payload["education"].append(payload["education"][0].copy())
    payload["work_experience"].append(payload["work_experience"][0].copy())
    payload["certifications"].append(payload["certifications"][0].copy())
    _, report = ExtractionValidator().validate_resume_payload(
        payload, document_text=_sample_resume_doc()
    )
    codes = {w.code for w in report.warnings}
    assert "RESUME_DUPLICATE_SKILL" in codes
    assert "RESUME_DUPLICATE_EDUCATION" in codes
    assert "RESUME_DUPLICATE_EXPERIENCE" in codes
    assert "RESUME_DUPLICATE_CERTIFICATION" in codes


def test_evidence_quote_matching_resilient_to_line_breaks_and_flags_mismatches() -> None:
    doc_with_newlines = _sample_resume_doc().replace(
        "Technical Skills: Python, FastAPI, Pydantic V2",
        "Technical Skills:\n  Python, FastAPI, Pydantic V2",
    )
    payload = _sample_resume_payload()
    _, clean_report = ExtractionValidator().validate_resume_payload(
        payload, document_text=doc_with_newlines
    )
    assert not any(w.category == "evidence" for w in clean_report.warnings)

    payload["technical_skills"]["source_quote"] = "Fabricated Skills Line 999"
    payload["projects"][0]["source_quote"] = None
    _, mismatch_report = ExtractionValidator().validate_resume_payload(
        payload, document_text=_sample_resume_doc()
    )
    codes_by_field = {w.field: w.code for w in mismatch_report.warnings}
    assert codes_by_field["technical_skills.source_quote"] == "EVIDENCE_QUOTE_MISMATCH"
    assert codes_by_field["projects[0].source_quote"] == "EVIDENCE_MISSING_QUOTE"


def test_ambiguity_indicators_preserved_in_validation_report() -> None:
    payload = _sample_resume_payload()
    payload["technical_skills"]["is_ambiguous"] = True
    payload["technical_skills"]["ambiguity_reason"] = "Unclear tool proficiency."
    payload["ambiguities"] = [
        {
            "field_name": "work_experience[0].start_date",
            "reason": "Year-only date provided.",
            "source_excerpt": "CloudVertex Systems (2025)",
        }
    ]
    _, report = ExtractionValidator().validate_resume_payload(
        payload, document_text=_sample_resume_doc()
    )
    ambig_warnings = [w for w in report.warnings if w.category == "ambiguity"]
    assert len(ambig_warnings) == 2
    assert all(w.code == "MODEL_REPORTED_AMBIGUITY" for w in ambig_warnings)


def test_extraction_service_exposes_validation_report_and_blocks_strict_failures(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    settings = Settings(
        _env_file=env_file,
        gemini_api_key="AIzaSyTestFakeKey123456789012345678",
        gemini_max_retries=0,
    )

    bad_url_payload = _sample_resume_payload()
    bad_url_payload["projects"][0]["url"] = "not-a-url"

    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(bad_url_payload), usage_metadata=None
    )
    gemini = GeminiService(settings=settings, client=fake_client)

    default_service = ExtractionService(settings=settings, gemini_service=gemini)
    result = default_service.extract_resume_from_text(_sample_resume_doc())
    assert result.validation_report.is_valid is True
    assert any(w.code == "RESUME_INVALID_URL" for w in result.validation_report.warnings)

    strict_service = ExtractionService(
        settings=settings,
        gemini_service=gemini,
        validator=ExtractionValidator(ValidatorConfig(strict_url_validation=True)),
    )
    try:
        strict_service.extract_resume_from_text(_sample_resume_doc())
        raise AssertionError("Expected ExtractionValidationError")
    except ExtractionValidationError as exc:
        assert exc.report is not None
        assert exc.report.is_valid is False
        assert exc.report.errors[0].code == "RESUME_INVALID_URL"
