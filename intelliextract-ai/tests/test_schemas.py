"""Unit tests for Pydantic V2 Resume schemas."""

import pytest
from google.genai import _transformers
from pydantic import ValidationError

from app.schemas import ResumeData


def _valid_resume_payload() -> dict:
    return {
        "full_name": "Aarav Mehta",
        "email": "aarav.mehta@example.com",
        "phone_number": "+91-9876543210",
        "location": "Bengaluru, India",
        "professional_summary": "Backend and AI engineer focused on Python and LLM pipelines.",
        "technical_skills": {
            "value": ["Python", "FastAPI", "Pydantic", "Google Gemini API", "Docker"],
            "source_quote": "Skills: Python, FastAPI, Pydantic, Google Gemini API, Docker",
            "is_ambiguous": False,
        },
        "education": [
            {
                "institution": "National Institute of Technology",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_date": "2020-08-01",
                "end_date": "2024-05-15",
                "grade_or_gpa": "8.9 CGPA",
                "source_quote": "B.Tech in Computer Science, NIT (2020 - 2024) | 8.9 CGPA",
            }
        ],
        "work_experience": [
            {
                "company": "FinTech Labs",
                "job_title": "AI Engineering Intern",
                "location": "Remote",
                "start_date": "2024-06-01",
                "end_date": None,
                "is_current": True,
                "responsibilities": [
                    "Built document parsing APIs with FastAPI and Pydantic V2."
                ],
                "source_quote": "AI Engineering Intern, FinTech Labs (June 2024 - Present)",
            }
        ],
        "projects": [
            {
                "name": "IntelliExtract AI",
                "description": "Structured JSON extraction service powered by Gemini.",
                "technologies": ["Python", "FastAPI", "google-genai"],
                "url": "https://github.com/example/intelliextract-ai",
                "source_quote": "IntelliExtract AI: Structured JSON extraction service.",
            }
        ],
        "certifications": [
            {
                "name": "Google Cloud Associate Engineer",
                "issuer": "Google Cloud",
                "issue_date": "2025-01-15",
                "expiry_date": "2028-01-15",
                "credential_id": "GCP-99123",
                "source_quote": "Google Cloud Associate Engineer (Issued Jan 2025)",
            }
        ],
        "languages": [
            {"language": "English", "proficiency": "Fluent"},
            {"language": "Hindi", "proficiency": "Native"},
        ],
        "ambiguities": [],
    }


def test_valid_full_resume() -> None:
    resume = ResumeData.model_validate(_valid_resume_payload())
    assert resume.full_name == "Aarav Mehta"
    assert resume.email == "aarav.mehta@example.com"
    assert resume.technical_skills.value == [
        "Python",
        "FastAPI",
        "Pydantic",
        "Google Gemini API",
        "Docker",
    ]
    assert resume.work_experience[0].is_current is True
    assert len(resume.projects) == 1
    assert len(resume.certifications) == 1
    assert len(resume.languages) == 2


def test_valid_minimal_resume_with_nulls() -> None:
    payload = {
        "full_name": "Priya Nair",
        "technical_skills": {"value": []},
    }
    resume = ResumeData.model_validate(payload)
    assert resume.email is None
    assert resume.phone_number is None
    assert resume.education == []
    assert resume.work_experience == []
    assert resume.projects == []
    assert resume.certifications == []
    assert resume.languages == []


def test_resume_with_ambiguity_indicator() -> None:
    payload = _valid_resume_payload()
    payload["technical_skills"] = {
        "value": ["Python", "SQL"],
        "source_quote": "Skills: Python / SQL (basic?)",
        "is_ambiguous": True,
        "ambiguity_reason": "Unclear proficiency level.",
    }
    payload["ambiguities"] = [
        {
            "field_name": "work_experience[0].start_date",
            "reason": "Only year 2024 given.",
            "source_excerpt": "FinTech Labs (2024)",
        }
    ]
    resume = ResumeData.model_validate(payload)
    assert resume.technical_skills.is_ambiguous is True
    assert len(resume.ambiguities) == 1


def test_resume_requires_ambiguity_reason_when_flagged() -> None:
    payload = _valid_resume_payload()
    payload["technical_skills"]["is_ambiguous"] = True
    payload["technical_skills"]["ambiguity_reason"] = None
    with pytest.raises(ValidationError, match="ambiguity_reason must be provided"):
        ResumeData.model_validate(payload)


def test_resume_rejects_extra_fields_at_root_and_nested() -> None:
    payload = _valid_resume_payload()
    payload["age"] = 24
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ResumeData.model_validate(payload)

    nested = _valid_resume_payload()
    nested["education"][0]["honors"] = "Magna Cum Laude"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ResumeData.model_validate(nested)


def test_resume_rejects_invalid_email() -> None:
    payload = _valid_resume_payload()
    payload["email"] = "not-an-email"
    with pytest.raises(ValidationError, match="Invalid email format"):
        ResumeData.model_validate(payload)


@pytest.mark.parametrize(
    "bad_date",
    ["31-03-2026", "2026/03/31", "2026-02-30", "yesterday", 1700000000],
)
def test_resume_rejects_invalid_dates(bad_date: object) -> None:
    payload = _valid_resume_payload()
    payload["education"][0]["start_date"] = bad_date
    with pytest.raises(ValidationError):
        ResumeData.model_validate(payload)


def test_resume_rejects_invalid_timelines() -> None:
    payload = _valid_resume_payload()
    payload["education"][0]["start_date"] = "2024-01-01"
    payload["education"][0]["end_date"] = "2022-01-01"
    with pytest.raises(ValidationError, match="cannot be earlier than start_date"):
        ResumeData.model_validate(payload)

    payload2 = _valid_resume_payload()
    payload2["work_experience"][0]["is_current"] = True
    payload2["work_experience"][0]["end_date"] = "2025-01-01"
    with pytest.raises(ValidationError, match="end_date must be null when is_current is True"):
        ResumeData.model_validate(payload2)

    payload3 = _valid_resume_payload()
    payload3["certifications"][0]["issue_date"] = "2026-01-01"
    payload3["certifications"][0]["expiry_date"] = "2025-01-01"
    with pytest.raises(ValidationError, match="cannot be earlier than issue_date"):
        ResumeData.model_validate(payload3)


def test_resume_rejects_wrong_types() -> None:
    payload = _valid_resume_payload()
    payload["technical_skills"]["value"] = "Python, FastAPI"
    with pytest.raises(ValidationError):
        ResumeData.model_validate(payload)

    payload2 = _valid_resume_payload()
    payload2["full_name"] = ""
    with pytest.raises(ValidationError):
        ResumeData.model_validate(payload2)

    payload3 = _valid_resume_payload()
    payload3["full_name"] = 12345
    with pytest.raises(ValidationError):
        ResumeData.model_validate(payload3)


def test_resume_schema_compatible_with_google_genai() -> None:
    dummy_mldev_client = type("DummyClient", (), {"vertexai": False})()
    res_schema = _transformers.t_schema(dummy_mldev_client, ResumeData)

    assert res_schema is not None
    assert "full_name" in res_schema.properties
    assert "technical_skills" in res_schema.properties
    assert "work_experience" in res_schema.properties
