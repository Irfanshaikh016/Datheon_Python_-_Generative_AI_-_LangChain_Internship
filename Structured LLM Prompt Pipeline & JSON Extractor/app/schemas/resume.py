"""Pydantic V2 schemas for structured Resume information extraction."""

from __future__ import annotations

from typing import Optional

from pydantic import Field, StrictBool, model_validator

from app.schemas.common import (
    AmbiguityIndicator,
    RequiredEvidence,
    StrictBaseModel,
    StrictEmail,
    StrictISODate,
    StrictText,
)


class EducationEntry(StrictBaseModel):
    """Academic degree or educational credential listed on a resume."""

    institution: StrictText = Field(
        description="Name of the university, college, or educational institution."
    )
    degree: Optional[StrictText] = Field(
        default=None,
        description="Degree or qualification title (e.g., B.Tech, M.S., Bachelor of Science).",
    )
    field_of_study: Optional[StrictText] = Field(
        default=None,
        description="Major, specialization, or field of study.",
    )
    start_date: Optional[StrictISODate] = Field(
        default=None,
        description="Start date in YYYY-MM-DD format, if explicitly available.",
    )
    end_date: Optional[StrictISODate] = Field(
        default=None,
        description="Graduation or end date in YYYY-MM-DD format, if explicitly available.",
    )
    grade_or_gpa: Optional[StrictText] = Field(
        default=None,
        description="GPA, CGPA, or percentage exactly as stated, if present.",
    )
    source_quote: Optional[StrictText] = Field(
        default=None,
        description="Supporting text snippet from the resume for this education entry.",
    )

    @model_validator(mode="after")
    def validate_dates(self) -> "EducationEntry":
        """Ensure end_date is not earlier than start_date when both are present."""
        if (
            self.start_date is not None
            and self.end_date is not None
            and self.end_date < self.start_date
        ):
            raise ValueError(
                f"Education end_date ({self.end_date}) cannot be earlier than start_date ({self.start_date})."
            )
        return self


class WorkExperienceEntry(StrictBaseModel):
    """Professional work history entry from a resume."""

    company: StrictText = Field(
        description="Employer or organization name."
    )
    job_title: StrictText = Field(
        description="Role or position title held by the candidate."
    )
    location: Optional[StrictText] = Field(
        default=None,
        description="Work location (city/country or Remote), if stated.",
    )
    start_date: Optional[StrictISODate] = Field(
        default=None,
        description="Role start date in YYYY-MM-DD format, if explicitly available.",
    )
    end_date: Optional[StrictISODate] = Field(
        default=None,
        description="Role end date in YYYY-MM-DD format; null if current role or unstated.",
    )
    is_current: Optional[StrictBool] = Field(
        default=None,
        description="True if the resume explicitly indicates this is the candidate's current role.",
    )
    responsibilities: list[StrictText] = Field(
        default_factory=list,
        description="Key responsibilities or achievements explicitly described in the resume.",
    )
    source_quote: Optional[StrictText] = Field(
        default=None,
        description="Supporting text snippet from the resume for this experience entry.",
    )

    @model_validator(mode="after")
    def validate_timeline(self) -> "WorkExperienceEntry":
        """Check chronological consistency and current-role constraints."""
        if (
            self.start_date is not None
            and self.end_date is not None
            and self.end_date < self.start_date
        ):
            raise ValueError(
                f"Experience end_date ({self.end_date}) cannot be earlier than start_date ({self.start_date})."
            )
        if self.is_current is True and self.end_date is not None:
            raise ValueError(
                "end_date must be null when is_current is True."
            )
        return self


class ProjectEntry(StrictBaseModel):
    """Technical or academic project listed on a resume."""

    name: StrictText = Field(
        description="Project title."
    )
    description: Optional[StrictText] = Field(
        default=None,
        description="Concise summary of what was built based strictly on the resume.",
    )
    technologies: list[StrictText] = Field(
        default_factory=list,
        description="Tools, frameworks, or languages explicitly associated with this project.",
    )
    url: Optional[StrictText] = Field(
        default=None,
        description="Project repository or demo URL, if explicitly stated.",
    )
    source_quote: Optional[StrictText] = Field(
        default=None,
        description="Supporting text snippet from the resume for this project.",
    )


class CertificationEntry(StrictBaseModel):
    """Professional certification or license listed on a resume."""

    name: StrictText = Field(
        description="Certification title."
    )
    issuer: Optional[StrictText] = Field(
        default=None,
        description="Issuing organization (e.g., AWS, Google, Microsoft).",
    )
    issue_date: Optional[StrictISODate] = Field(
        default=None,
        description="Date issued in YYYY-MM-DD format, if explicitly stated.",
    )
    expiry_date: Optional[StrictISODate] = Field(
        default=None,
        description="Expiration date in YYYY-MM-DD format, if explicitly stated.",
    )
    credential_id: Optional[StrictText] = Field(
        default=None,
        description="Credential or license ID, if explicitly stated.",
    )
    source_quote: Optional[StrictText] = Field(
        default=None,
        description="Supporting text snippet from the resume for this certification.",
    )

    @model_validator(mode="after")
    def validate_dates(self) -> "CertificationEntry":
        """Ensure expiry_date is not earlier than issue_date when both exist."""
        if (
            self.issue_date is not None
            and self.expiry_date is not None
            and self.expiry_date < self.issue_date
        ):
            raise ValueError(
                f"Certification expiry_date ({self.expiry_date}) cannot be earlier than issue_date ({self.issue_date})."
            )
        return self


class LanguageEntry(StrictBaseModel):
    """Spoken/written human language and optional proficiency level."""

    language: StrictText = Field(
        description="Human language name (e.g., English, Spanish)."
    )
    proficiency: Optional[StrictText] = Field(
        default=None,
        description="Proficiency level as stated (e.g., Native, Fluent, B2), or null.",
    )


class ResumeData(StrictBaseModel):
    """Validated structured representation of an extracted candidate resume."""

    full_name: StrictText = Field(
        description="Candidate's full name as written on the resume."
    )
    email: Optional[StrictEmail] = Field(
        default=None,
        description="Candidate's email address, if explicitly present.",
    )
    phone_number: Optional[StrictText] = Field(
        default=None,
        description="Candidate's phone number exactly as formatted or cleaned, if present.",
    )
    location: Optional[StrictText] = Field(
        default=None,
        description="Candidate's city/state/country, if explicitly stated.",
    )
    professional_summary: Optional[StrictText] = Field(
        default=None,
        description="Summary or objective section text, if present on the resume.",
    )
    technical_skills: RequiredEvidence[list[StrictText]] = Field(
        description="List of explicitly mentioned technical skills with supporting source quote."
    )
    education: list[EducationEntry] = Field(
        default_factory=list,
        description="List of educational qualifications.",
    )
    work_experience: list[WorkExperienceEntry] = Field(
        default_factory=list,
        description="List of work experience entries.",
    )
    projects: list[ProjectEntry] = Field(
        default_factory=list,
        description="List of projects mentioned on the resume.",
    )
    certifications: list[CertificationEntry] = Field(
        default_factory=list,
        description="List of certifications mentioned on the resume.",
    )
    languages: list[LanguageEntry] = Field(
        default_factory=list,
        description="List of human languages mentioned on the resume.",
    )
    ambiguities: list[AmbiguityIndicator] = Field(
        default_factory=list,
        description="Document-wide ambiguity notes for unclear or conflicting resume details.",
    )
