"""Dynamic prompt templates, system instructions, and synthetic few-shot examples for Resumes."""

from __future__ import annotations

from typing import Optional

from app.prompts.base_prompt import (
    FewShotExample,
    PromptBundle,
    build_dynamic_extraction_prompt,
    build_system_instruction,
)
from app.schemas.common import AmbiguityIndicator, RequiredEvidence
from app.schemas.resume import (
    CertificationEntry,
    EducationEntry,
    LanguageEntry,
    ProjectEntry,
    ResumeData,
    WorkExperienceEntry,
)

RESUME_DOMAIN_ROLE = (
    "You are an objective candidate profile extraction engine specializing in resumes and CVs."
)

RESUME_DOMAIN_RULES = [
    "Extract ONLY qualifications, skills, employers, degrees, projects, and certifications explicitly written in the resume. Never infer unstated skills or inflate experience.",
    "Populate `technical_skills` with an exact `source_quote` showing where those skills appear. Keep spoken/written human languages separate in `languages`.",
    "For `work_experience`, set `is_current` to true and `end_date` to null ONLY when the resume explicitly states Present/Current/Ongoing; if not clear, set `is_current` to null.",
    "Convert explicit full dates to YYYY-MM-DD. If only month-year or year is stated (e.g., 'June 2024') without a calendar day, set the date field to null and note the partial date precision in `ambiguities` rather than fabricating a day.",
    "For each nested education, work experience, project, and certification entry, include a concise verbatim `source_quote`.",
    "If contact details (email, phone, location) or optional sections (projects, certifications) are absent, return null or [] as appropriate.",
]

RESUME_SYSTEM_INSTRUCTION = build_system_instruction(
    domain_role=RESUME_DOMAIN_ROLE,
    domain_rules=RESUME_DOMAIN_RULES,
)

RESUME_FEW_SHOT_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        name="Complete Technical Resume with Current Role and Nested Sections",
        document_text=(
            "MEERA KRISHNAN\n"
            "Email: meera.k@example.org | Phone: +91-9000011111 | Hyderabad, India\n"
            "Summary: Python developer building reliable REST APIs and LLM extraction tools.\n"
            "Technical Skills: Python, FastAPI, Pydantic, PostgreSQL, Docker\n"
            "Experience:\n"
            "DataPulse AI - Junior Backend Engineer (Hyderabad) | 2024-07-01 to Present\n"
            "- Built FastAPI microservices for document ingestion.\n"
            "Education:\n"
            "Osmania University | B.E. in Computer Science | 2020-08-01 to 2024-05-20 | CGPA: 8.7\n"
            "Projects:\n"
            "DocParser: Automated PDF table extractor using Python and pypdf (https://github.com/example/docparser)\n"
            "Certifications:\n"
            "AWS Certified Cloud Practitioner | Amazon Web Services | Issued: 2024-09-10 | ID: AWS-CCP-778\n"
            "Languages: English (Fluent), Telugu (Native)"
        ),
        expected_output=ResumeData(
            full_name="MEERA KRISHNAN",
            email="meera.k@example.org",
            phone_number="+91-9000011111",
            location="Hyderabad, India",
            professional_summary="Python developer building reliable REST APIs and LLM extraction tools.",
            technical_skills=RequiredEvidence(
                value=["Python", "FastAPI", "Pydantic", "PostgreSQL", "Docker"],
                source_quote="Technical Skills: Python, FastAPI, Pydantic, PostgreSQL, Docker",
                is_ambiguous=False,
            ),
            education=[
                EducationEntry(
                    institution="Osmania University",
                    degree="B.E.",
                    field_of_study="Computer Science",
                    start_date="2020-08-01",
                    end_date="2024-05-20",
                    grade_or_gpa="8.7",
                    source_quote="Osmania University | B.E. in Computer Science | 2020-08-01 to 2024-05-20 | CGPA: 8.7",
                )
            ],
            work_experience=[
                WorkExperienceEntry(
                    company="DataPulse AI",
                    job_title="Junior Backend Engineer",
                    location="Hyderabad",
                    start_date="2024-07-01",
                    end_date=None,
                    is_current=True,
                    responsibilities=["Built FastAPI microservices for document ingestion."],
                    source_quote="DataPulse AI - Junior Backend Engineer (Hyderabad) | 2024-07-01 to Present",
                )
            ],
            projects=[
                ProjectEntry(
                    name="DocParser",
                    description="Automated PDF table extractor",
                    technologies=["Python", "pypdf"],
                    url="https://github.com/example/docparser",
                    source_quote="DocParser: Automated PDF table extractor using Python and pypdf (https://github.com/example/docparser)",
                )
            ],
            certifications=[
                CertificationEntry(
                    name="AWS Certified Cloud Practitioner",
                    issuer="Amazon Web Services",
                    issue_date="2024-09-10",
                    expiry_date=None,
                    credential_id="AWS-CCP-778",
                    source_quote="AWS Certified Cloud Practitioner | Amazon Web Services | Issued: 2024-09-10 | ID: AWS-CCP-778",
                )
            ],
            languages=[
                LanguageEntry(language="English", proficiency="Fluent"),
                LanguageEntry(language="Telugu", proficiency="Native"),
            ],
            ambiguities=[],
        ),
    ),
    FewShotExample(
        name="Minimal Resume with Missing Contact Info and Partial Year-Only Dates",
        document_text=(
            "ROHAN DESAI\n"
            "Skills: SQL, Tableau\n"
            "Experience:\n"
            "RetailMetrics - Data Analyst Intern (2025)\n"
            "- Prepared weekly sales dashboards."
        ),
        expected_output=ResumeData(
            full_name="ROHAN DESAI",
            email=None,
            phone_number=None,
            location=None,
            professional_summary=None,
            technical_skills=RequiredEvidence(
                value=["SQL", "Tableau"],
                source_quote="Skills: SQL, Tableau",
                is_ambiguous=False,
            ),
            education=[],
            work_experience=[
                WorkExperienceEntry(
                    company="RetailMetrics",
                    job_title="Data Analyst Intern",
                    location=None,
                    start_date=None,
                    end_date=None,
                    is_current=None,
                    responsibilities=["Prepared weekly sales dashboards."],
                    source_quote="RetailMetrics - Data Analyst Intern (2025)",
                )
            ],
            projects=[],
            certifications=[],
            languages=[],
            ambiguities=[
                AmbiguityIndicator(
                    field_name="work_experience[0].start_date",
                    reason="Resume only provides the year '2025' without month or day; exact ISO dates omitted.",
                    source_excerpt="RetailMetrics - Data Analyst Intern (2025)",
                )
            ],
        ),
    ),
)


def build_resume_prompt(
    document_text: str,
    *,
    include_few_shot: bool = True,
    include_schema_reference: bool = False,
    source_filename: Optional[str] = None,
    extra_instructions: Optional[str] = None,
) -> PromptBundle:
    """Build a dynamic, injection-resistant prompt bundle for resume extraction."""
    return build_dynamic_extraction_prompt(
        document_type="resume",
        document_text=document_text,
        system_instruction=RESUME_SYSTEM_INSTRUCTION,
        response_schema=ResumeData,
        few_shot_examples=RESUME_FEW_SHOT_EXAMPLES,
        include_few_shot=include_few_shot,
        include_schema_reference=include_schema_reference,
        source_filename=source_filename,
        extra_instructions=extra_instructions,
    )
