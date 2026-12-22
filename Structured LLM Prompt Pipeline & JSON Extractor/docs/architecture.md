# Structured LLM Prompt Pipeline & JSON Extractor — Resume Analysis Architecture

This document explains the internal architecture, component responsibilities, security boundaries, and data flows for the Resume-only `Structured LLM Prompt Pipeline & JSON Extractor/` application.

---

## 1. High-Level Architecture

```mermaid
flowchart TD
    Client["Client (Swagger UI / curl / HTTP)"] -->|"POST /extract/resume"| API["API Layer (app/api/routes.py)"]
    API -->|"Bounded streaming + threadpool offload"| Orch["Orchestrator (app/services/extraction_service.py)"]
    Orch -->|"1. Extract readable text"| Reader["DocumentReader (app/utils/document_reader.py)"]
    Orch -->|"2. Build hardened prompt"| Prompts["Resume Prompt Builder (app/prompts/resume_prompt.py)"]
    Orch -->|"3. Request structured JSON"| Gemini["GeminiService (app/services/gemini_service.py)"]
    Gemini -->|"google-genai SDK"| Model["Google Gemini API"]
    Model -->|"JSON text + usage metadata"| Gemini
    Orch -->|"4. 3-layer validation"| Validator["ExtractionValidator (app/validators/validator.py)"]
    Validator -->|"Schemas"| Schemas["Pydantic V2 ResumeData (app/schemas/resume.py)"]
    Orch -->|"Validated result + report"| API
    API -->|"200 JSON or 4xx/5xx Error"| Client
```

---

## 2. Component Responsibilities

| Module | Responsibility |
| :--- | :--- |
| [`app/main.py`](../app/main.py) | FastAPI app factory `create_app()`, lifespan logging, global `500` handler |
| [`app/config.py`](../app/config.py) | Loads and validates `.env` settings via `pydantic-settings` (`SecretStr` for `GEMINI_API_KEY`) |
| [`app/utils/logger.py`](../app/utils/logger.py) | Single-line JSON logging + `SensitiveDataFilter` redacting API keys, tokens, and resume PII |
| [`app/api/routes.py`](../app/api/routes.py) | `GET /health`, `POST /extract/resume`, 64 KB upload streaming, threadpool offload, HTTP error mapping |
| [`app/utils/document_reader.py`](../app/utils/document_reader.py) | Extracts text from `.txt`, `.pdf`, `.docx`, and raw text; enforces size, PDF page limit, and DOCX decompression limit |
| [`app/schemas/`](../app/schemas/resume.py) | Strict Pydantic V2 models (`ResumeData`, `EducationEntry`, `WorkExperienceEntry`, `ProjectEntry`, `CertificationEntry`, `LanguageEntry`, `RequiredEvidence`, `AmbiguityIndicator`) |
| [`app/prompts/`](../app/prompts/resume_prompt.py) | System instructions, tag-breakout escaping, `<UNTRUSTED_DOCUMENT_CONTENT>` wrapping, synthetic few-shot resume examples |
| [`app/services/gemini_service.py`](../app/services/gemini_service.py) | Reusable `genai.Client` wrapper with millisecond timeouts, `response_schema`, and transient-only exponential backoff retries |
| [`app/services/extraction_service.py`](../app/services/extraction_service.py) | Orchestrates `DocumentReader` → `build_resume_prompt` → `GeminiService` → `ExtractionValidator` |
| [`app/validators/validator.py`](../app/validators/validator.py) | 3-layer structural, semantic, and evidence/ambiguity validation returning `ValidationReport` |
| [`app/evaluation/`](../app/evaluation/evaluator.py) | Loads `sample_documents/resumes/`, compares extracted vs expected JSON, computes micro/macro P/R/F1 |

---

## 3. Prompt-Injection Protection & 3-Layer Validation

1. **Untrusted-Input Defense:** `sanitize_untrusted_text()` neutralizes any embedded `<UNTRUSTED_DOCUMENT_CONTENT>` or `</UNTRUSTED_DOCUMENT_CONTENT>` tags to `[ESCAPED_DOCUMENT_TAG]` before wrapping resume text inside delimiters.
2. **Layer 1 (Structural):** `ResumeData.model_validate` enforces strict types, `extra="forbid"`, ISO `YYYY-MM-DD` dates, email format, `end_date >= start_date`, and `is_current=True` requiring `end_date=None`.
3. **Layer 2 (Semantic):** Checks non-current jobs missing `end_date`, `http/https` project URLs (`ValidatorConfig.strict_url_validation`), and duplicate skills/education/experience/certifications.
4. **Layer 3 (Evidence & Ambiguity):** Verifies `source_quote` presence and normalized matching in the resume text (provenance only, not proof of correctness) and preserves `MODEL_REPORTED_AMBIGUITY` notes.
