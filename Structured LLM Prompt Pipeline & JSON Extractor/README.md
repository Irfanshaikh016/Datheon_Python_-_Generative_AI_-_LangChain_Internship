# Structured LLM Prompt Pipeline & JSON Extractor (IntelliExtract AI)

**Structured LLM Prompt Pipeline & Resume JSON Extractor** built with Python, FastAPI, Pydantic V2, and the official Google Gen AI SDK (`google-genai`).

IntelliExtract AI converts unstructured **resumes and CVs** (`.txt`, `.pdf`, `.docx`, or raw text) into strictly typed, schema-validated JSON with **field-level source-quote evidence**, **ambiguity indicators**, **3-layer validation**, and a **field-level Precision / Recall / F1 evaluation suite**.

---

## 1. Problem Statement

Applicant Tracking Systems (ATS), HR analytics platforms, and candidate screening workflows require deterministic, strongly typed candidate profiles. Large Language Models (LLMs), however, are probabilistic text generators that can:
- Return malformed JSON or unexpected fields,
- Silently fabricate skills, degrees, or employment timelines ("hallucinations"),
- Misinterpret partial/year-only dates or ongoing employment, and
- Follow malicious instructions hidden inside uploaded resumes (prompt injection).

**IntelliExtract AI** bridges this gap by combining **injection-hardened prompt engineering**, **Gemini Structured Outputs**, and **deterministic Pydantic + semantic + evidence verification**.

---

## 2. Key Features

- **Multi-Format Document Ingestion (`DocumentReader`):** Reads `.txt` (with encoding/binary checks), `.pdf` (embedded text layer via `pypdf` with page cap; rejects scanned image-only PDFs clearly rather than claiming OCR), `.docx` (paragraphs and tables via `python-docx` with ZIP decompression cap), and raw strings.
- **Official `google-genai` Client (`GeminiService`):** Reusable client with millisecond timeout configuration, structured output (`response_mime_type="application/json"` + `response_schema=ResumeData`), and exponential-backoff retries strictly for transient errors (`429`, `5xx`, timeouts, network errors)—failing fast on permanent `400`/`401`/`403`/`404` errors.
- **Injection-Hardened Prompt Pipeline:** Separates trusted system instructions from `<UNTRUSTED_DOCUMENT_CONTENT>` blocks, neutralizes delimiter-breakout tags (`[ESCAPED_DOCUMENT_TAG]`), and pairs resume rules with schema-verified synthetic few-shot demonstrations.
- **3-Layer Centralized Validator (`ExtractionValidator`):**
  1. *Structural:* Pydantic V2 types, ISO `YYYY-MM-DD` dates, `extra="forbid"`, timeline checks (`end_date >= start_date`, `is_current=True` requires `end_date=null`).
  2. *Semantic:* Non-current jobs missing `end_date`, `http/https` project URL checks, and duplicate skill/education/experience/certification detection.
  3. *Evidence & Ambiguity:* Verifies `source_quote` presence and normalized substring matching in source text (provenance only, not proof of factual correctness) and preserves `MODEL_REPORTED_AMBIGUITY` notes.
- **Non-Blocking FastAPI Backend:** Offloads synchronous extraction to FastAPI's threadpool (`run_in_threadpool`), enforces upload size limits via 64 KB chunked streaming, and exposes Swagger UI (`/docs`).
- **Structured Observability:** Single-line JSON logging with automatic redaction (`[REDACTED]`) of API keys (`AIza...`), bearer tokens, raw document text, and PII fields.
- **Evaluation Engine & CLI Runner:** Computes micro/macro Precision, Recall, F1, Exact-Match Accuracy, Field-Level Accuracy, Missing-Field Rate, and Unexpected-Field Rate in explicit `--mode mock` or `--mode live`.

---

## 3. Technology Stack

- **Language:** Python 3 (verified on Python `3.14.6`)
- **LLM SDK:** `google-genai` (`>=1.0.0`, official Google Gen AI SDK)
- **Validation & Config:** Pydantic V2 (`pydantic>=2.7.0`), `pydantic-settings>=2.2.0`, `python-dotenv>=1.0.1`
- **Web API & Server:** `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `python-multipart>=0.0.9`
- **Document Parsing:** `pypdf>=5.0.0`, `python-docx>=1.1.0`
- **Testing & HTTP Client:** `pytest>=8.0.0`, `httpx>=0.27.0`

---

## 4. Architecture & Extraction Pipeline

```text
Client (Swagger / curl / PowerShell)
   │  POST /extract/resume
   ▼
[FastAPI Routes: app/api/routes.py]
   │  Validates single input source + streams upload (<= max_upload_size_mb) + offloads sync work
   ▼
[DocumentReader: app/utils/document_reader.py]
   │  Extracts text (.txt / .pdf / .docx / raw_text); rejects empty/corrupt/scanned/zip-bombs
   ▼
[Prompt Builder: app/prompts/resume_prompt.py]
   │  Escapes breakout tags + wraps untrusted text + attaches synthetic few-shots
   ▼
[GeminiService: app/services/gemini_service.py]
   │  Calls google-genai with response_schema=ResumeData, timeout, and transient-only retries
   ▼
[ExtractionValidator: app/validators/validator.py]
   │  Structural (Pydantic V2) -> Semantic Resume Rules -> Evidence & Ambiguity
   ▼
[JSON Response (200 OK)] or [Structured Error (4xx / 5xx)]
```

See [docs/architecture.md](docs/architecture.md) for Mermaid diagrams and component details.

---

## 5. Project Directory Structure

```text
Structured LLM Prompt Pipeline & JSON Extractor/
├── app/
│   ├── __init__.py
│   ├── main.py                        # FastAPI app factory, lifespan, global 500 handler
│   ├── config.py                      # Pydantic Settings (.env loading & validation)
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py                  # GET /health, POST /extract/resume
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── common.py                  # Strict types, RequiredEvidence, AmbiguityIndicator
│   │   └── resume.py                  # ResumeData & nested Education/Experience/Project/Cert/Language models
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── base_prompt.py             # Delimiters, tag neutralization, PromptBundle, FewShotExample
│   │   └── resume_prompt.py           # Resume system rules & 2 synthetic few-shot examples
│   ├── services/
│   │   ├── __init__.py
│   │   ├── gemini_service.py          # Official google-genai wrapper, retries, timeouts
│   │   └── extraction_service.py      # Resume extraction pipeline orchestrator
│   ├── validators/
│   │   ├── __init__.py
│   │   └── validator.py               # 3-layer structural/semantic/evidence validator & ValidationReport
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                 # Field-level comparison, P/R/F1, micro & macro aggregation
│   │   ├── evaluator.py               # Resume dataset loader, DatasetEvaluator, deterministic mock service
│   │   └── runner.py                  # CLI runner (--mode mock | live)
│   └── utils/
│       ├── __init__.py
│       ├── document_reader.py         # TXT, PDF, DOCX, raw text extraction & size/page/zip guards
│       └── logger.py                  # Structured JSON logging + automatic secret/PII redaction
├── docs/
│   ├── architecture.md
│   ├── api_usage.md
│   ├── evaluation.md
│   └── interview_guide.md
├── sample_documents/
│   ├── README.md
│   ├── resumes/                       # 6 synthetic resume .txt files
│   └── expected/resumes/              # 6 independently authored ResumeData JSON ground truths
├── tests/                             # 9 Pytest modules
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 6. Installation, Setup & Running

### A. Virtual Environment & Dependencies
```powershell
cd "Structured LLM Prompt Pipeline & JSON Extractor"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)*

### B. Configure `.env`
```powershell
Copy-Item .env.example .env
```
Add your Google AI Studio `GEMINI_API_KEY` inside `.env` (already excluded by `.gitignore`).

### C. Run the FastAPI Server & Swagger UI
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```
Open **`http://127.0.0.1:8000/docs`** to test **`GET /health`** and **`POST /extract/resume`**.

### D. Example Resume Request (`curl`)
```bash
curl -X POST "http://127.0.0.1:8000/extract/resume" \
  -F "file=@sample_documents/resumes/res_01_standard.txt"
```
See [docs/api_usage.md](docs/api_usage.md) for PowerShell examples, full response schemas, and HTTP error mappings.

---

## 7. Evaluation & Tests

### Run Mock Evaluation (Offline)
```powershell
cd "Structured LLM Prompt Pipeline & JSON Extractor"
.\.venv\Scripts\python.exe -m app.evaluation.runner --mode mock
```
> **Disclaimer:** `--mode mock` verifies pipeline wiring, validation checks, and metric math using deterministic mock outputs; it does **not** measure real Gemini extraction accuracy. Use `--mode live` with a valid `GEMINI_API_KEY` for live benchmarking.

### Run Full Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v -rs
```
*(The conditional `test_real_gemini_structured_smoke` skips automatically when `GEMINI_API_KEY` is unconfigured.)*

See [docs/evaluation.md](docs/evaluation.md) and [docs/interview_guide.md](docs/interview_guide.md) for full details.
