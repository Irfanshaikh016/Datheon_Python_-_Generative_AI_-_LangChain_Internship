# Structured LLM Prompt Pipeline & JSON Extractor — Resume API Usage Guide

This guide documents all HTTP endpoints for the Resume-only FastAPI backend (`app/main.py` and `app/api/routes.py`).

---

## Starting the Server

```powershell
cd "Structured LLM Prompt Pipeline & JSON Extractor"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

---

## Endpoints

### 1. `GET /health`
Returns service health without calling Gemini or exposing secrets.
```json
{
  "status": "healthy",
  "app_name": "IntelliExtract AI",
  "version": "1.0.0"
}
```

### 2. `POST /extract/resume`
Accepts `multipart/form-data` with **either** `file` (`.txt`, `.pdf`, `.docx`) **or** `text` (raw string), plus optional `include_few_shot` (`bool`, default `true`).

#### Example `curl` Commands
```bash
# Raw text
curl -X POST "http://127.0.0.1:8000/extract/resume" \
  -F "text=KAVYA MENON | Email: kavya.menon@example.org | Skills: Python, FastAPI"

# File upload
curl -X POST "http://127.0.0.1:8000/extract/resume" \
  -F "file=@sample_documents/resumes/res_01_standard.txt"
```

#### Example PowerShell Command
```powershell
$form = @{
    text = "KAVYA MENON`nEmail: kavya.menon@example.org`nSkills: Python, FastAPI"
    include_few_shot = "true"
}
Invoke-RestMethod -Uri "http://127.0.0.1:8000/extract/resume" -Method Post -Form $form
```

#### HTTP Status Codes
| Status | Error Code | Description |
| :--- | :--- | :--- |
| `200` | — | Extraction succeeded and passed hard validation |
| `400` | `MISSING_INPUT` / `AMBIGUOUS_INPUT` / `INVALID_DOCUMENT` | Missing input, both `file` and `text` sent, empty input, scanned PDF, or corrupted file |
| `413` | `FILE_TOO_LARGE` | Upload exceeds `MAX_UPLOAD_SIZE_MB`, PDF exceeds page cap, or DOCX exceeds decompression cap |
| `415` | `UNSUPPORTED_FILE_TYPE` | File extension not in `{.txt, .pdf, .docx}` |
| `422` | `VALIDATION_FAILED` | Structural Pydantic or strict semantic failure |
| `429` | `UPSTREAM_RATE_LIMITED` | Gemini rate limit persisted after retries |
| `502` | `INVALID_UPSTREAM_RESPONSE` | Empty or malformed JSON returned by Gemini |
| `503` | `UPSTREAM_SERVICE_UNAVAILABLE` | Timeout, config/auth error, or upstream API failure |
| `500` | `INTERNAL_SERVER_ERROR` | Unexpected internal error (sanitized, no stack trace) |
