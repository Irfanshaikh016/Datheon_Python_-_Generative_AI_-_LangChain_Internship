# IntelliExtract AI — Resume Extraction Interview Guide

Concise talking points for explaining this Resume-focused LLM extraction system in AI/ML internship interviews.

1. **Problem Solved:** Converts unstructured resumes (`.txt`, `.pdf`, `.docx`, raw text) into strictly typed `ResumeData` JSON for ATS/recruiting pipelines while preventing fabricated skills/timelines and neutralizing prompt injections.
2. **Why `google-genai`:** Official unified Google SDK supporting native `response_schema=ResumeData`, millisecond HTTP timeouts (`HttpOptions`), token usage metadata, and typed `ClientError`/`ServerError` handling for selective transient retries (`429`, `5xx`, timeouts) without retrying permanent `400`/`401`/`403`/`404` failures.
3. **Why Pydantic V2:** `response_schema` constrains JSON syntax, while Pydantic enforces semantic constraints (`extra="forbid"`, strict types, ISO `YYYY-MM-DD` dates, `end_date >= start_date`, `is_current=True` with `end_date=None`).
4. **Why FastAPI:** Native Pydantic V2 Swagger (`/docs`) generation, clean dependency injection, 64 KB chunked upload streaming, and `run_in_threadpool` offloading so blocking Gemini/file I/O never stalls the async event loop.
5. **Anti-Hallucination & Prompt Injection:** `gemini_temperature=0.0`, explicit `null`/`[]` rules for missing info or year-only dates, `<UNTRUSTED_DOCUMENT_CONTENT>` wrapping with `[ESCAPED_DOCUMENT_TAG]` breakout neutralization, plus 3-layer validation (`structural` → `semantic` → `evidence`/`ambiguity`).
6. **Evaluation Strategy:** Field-level Precision, Recall, F1 (micro & macro), Exact-Match Accuracy, and Field-Level Accuracy over 6 synthetic ground-truth resumes, clearly separating deterministic mock verification from live Gemini accuracy.
