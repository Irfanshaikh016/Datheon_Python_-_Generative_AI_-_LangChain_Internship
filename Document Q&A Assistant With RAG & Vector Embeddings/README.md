# Document Q&A Assistant With RAG & Vector Embeddings

Production-structured Retrieval-Augmented Generation (RAG) Document Question Answering backend built with **Python 3.12**, **FastAPI**, **LangChain**, **ChromaDB**, **Pydantic V2**, and **Google Gemini**.

---

## A. Project Overview

### Problem Statement
Enterprise teams store policies, runbooks, and technical specifications across heterogeneous PDF and plain-text documents. Standard LLM chat interfaces lack access to private documents, suffer from hallucinations, and fail to provide verifiable page-level provenance or prompt-injection isolation.

### What the Application Does
**Document Q&A Assistant With RAG & Vector Embeddings** ingests `.pdf` and `.txt` files, splits them into traceable overlapping chunks, generates vector embeddings via Google Gemini, persists vectors and metadata in ChromaDB, retrieves semantically relevant chunks with optional document filtering, and generates grounded answers with verified source and page citations via FastAPI.

### Main Features
- **Validated PDF & TXT Ingestion:** Direct `pypdf.PdfReader` and UTF-8 text extraction preserving zero-based internal page indices (`page`) and one-based display citations (`page_number`), with magic-byte checks, null-byte rejection, size limits, and automatic temp-file cleanup.
- **Traceable Recursive Chunking:** Centralized `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`) generating unique `chunk_id`s and parent-document traceability.
- **Resilient Gemini Integration:** `gemini-embedding-001` (`langchain-google-genai`) for document/query embeddings and `gemini-2.5-flash` structured JSON generation with fail-fast `401`/`403` handling and exponential-backoff retries on `429`, `5xx`, and timeouts.
- **Persistent ChromaDB Storage:** Local `chromadb.PersistentClient` with conflict policies (`reject`, `skip_existing`, `replace`), batch rollback on partial insertion failure, metadata-only listing, and document-level deletion.
- **Grounded Answering & Citation Verification:** Prompt-injection tag neutralization (`<UNTRUSTED_DOCUMENT_CONTEXT>`), explicit conflict disclosure, standardized insufficient-evidence refusal (`"The answer is not available in the uploaded documents."`), and strict filtering against retrieved chunk IDs so ungrounded citations are never returned.
- **Secret Hygiene:** `SecretStr` masking, `SecretRedactingFilter` log scrubbing, and sanitized HTTP error responses (`400`, `404`, `413`, `415`, `422`, `429`, `500`, `503`).

---

## B. Architecture

### System Architecture

```text
+-------------------------------------------------------------------------+
|                           FastAPI HTTP Layer                            |
|  app/main.py  |  app/api/routes/  |  dependencies.py  |  exception_     |
|  (GET /, /health, POST /documents/upload, GET /documents,               |
|   DELETE /documents/{id}, POST /query)                   handlers.py    |
+------------------------------------+------------------------------------+
                                     |
          +--------------------------+--------------------------+
          v                                                     v
+-----------------------------+                   +-----------------------------+
|     Ingestion Pipeline      |                   |      Query / QA Pipeline    |
| 1. document_loader/         |                   | 1. retrieval/               |
|    FileValidator            |                   |    QueryEmbeddingAdapter    |
|    DocumentExtractor (pypdf)|                   |    MetadataFilterBuilder    |
|    MetadataProcessor        |                   |    ChromaSimilaritySearcher |
| 2. chunking/                |                   | 2. rag/                     |
|    TextChunkerService       |                   |    ContextBuilder           |
| 3. embeddings/              |                   |    PromptBuilder            |
|    GeminiEmbeddingService   |                   |    GeminiAnswerGenerator    |
+--------------+--------------+                   |    Citation Verification    |
               |                                  +--------------+--------------+
               v                                                 ^
+-------------------------------------------------------------------------+
|                   Persistent Storage & Shared Core                      |
|  app/vectorstore/ (ChromaClientManager, CollectionManager, Repository)  |
|  app/core/ (Settings, SecretRedactingFilter)  |  app/schemas/ (Pydantic)|
+-------------------------------------------------------------------------+
```

### Data Flow: Upload to Document Indexing
`Multipart Upload (PDF/TXT)` -> Bounded streaming read (`413` if oversized) -> `FileValidator` (filename sanitization, extension `415`, magic-byte/UTF-8 check `400`) -> `DocumentExtractor` (`pypdf` / UTF-8) -> `MetadataProcessor` (`document_id`, zero-based `page`, `content_sha256`) -> `TextChunkerService` (`chunk_id`, overlap) -> `GeminiEmbeddingService` (`RETRIEVAL_DOCUMENT`, finite float & dimension checks) -> `ChromaVectorStoreService` (under `threading.RLock`, conflict policy & batch rollback) -> `201 Created`.

### Data Flow: Question to Cited Answer
`POST /query` -> `RAGService` question validation (`400` if empty) -> `SemanticRetrievalService` (`RETRIEVAL_QUERY` embedding + safe Chroma `where` filters + raw distance ranking) -> short-circuit if `0` chunks retrieved -> `ContextBuilder` (deduplication, delimiter escaping, `max_context_chars` budget) -> `PromptBuilder` (`SystemMessage` + `<UNTRUSTED_DOCUMENT_CONTEXT>`) -> `GeminiAnswerGenerator` (structured JSON) -> Citation verification against retrieved chunks -> `200 OK` (`QueryResponse`).

### Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| [app/core/](app/core) | Centralized `Settings` (`pydantic-settings` + `python-dotenv`), `ConfigurationError`, and `SecretRedactingFilter` logging. |
| [app/schemas/](app/schemas) | Strict Pydantic V2 contracts for health, documents, chunks, embeddings, vectorstore, retrieval, RAG, and API payloads. |
| [app/document_loader/](app/document_loader) | Separated file validation, direct `pypdf`/UTF-8 extraction, metadata/citation normalization, and isolated multi-upload staging. |
| [app/chunking/](app/chunking) | `RecursiveCharacterTextSplitter` wrapper maintaining unique `chunk_id`s, non-empty chunks, and document/page traceability. |
| [app/embeddings/](app/embeddings) | `GeminiEmbeddingService` using `langchain-google-genai`, batching, dimension/finiteness validation, and transient retry handling. |
| [app/vectorstore/](app/vectorstore) | Persistent ChromaDB client lifecycle, collection management, duplicate/replace policies, partial batch rollback, and deletion. |
| [app/retrieval/](app/retrieval) | Query embedding adapter, safe Chroma `where` filter compiler, dimension checking, and `langchain-chroma` similarity search. |
| [app/rag/](app/rag) | Context assembly, prompt-injection hardening, `ChatGoogleGenerativeAI` JSON generation, and strict citation verification. |
| [app/api/](app/api) | FastAPI routes, `AppServiceContainer` dependency injection, threadpool offloading, DB locking, and HTTP error mapping. |
| [evaluation/](evaluation) | 32-question ground-truth benchmark dataset, retrieval/answer quality metrics, and offline/live runner. |

---

## C. Technology Stack

- **Language:** Python `3.12` (`3.12.10` verified)
- **Web Framework & ASGI:** FastAPI, Uvicorn, `python-multipart`
- **LLM & Embeddings:** Google Gemini API (`google-genai`, `gemini-2.5-flash`, `gemini-embedding-001`)
- **Orchestration & Integrations:** LangChain (`langchain`, `langchain-text-splitters`, `langchain-google-genai`, `langchain-chroma`)
- **Vector Database:** ChromaDB (`chromadb` persistent local storage)
- **Document Parsing:** `pypdf` (`PdfReader`) & Python standard UTF-8 I/O
- **Validation & Config:** Pydantic V2 (`pydantic`, `pydantic-settings`, `python-dotenv`)
- **Testing:** `pytest`, `httpx`

---

## D. Installation & Running

### 1. Create Python 3.12 Virtual Environment
```powershell
cd "Document Q&A Assistant With RAG & Vector Embeddings"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 3. Configure Environment Variables
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set `GEMINI_API_KEY` (never commit `.env`). Key settings documented in [.env.example](.env.example):
- `GEMINI_API_KEY` — Google AI Studio API key.
- `GEMINI_MODEL` (`gemini-2.5-flash`), `GEMINI_EMBEDDING_MODEL` (`gemini-embedding-001`).
- `CHROMA_PERSIST_DIRECTORY` (`./data/chroma`), `CHROMA_COLLECTION_NAME` (`documents`), `CHROMA_DISTANCE_METRIC` (`cosine`).
- `CHUNK_SIZE` (`1000`), `CHUNK_OVERLAP` (`200`), `RETRIEVAL_TOP_K` (`5`), `RAG_MAX_CONTEXT_CHARS` (`12000`).

### 4. Run the Application
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

### 5. Run Tests
```powershell
# Unit & API regression suite (offline, mocked Gemini calls, isolated temp DBs)
.\.venv\Scripts\python.exe -m pytest

# Optional live Gemini integration suite (requires valid GEMINI_API_KEY)
$env:RUN_LIVE_GEMINI_TESTS="1"
.\.venv\Scripts\python.exe -m pytest tests_integration
```

---

## E. API Documentation

### 1. `GET /health`
**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "service": "RAG Document QA API",
  "version": "0.1.0",
  "environment": "development",
  "timestamp": "2026-12-20T07:00:00Z",
  "checks": {
    "gemini_api_key": "configured",
    "chroma_collection": "documents",
    "vector_store": "available",
    "services": {
      "document_loader": "ready",
      "text_chunker": "ready",
      "vector_store": "ready",
      "embeddings": "ready",
      "rag_pipeline": "ready"
    }
  }
}
```

### 2. `POST /documents/upload`
Upload one or more `.pdf`/`.txt` files (`multipart/form-data`, field `files`), with optional `?conflict_policy=reject|skip_existing|replace`.

**Response (`201 Created`):**
```json
{
  "collection_name": "documents",
  "conflict_policy": "reject",
  "total_files_processed": 1,
  "total_chunks_indexed": 4,
  "total_chunks_skipped": 0,
  "total_chunks_replaced": 0,
  "documents": [
    {
      "document_id": "d8f12c9a...",
      "source_filename": "acme_hr_handbook.pdf",
      "resolved_filename": "acme_hr_handbook.pdf",
      "file_type": "pdf",
      "page_count": 4,
      "chunk_count": 4,
      "status": "indexed"
    }
  ]
}
```

### 3. `GET /documents`
**Response (`200 OK`):**
```json
{
  "collection_name": "documents",
  "total_documents": 1,
  "total_chunks": 4,
  "documents": [
    {
      "document_id": "d8f12c9a...",
      "source_filename": "acme_hr_handbook.pdf",
      "resolved_filename": "acme_hr_handbook.pdf",
      "chunk_count": 4,
      "file_type": "pdf",
      "total_pages": 4,
      "file_size_bytes": 2418,
      "loaded_at": "2026-12-20T07:01:00+00:00",
      "content_sha256": "4ca96cd6...",
      "metadata": { "document_id": "d8f12c9a...", "parent_document_id": "d8f12c9a..." }
    }
  ]
}
```

### 4. `DELETE /documents/{document_id}`
**Response (`200 OK`):**
```json
{
  "document_id": "d8f12c9a...",
  "collection_name": "documents",
  "deleted": true,
  "deleted_chunk_count": 4,
  "message": "Deleted 4 chunk(s) for document 'd8f12c9a...'."
}
```
Returns `404 Not Found` if `document_id` does not exist.

### 5. `POST /query`
**Request (`application/json`):**
```json
{
  "question": "How many annual vacation PTO days do employees accrue?",
  "document_ids": ["d8f12c9a..."],
  "top_k": 5
}
```

**Response (`200 OK`):**
```json
{
  "question": "How many annual vacation PTO days do employees accrue?",
  "answer": "Full-time employees accrue 20 days of annual vacation PTO per calendar year.",
  "citations": [
    {
      "chunk_id": "d8f12c9a...:c1",
      "parent_document_id": "d8f12c9a...",
      "source_filename": "acme_hr_handbook.pdf",
      "resolved_filename": "acme_hr_handbook.pdf",
      "page": 1,
      "page_number": 2,
      "page_status": "available",
      "citation_label": "acme_hr_handbook.pdf (page 2 of 4)",
      "distance": 0.0412
    }
  ],
  "retrieval_count": 1,
  "context_chunks_used": 1,
  "context_truncated": false,
  "insufficient_evidence": false,
  "has_conflicting_evidence": false,
  "model": "gemini-2.5-flash",
  "collection_name": "documents",
  "applied_filters": { "parent_document_id": "d8f12c9a..." }
}
```

---

## F. Evaluation

### Dataset & Methodology
- **Corpus (`evaluation/dataset/documents/`):** 5 synthetic enterprise documents (`acme_hr_handbook.pdf` [4 pages], `cloud_ops_runbook.pdf` [3 pages], `security_compliance.txt`, `billing_policy_legacy.txt`, `billing_policy_2026.txt`; 9,149 bytes, 10 pages, 11 chunks).
- **Questions (`evaluation/dataset/questions.json`):** 32 manually authored questions spanning 10 categories (`direct_factual`, `multi_chunk`, `multi_document`, `specific_page`, `similar_terminology`, `cross_evidence_reasoning`, `conflicting_information`, `unanswerable`, `misleading_assumption`, `insufficient_evidence`).
- **Offline Evaluation Conditions (`--mode offline`):** Real document loader, chunker, ChromaDB, retrieval, and RAG orchestration paired with `DeterministicTextHashEmbeddings` (256-D feature hashing) and `DeterministicGroundedEvalLLM` (mocked lexical evaluator). **Live Gemini API calls were not executed** (no `GEMINI_API_KEY` configured in this environment).

### Measured Offline Retrieval Metrics (26 Answerable Queries)

| Cutoff $K$ | Precision@$K$ | Recall@$K$ | MRR | Hit Rate@$K$ |
| :--- | :---: | :---: | :---: | :---: |
| **$K = 3$** | `0.3718` | `0.8462` | `0.8590` | `0.9231` |
| **$K = 5$** | `0.2308` | `0.8654` | `0.8667` | `0.9615` |
| **$K = 10$** | `0.1346` | `0.9615` | `0.8667` | `0.9615` |

### Offline Answer Quality Metrics (Mocked LLM Evaluator, 32 Questions)
- **Overall Answer Correctness:** `0.9062` (`29/32`; `1.0000` on 26 answerable questions; mean token F1 `0.4443`)
- **Faithfulness (Answerable):** `1.0000`
- **Citation Accuracy:** `1.0000` | **Citation Completeness:** `0.9038`
- **Insufficient-Evidence Accuracy:** `0.5000` (`3/6`: `3/3` out-of-domain unanswerable queries refused accurately; `3/3` keyword-adjacent insufficient-evidence queries were falsely answered by the lexical mock)
- **Conflict Handling Accuracy:** `0.6667` (`2/3`)

### Offline Performance Measurements (Mocked AI Calls + Real Local I/O)
- **Local Ingestion:** Document loading `28.768 ms` | Chunking `1.547 ms` | Mocked embedding `19.686 ms` | ChromaDB insertion `190.233 ms` | Throughput `45.79 chunks/s` (`37.19 KB/s`) | Peak traced memory `2.332 MB`.
- **Query Latencies (32 queries, `0.0` error rate):**
  - Retrieval (local ChromaDB + mocked embedding): mean `13.235 ms`, median `12.972 ms`, P95 `15.898 ms`.
  - Mocked LLM generation: mean `1.447 ms`, median `0.949 ms`, P95 `1.454 ms` *(does **not** reflect real Gemini API network latency)*.
  - End-to-end query (offline mocked): mean `14.574 ms`, median `14.169 ms`, P95 `16.283 ms`.
- **Live Gemini Evaluation (`--mode live`):** *Not executed (credentials unavailable).*

---

## G. Limitations

1. **No Authentication:** All HTTP endpoints are currently unauthenticated.
2. **No HTTP Rate Limiting:** Request throttling is not enforced at the FastAPI middleware layer.
3. **Single-Process Local ChromaDB Locking:** `threading.RLock` protects single-process concurrency (`uvicorn --workers 1`); horizontal scaling requires Chroma client/server mode (`HttpClient`).
4. **Character-Based Context Budget:** `RAG_MAX_CONTEXT_CHARS` (`12000`) limits assembled context by character count rather than exact model token counts.
5. **Live Gemini Verification Pending:** Live integration tests (`tests_integration/`) and `--mode live` evaluation have not yet been executed against live Google Gemini APIs.
6. **Offline Evaluator Limitations:** Offline evaluation uses hashed lexical vectors and a deterministic rule-based mock LLM rather than semantic neural reasoning.

---

## H. Future Improvements

- Add API key / JWT authentication and per-client rate-limiting middleware.
- Support ChromaDB `HttpClient` / distributed vector storage for multi-worker deployments.
- Add token-aware context budgeting and cross-encoder/LLM reranking.
- Support hybrid dense + BM25 lexical retrieval and streaming SSE responses on `POST /query`.
- Execute live Gemini benchmarks (`tests_integration` and `evaluation.runner --mode live`) across representative production workloads.
