# RAG Document QA — Phase 9 Evaluation & Quality Assurance Report

## 1. Architecture Audit

- **Module Boundaries & Separation of Concerns:** Clean layered pipeline across `app/core/`, `app/schemas/`, `app/document_loader/`, `app/chunking/`, `app/embeddings/`, `app/vectorstore/`, `app/retrieval/`, `app/rag/`, and `app/api/`. No business logic is duplicated inside HTTP routes.
- **Dependency & Configuration Integrity:** Single shared `Settings` model (`python-dotenv` + Pydantic V2 `BaseSettings`) and `AppServiceContainer` (`app.state.services`) manage one `ChromaVectorStoreService` instance per app with `threading.RLock` serialization.
- **Deprecation Resolution (`langchain-community`):** Migrated `app/document_loader/extractor.py` from sunset `langchain-community` (`PyPDFLoader`/`TextLoader`) to direct `pypdf.PdfReader` and Python UTF-8 I/O, removing `langchain-community` from `requirements.txt` and eliminating all deprecation warnings.
- **Audit Cleanups Applied:** Updated `app/api/routes/query.py` so the uninitialized-database fallback response preserves `applied_filters`; removed unused `EmbeddingBatchError` and unused imports across `app/` and `tests/`.

## 2. Test Suite Results

- **Unit & Integration Suite (`.\.venv\Scripts\python.exe -m pytest`):**
  - **157 passed, 0 failed, 0 skipped, 0 warnings in 9.83s** (`test_api.py`, `test_chunking.py`, `test_config.py`, `test_dependencies.py`, `test_document_loader.py`, `test_embeddings.py`, `test_evaluation.py`, `test_health.py`, `test_rag.py`, `test_resilience_security.py`, `test_retrieval.py`, `test_vectorstore.py`).
- **Live Gemini Suite (`.\.venv\Scripts\python.exe -m pytest tests_integration`):**
  - **3 skipped, 0 warnings in 1.78s** (skipped because `RUN_LIVE_GEMINI_TESTS` / live `GEMINI_API_KEY` was not enabled).

## 3. Evaluation Dataset Description

- **Documents (`evaluation/dataset/documents/`):**
  - `acme_hr_handbook.pdf` (4 pages)
  - `cloud_ops_runbook.pdf` (3 pages)
  - `security_compliance.txt` (multi-section TXT including embedded prompt-injection decoy)
  - `billing_policy_legacy.txt` (2024 billing rules)
  - `billing_policy_2026.txt` (2026 billing rules conflicting with 2024)
- **Questions (`evaluation/dataset/questions.json`):** 32 manually authored questions across all 10 required categories (26 answerable, 6 unanswerable/insufficient-evidence, 3 conflicting-information).
- **Evaluation Conditions (`--mode offline`):** Real `DocumentLoaderService`, `TextChunkerService` (`1000`/`200`), `ChromaVectorStoreService` (isolated temp dir), `SemanticRetrievalService`, and `RAGService` paired with `DeterministicTextHashEmbeddings` (256-D text-only feature hashing) and `DeterministicGroundedEvalLLM` (mocked LLM reading only retrieved `[CHUNK]` blocks). **Live Gemini API calls were not executed.**

## 4. Measured Offline Retrieval Metrics (26 Answerable Queries)

| Cutoff $K$ | Precision@$K$ | Recall@$K$ | MRR | Hit Rate@$K$ |
| :--- | :---: | :---: | :---: | :---: |
| **$K = 3$** | `0.3718` | `0.8462` | `0.8590` | `0.9231` |
| **$K = 5$** | `0.2308` | `0.8654` | `0.8667` | `0.9615` |
| **$K = 10$** | `0.1346` | `0.9615` | `0.8667` | `0.9615` |

## 5. Offline Answer Quality Metrics (Mocked LLM Evaluator, 32 Questions)

- **Overall Answer Correctness Rate:** `0.9062` (29/32)
- **Answerable Correctness Rate:** `1.0000` (26/26)
- **Mean Answer Token F1 (Answerable):** `0.4443`
- **Faithfulness Rate (Answerable):** `1.0000` (26/26)
- **Citation Accuracy:** `1.0000`
- **Citation Completeness:** `0.9038`
- **Insufficient-Evidence Accuracy:** `0.5000` (3/6: 3/3 `unanswerable` refused accurately; 3/3 `insufficient_evidence` keyword-adjacent queries were falsely answered by the lexical mock LLM—highlighting why a semantic LLM is required for subtle entity-absence detection)
- **Conflict Handling Accuracy:** `0.6667` (2/3: `Q21` and `Q22` surfaced both conflicting policies; `Q23` matched only `billing_policy_2026.txt` in lexical top selection)

## 6. Measured Performance Benchmarks (`--mode offline`)

- **Corpus:** 5 files, `9,149` bytes, `10` loaded pages, `11` chunks indexed
- **Local Ingestion Timings:**
  - Document loading: `28.768 ms`
  - Chunking: `1.547 ms`
  - Embedding generation (mocked 256-D hash client): `19.686 ms`
  - Vector insertion (ChromaDB): `190.233 ms`
  - Upload throughput: `45.79 chunks/sec` (`37.19 KB/sec`)
  - Peak traced memory (`tracemalloc`): `2.332 MB`
- **Query Latencies (32 queries):**
  - Retrieval latency: mean `13.235 ms`, median `12.972 ms`, P95 `15.898 ms`, min `11.267 ms`, max `17.004 ms`
  - Mocked LLM generation latency: mean `1.447 ms`, median `0.949 ms`, P95 `1.454 ms`, min `0.731 ms`, max `15.732 ms`
  - End-to-end query latency (mocked AI): mean `14.574 ms`, median `14.169 ms`, P95 `16.283 ms`, min `12.563 ms`, max `27.671 ms`
  - Error rates: retrieval `0.0`, RAG `0.0`

## 7. Resilience & Security Findings

- Verified HTTP error handling without stack trace or key leakage across `400`, `404`, `413`, `415`, `422`, `429`, `500`, and `503`.
- Verified prompt-injection tag escaping (`[ESCAPED_CONTEXT_TAG]`), `SecretRedactingFilter` log scrubbing, absence of raw document text in logs, temp directory cleanup after both valid and failed uploads, and concurrent mixed upload/delete/query consistency.
- **Known Limitations:** Live Gemini API calls (`gemini-embedding-001`, `gemini-2.5-flash`) were not executed in this environment (no `GEMINI_API_KEY` set); offline evaluation relies on deterministic text-hash embeddings and a lexical mock LLM; HTTP layer has no built-in auth/rate-limiting middleware.
