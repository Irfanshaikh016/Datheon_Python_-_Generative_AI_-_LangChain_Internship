# Datheon — Python, Generative AI & LangChain Internship

This repository contains two production-structured Python and Generative AI backend projects built with **FastAPI**, **Pydantic V2**, **LangChain**, **ChromaDB**, and **Google Gemini**:

1. **[`Structured LLM Prompt Pipeline & JSON Extractor/`](Structured%20LLM%20Prompt%20Pipeline%20%26%20JSON%20Extractor/README.md)** — Converts unstructured resumes and CVs (`.txt`, `.pdf`, `.docx`, or raw text) into strictly validated JSON using the Google Gen AI SDK (`google-genai`), injection-hardened prompts, 3-layer validation (structural, semantic, and source-quote evidence), and a field-level Precision/Recall/F1 evaluation suite.
2. **[`Document Q&A Assistant With RAG & Vector Embeddings/`](Document%20Q%26A%20Assistant%20With%20RAG%20%26%20Vector%20Embeddings/README.md)** — Retrieval-Augmented Generation backend built with LangChain, ChromaDB, and Google Gemini (`gemini-embedding-001` & `gemini-2.5-flash`) for ingesting `.pdf` and `.txt` documents, chunking with page-level traceability, semantic retrieval, prompt-injection isolation, and verified cited answers.

---

## Repository Structure

```text
-Datheon_Python_-_Generative_AI_-_LangChain_Internship/
├── Structured LLM Prompt Pipeline & JSON Extractor/
│   ├── app/
│   │   ├── api/                        # GET /health, POST /extract/resume
│   │   ├── evaluation/                 # Field-level P/R/F1 evaluator & CLI runner
│   │   ├── prompts/                    # Injection-hardened prompt builder & few-shots
│   │   ├── schemas/                    # Pydantic V2 ResumeData & evidence schemas
│   │   ├── services/                   # GeminiService & ExtractionService
│   │   ├── utils/                      # DocumentReader (.txt/.pdf/.docx) & redacting logger
│   │   ├── validators/                 # 3-layer structural/semantic/evidence validator
│   │   ├── config.py
│   │   └── main.py
│   ├── docs/                           # Architecture, API usage, evaluation & interview docs
│   ├── sample_documents/               # Synthetic resumes & expected JSON ground truths
│   ├── tests/                          # Pytest suite
│   ├── .env.example
│   ├── pytest.ini
│   ├── requirements.txt
│   └── README.md
│
├── Document Q&A Assistant With RAG & Vector Embeddings/
│   ├── app/
│   │   ├── api/                        # FastAPI routes (/health, /documents, /query) & DI container
│   │   ├── chunking/                   # RecursiveCharacterTextSplitter with chunk traceability
│   │   ├── core/                       # Settings & SecretRedactingFilter logging
│   │   ├── document_loader/            # Validated PDF/TXT extraction & metadata processing
│   │   ├── embeddings/                 # GeminiEmbeddingService with retries & validation
│   │   ├── rag/                        # Context builder, injection-hardened prompt & citation verification
│   │   ├── retrieval/                  # Query embedder, Chroma filters & similarity search
│   │   ├── schemas/                    # Pydantic V2 request/response & domain contracts
│   │   ├── vectorstore/                # Persistent ChromaDB client, collection & rollback repository
│   │   └── main.py
│   ├── evaluation/                     # 32-question benchmark dataset, metrics & runner
│   ├── tests/                          # Unit & API regression suite
│   ├── tests_integration/              # Optional live Gemini integration tests
│   ├── .env.example
│   ├── pytest.ini
│   ├── requirements.txt
│   └── README.md
│
├── .gitignore
└── README.md
```

---

## Quick Start

Each project is self-contained with its own dependencies, environment template (`.env.example`), FastAPI server, evaluation runner, and test suite.

### 1. Run `Structured LLM Prompt Pipeline & JSON Extractor`

```bash
cd "Structured LLM Prompt Pipeline & JSON Extractor"
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Add your GEMINI_API_KEY
uvicorn app.main:app --reload
```

Run tests and offline evaluation:

```bash
pytest tests -v -rs
python -m app.evaluation.runner --mode mock
```

Full documentation: [Structured LLM Prompt Pipeline & JSON Extractor/README.md](Structured%20LLM%20Prompt%20Pipeline%20%26%20JSON%20Extractor/README.md)

### 2. Run `Document Q&A Assistant With RAG & Vector Embeddings`

```bash
cd "Document Q&A Assistant With RAG & Vector Embeddings"
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Add your GEMINI_API_KEY
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Run tests and offline evaluation:

```bash
pytest
python -m evaluation.runner --mode offline
```

Full documentation: [Document Q&A Assistant With RAG & Vector Embeddings/README.md](Document%20Q%26A%20Assistant%20With%20RAG%20%26%20Vector%20Embeddings/README.md)
