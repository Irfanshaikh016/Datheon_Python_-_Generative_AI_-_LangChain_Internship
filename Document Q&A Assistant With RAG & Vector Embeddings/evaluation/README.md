# RAG Evaluation Suite

Deterministic, reproducible evaluation harness for measuring retrieval effectiveness, answer quality, citation accuracy, and pipeline performance.

## Structure

- `dataset/documents/` — Representative multi-page PDF (`acme_hr_handbook.pdf`, `cloud_ops_runbook.pdf`) and TXT (`security_compliance.txt`, `billing_policy_legacy.txt`, `billing_policy_2026.txt`) corpus.
- `dataset/questions.json` — 32 manually authored ground-truth questions across 10 evaluation categories (`direct_factual`, `multi_chunk`, `multi_document`, `specific_page`, `similar_terminology`, `cross_evidence_reasoning`, `conflicting_information`, `unanswerable`, `misleading_assumption`, `insufficient_evidence`).
- `metrics.py` — Precision@K, Recall@K, MRR, Hit Rate@K, answer correctness, faithfulness, citation accuracy/completeness, insufficient-evidence accuracy, conflict handling, and latency stats.
- `runner.py` — Executes retrieval (`K = 3, 5, 10`), end-to-end RAG QA (`K = 5`), and ingestion/query latency benchmarks in `--mode offline` or `--mode live`.
- `results/` — Stores `latest_report.json`.

## Metric Definitions

- **Precision@K:** $(\text{relevant chunks in top } K) / \min(K, \text{retrieved})$.
- **Recall@K:** $(\text{distinct expected sources matched in top } K) / (\text{total expected sources})$.
- **MRR:** Mean of $1 / \text{rank of first relevant chunk}$ across answerable queries ($0$ if none in top $K$).
- **Hit Rate@K:** Fraction of answerable queries with at least one relevant chunk in top $K$.

## Running Evaluation

```powershell
# Offline deterministic evaluation (real loaders, chunker, ChromaDB, retrieval, RAG orchestration)
.\.venv\Scripts\python.exe -m evaluation.runner --mode offline

# Live Gemini evaluation (requires GEMINI_API_KEY)
.\.venv\Scripts\python.exe -m evaluation.runner --mode live
```
