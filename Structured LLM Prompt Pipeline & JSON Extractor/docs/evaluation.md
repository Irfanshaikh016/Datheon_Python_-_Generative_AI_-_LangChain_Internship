# IntelliExtract AI — Resume Evaluation Methodology

This document describes the synthetic resume dataset (`sample_documents/resumes/`) and field-level metrics engine (`app/evaluation/`).

---

## 1. Synthetic Resume Dataset (6 Samples)

Located in `sample_documents/resumes/` with ground truth in `sample_documents/expected/resumes/`:
1. `res_01_standard.txt` — Standard technical resume
2. `res_02_missing_fields.txt` — Sparse resume with missing contact info & dates
3. `res_03_multiple_jobs.txt` — Internship + multiple sequential roles
4. `res_04_ongoing.txt` — Ongoing employment (`is_current=true`, `end_date=null`)
5. `res_05_incomplete_dates.txt` — Year-only timelines (`null` ISO dates + `ambiguities`)
6. `res_06_projects_certs.txt` — Projects with URLs & certifications

---

## 2. Field Comparison & Metrics

- **Evidence Unwrapping & Quote Exclusion:** `technical_skills` is unwrapped to its `.value` list; `source_quote` and root `ambiguities` are excluded from correctness scoring so provenance never substitutes for factual accuracy.
- **Null / Empty Lists:** `null`, `""`, and `[]` count as absent. Matching absences count as **True Negatives (`TN`)** for Field-Level Accuracy without inflating Precision/Recall `TP`.
- **Text & Skills:** Whitespace-collapsed and case-folded; `technical_skills` is compared order-insensitively.
- **Dates:** Normalized as ISO `YYYY-MM-DD` `datetime.date` objects.
- **Micro vs. Macro Averaging:** Micro pools `TP/FP/FN` across all field occurrences; Macro averages per-field `P/R/F1` across active fields (including missed fields from failed extractions).

---

## 3. Running Evaluation

- **Mock Mode (Offline):** `.\.venv\Scripts\python.exe -m app.evaluation.runner --mode mock`
  *Verifies pipeline wiring, validation checks, and metric math (`6` resumes, `F1=1.0` on deterministic mock outputs). Does NOT measure live Gemini accuracy.*
- **Live Mode (Requires `GEMINI_API_KEY`):** `.\.venv\Scripts\python.exe -m app.evaluation.runner --mode live`
  *Fails loudly if `GEMINI_API_KEY` is missing; never falls back silently to mock mode.*
