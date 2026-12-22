# Synthetic Resume Sample Dataset

This directory contains **6 synthetic, deterministic resume documents** paired with independently authored ground-truth expected JSON files matching `ResumeData`.

> **Privacy & Integrity Policy:** All names, companies, emails, phone numbers, and dates are 100% synthetic. Expected JSON files were authored directly from each source resume—never copied or adjusted from model predictions.

## Layout

- `resumes/` — 6 synthetic resume scenarios:
  1. `res_01_standard.txt`: Standard technical resume with summary, skills, experience, education, and languages.
  2. `res_02_missing_fields.txt`: Sparse resume omitting contact info, experience, and dates.
  3. `res_03_multiple_jobs.txt`: Candidate with internship + multiple sequential roles.
  4. `res_04_ongoing.txt`: Ongoing employment (`Present` -> `is_current=true`, `end_date=null`).
  5. `res_05_incomplete_dates.txt`: Year-only dates (`2024`, `2021 - 2025`) preserving `null` ISO dates plus `ambiguities`.
  6. `res_06_projects_certs.txt`: Multiple projects with URLs and certifications with/without expiry dates.
- `expected/resumes/` — Ground-truth JSON files validated against `ResumeData`.
