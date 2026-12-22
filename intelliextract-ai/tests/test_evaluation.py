"""End-to-end and unit tests for synthetic Resume dataset, metrics, and evaluation runner."""

import json
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.evaluation import (
    DatasetEvaluator,
    EvaluationConfig,
    FieldCounts,
    create_mock_extraction_service,
    evaluate_document_fields,
    load_sample_dataset,
    summarize_counts,
    values_match,
)
from app.evaluation.runner import main as runner_main
from app.evaluation.runner import run_evaluation
from app.main import create_app


def test_sample_dataset_loads_6_resumes() -> None:
    samples = load_sample_dataset()
    assert len(samples) == 6
    assert all(s.document_type == "resume" for s in samples)
    assert {s.sample_id for s in samples} == {
        "res_01_standard",
        "res_02_missing_fields",
        "res_03_multiple_jobs",
        "res_04_ongoing",
        "res_05_incomplete_dates",
        "res_06_projects_certs",
    }


def test_numeric_tolerance_date_normalization_and_text_rules() -> None:
    cfg = EvaluationConfig(numeric_tolerance=0.01)
    assert values_match(100.0, 100.005, cfg) is True
    assert values_match(100.0, 100.05, cfg) is False
    assert values_match(100.0, 100.05, EvaluationConfig(numeric_tolerance=0.1)) is True

    assert values_match("2026-03-01", date(2026, 3, 1), cfg) is True
    assert values_match("2026-03-01", "2026-03-02", cfg) is False

    assert values_match("  Acme   Cloud Ltd ", "acme cloud ltd", cfg) is True
    assert values_match(["Python", "FastAPI"], ["fastapi", "python"], cfg) is True
    assert values_match(None, [], cfg) is True
    assert values_match(True, 1, cfg) is False


def test_precision_recall_f1_missing_unexpected_and_null_handling() -> None:
    expected = {
        "full_name": "Kavya Menon",
        "email": "kavya@example.org",
        "location": "Kochi, India",
        "phone_number": None,
        "technical_skills": {"value": ["Python", "FastAPI"], "source_quote": "Python, FastAPI"},
    }
    extracted = {
        "full_name": "Kavya Menon",
        "email": "wrong@example.org",  # mismatch -> FP + FN
        "location": None,  # missing -> FN
        "phone_number": "+91-90000",  # unexpected -> FP
        "technical_skills": {"value": ["FastAPI", "Python"], "source_quote": "other"},  # TP
        "extra_hallucination": "abc",  # unexpected -> FP
    }

    details, counts, exact = evaluate_document_fields(expected, extracted)
    assert exact is False
    assert counts.tp == 2
    assert counts.fp == 3
    assert counts.fn == 2
    assert counts.missing_count == 1
    assert counts.unexpected_count == 2
    assert counts.precision() == pytest.approx(2 / 5, abs=1e-4)
    assert counts.recall() == pytest.approx(2 / 4, abs=1e-4)
    assert counts.f1() == pytest.approx(2 * 0.4 * 0.5 / (0.4 + 0.5), abs=1e-4)
    assert any(d.field_name == "extra_hallucination" and d.status == "unexpected" for d in details)


def test_null_and_empty_fields_counted_as_true_negatives() -> None:
    expected = {"a": "hello", "b": None, "c": []}
    extracted = {"a": "hello", "b": None, "c": []}
    _, counts, exact = evaluate_document_fields(expected, extracted)

    assert exact is True
    assert counts.tp == 1
    assert counts.tn == 2
    assert counts.fp == 0
    assert counts.fn == 0
    assert counts.field_accuracy() == 1.0


def test_micro_vs_macro_averaging() -> None:
    field_a = FieldCounts(tp=9, fn=1, expected_present=10, extracted_present=9, total_evaluated=10)
    field_b = FieldCounts(tp=0, fn=1, expected_present=1, extracted_present=0, total_evaluated=1)

    total = FieldCounts()
    total.merge(field_a)
    total.merge(field_b)

    summary = summarize_counts(
        total,
        per_field_counts={"a": field_a, "b": field_b},
        total_documents=10,
        exact_match_documents=8,
    )
    assert summary.recall == pytest.approx(9 / 11, abs=1e-4)
    assert summary.macro_f1 == pytest.approx(0.9474 / 2, abs=1e-3)
    assert summary.exact_match_accuracy == 0.8


def test_evaluator_reports_incorrect_resume_fields() -> None:
    samples = load_sample_dataset()
    res1 = next(s for s in samples if s.sample_id == "res_01_standard")

    bad_res = json.loads(json.dumps(res1.expected_data))
    bad_res["email"] = None

    service = create_mock_extraction_service(
        [res1],
        override_predictions={"res_01_standard": bad_res},
    )
    report = DatasetEvaluator(service).evaluate([res1], mode="mock")

    assert report.evaluation_mode == "mock"
    assert report.dataset_size == 1
    assert report.successful_extractions == 1
    assert report.failed_extractions == 0
    assert report.resume_metrics.exact_match_accuracy == 0.0
    assert len(report.failed_cases) == 1
    assert report.resume_metrics.recall < 1.0


def test_end_to_end_mock_evaluation_and_json_report_cli(tmp_path: Path) -> None:
    output_file = tmp_path / "eval_report.json"
    exit_code = runner_main(["--mode", "mock", "--output-json", str(output_file)])
    assert exit_code == 0
    assert output_file.exists()

    report_json = json.loads(output_file.read_text(encoding="utf-8"))
    assert report_json["evaluation_mode"] == "mock"
    assert "DO NOT represent real Gemini" in report_json["mode_disclaimer"]
    assert report_json["dataset_size"] == 6
    assert report_json["successful_extractions"] == 6
    assert report_json["failed_extractions"] == 0
    assert report_json["overall_metrics"]["f1"] == 1.0
    assert report_json["validation_warning_count"] >= 2
    assert "resume.technical_skills" in report_json["field_metrics"]


def test_live_mode_without_api_key_fails_loudly_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="never falling back silently"):
        run_evaluation(mode="live")

    exit_code = runner_main(["--mode", "live"])
    assert exit_code == 1


def test_api_regression_with_sample_resumes() -> None:
    samples = load_sample_dataset()
    res_sample = next(s for s in samples if s.sample_id == "res_01_standard")

    service = create_mock_extraction_service([res_sample])
    app = create_app(settings=service.settings, extraction_service=service)

    with TestClient(app) as client:
        res_resp = client.post(
            "/extract/resume",
            files={
                "file": (
                    res_sample.document_path.name,
                    res_sample.document_path.read_bytes(),
                    "text/plain",
                )
            },
        )
        assert res_resp.status_code == 200
        assert res_resp.json()["data"]["full_name"] == "KAVYA MENON"


def test_failed_extraction_updates_per_field_and_macro_metrics() -> None:
    samples = load_sample_dataset()
    res1 = next(s for s in samples if s.sample_id == "res_01_standard")
    res2 = next(s for s in samples if s.sample_id == "res_02_missing_fields")

    invalid_payload = json.loads(json.dumps(res2.expected_data))
    invalid_payload["unexpected_extra"] = "fail"

    service = create_mock_extraction_service(
        [res1, res2],
        override_predictions={"res_02_missing_fields": invalid_payload},
    )
    report = DatasetEvaluator(service).evaluate([res1, res2], mode="mock")

    assert report.successful_extractions == 1
    assert report.failed_extractions == 1
    assert report.field_metrics["resume.full_name"].fn == 1
    assert report.field_metrics["resume.full_name"].recall == 0.5
    assert report.resume_metrics.macro_recall < 1.0
    assert report.overall_metrics.macro_f1 < 1.0
