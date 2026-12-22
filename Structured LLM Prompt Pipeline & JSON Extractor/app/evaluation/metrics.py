"""Field-level extraction comparison and Precision/Recall/F1 metrics engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

_WHITESPACE_RE = re.compile(r"\s+")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Metadata/provenance keys excluded when evaluating extracted factual values
_EVIDENCE_META_KEYS = {"source_quote", "is_ambiguous", "ambiguity_reason"}
_IGNORED_ROOT_KEYS = {"ambiguities"}


@dataclass(frozen=True)
class EvaluationConfig:
    """Normalization and comparison policy for extraction evaluation."""

    numeric_tolerance: float = 0.01
    normalize_text_case: bool = True
    collapse_whitespace: bool = True
    ignore_quote_fields: bool = True


FieldOutcome = Literal["tp", "tn", "mismatch", "missing", "unexpected"]


class FieldEvaluationDetail(BaseModel):
    """Comparison outcome for a single field within one document."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    status: FieldOutcome
    expected_value: Any = None
    extracted_value: Any = None


class MetricSummary(BaseModel):
    """Aggregated extraction quality metrics (micro and macro)."""

    model_config = ConfigDict(extra="forbid")

    precision: float
    recall: float
    f1: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    exact_match_accuracy: float
    field_level_accuracy: float
    missing_field_rate: float
    unexpected_field_rate: float
    tp: int
    fp: int
    fn: int
    tn: int
    missing_count: int
    unexpected_count: int
    expected_present_count: int
    extracted_present_count: int
    total_fields_evaluated: int
    total_documents: int
    exact_match_documents: int


@dataclass
class FieldCounts:
    """Mutable accumulator for confusion-matrix counts."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    missing_count: int = 0
    unexpected_count: int = 0
    expected_present: int = 0
    extracted_present: int = 0
    total_evaluated: int = 0

    def add_outcome(self, outcome: FieldOutcome) -> None:
        self.total_evaluated += 1
        if outcome == "tp":
            self.tp += 1
            self.expected_present += 1
            self.extracted_present += 1
        elif outcome == "tn":
            self.tn += 1
        elif outcome == "mismatch":
            self.fp += 1
            self.fn += 1
            self.expected_present += 1
            self.extracted_present += 1
        elif outcome == "missing":
            self.fn += 1
            self.missing_count += 1
            self.expected_present += 1
        elif outcome == "unexpected":
            self.fp += 1
            self.unexpected_count += 1
            self.extracted_present += 1

    def merge(self, other: "FieldCounts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.tn += other.tn
        self.missing_count += other.missing_count
        self.unexpected_count += other.unexpected_count
        self.expected_present += other.expected_present
        self.extracted_present += other.extracted_present
        self.total_evaluated += other.total_evaluated

    def precision(self) -> float:
        denom = self.tp + self.fp
        return round(self.tp / denom, 4) if denom > 0 else 0.0

    def recall(self) -> float:
        denom = self.tp + self.fn
        return round(self.tp / denom, 4) if denom > 0 else 0.0

    def f1(self) -> float:
        p = self.precision()
        r = self.recall()
        return round((2 * p * r) / (p + r), 4) if (p + r) > 0 else 0.0

    def field_accuracy(self) -> float:
        if self.total_evaluated == 0:
            return 0.0
        return round((self.tp + self.tn) / self.total_evaluated, 4)

    def missing_rate(self) -> float:
        return (
            round(self.missing_count / self.expected_present, 4)
            if self.expected_present > 0
            else 0.0
        )

    def unexpected_rate(self) -> float:
        return (
            round(self.unexpected_count / self.extracted_present, 4)
            if self.extracted_present > 0
            else 0.0
        )


def is_empty_or_null(value: Any) -> bool:
    """Treat None, blank strings, and empty lists/dicts as absent values."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def unwrap_evidence_value(value: Any) -> Any:
    """Extract the factual `.value` from an evidence wrapper dict if present."""
    if (
        isinstance(value, dict)
        and "value" in value
        and set(value.keys()).issubset({"value"} | _EVIDENCE_META_KEYS)
    ):
        return value["value"]
    return value


def normalize_text(value: str, config: EvaluationConfig) -> str:
    """Normalize text according to whitespace and case-folding configuration."""
    cleaned = value.strip()
    if config.collapse_whitespace:
        cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    if config.normalize_text_case:
        cleaned = cleaned.lower()
    return cleaned


def _try_parse_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if _ISO_DATE_RE.match(cleaned):
            try:
                return date.fromisoformat(cleaned)
            except ValueError:
                return None
    return None


def values_match(
    expected: Any,
    extracted: Any,
    config: Optional[EvaluationConfig] = None,
) -> bool:
    """Recursively compare expected and extracted values using documented normalization rules."""
    cfg = config or EvaluationConfig()
    exp = unwrap_evidence_value(expected)
    ext = unwrap_evidence_value(extracted)

    if is_empty_or_null(exp) and is_empty_or_null(ext):
        return True
    if is_empty_or_null(exp) or is_empty_or_null(ext):
        return False

    # Booleans must match strictly before int/float checks (since bool subclasses int in Python)
    if isinstance(exp, bool) or isinstance(ext, bool):
        return isinstance(exp, bool) and isinstance(ext, bool) and exp is ext

    # Numbers with configurable tolerance
    if isinstance(exp, (int, float)) and isinstance(ext, (int, float)):
        return abs(float(exp) - float(ext)) <= cfg.numeric_tolerance

    # Normalized calendar dates
    exp_date = _try_parse_date(exp)
    ext_date = _try_parse_date(ext)
    if exp_date is not None and ext_date is not None:
        return exp_date == ext_date

    # Strings
    if isinstance(exp, str) and isinstance(ext, str):
        return normalize_text(exp, cfg) == normalize_text(ext, cfg)

    # Lists (e.g., skills, line items, education, work experience)
    if isinstance(exp, list) and isinstance(ext, list):
        if len(exp) != len(ext):
            return False
        # Order-insensitive comparison when items are plain strings (e.g. technical_skills)
        if all(isinstance(item, str) for item in exp + ext):
            norm_exp = sorted(normalize_text(x, cfg) for x in exp)
            norm_ext = sorted(normalize_text(x, cfg) for x in ext)
            return norm_exp == norm_ext
        return all(values_match(a, b, cfg) for a, b in zip(exp, ext))

    # Dictionaries (nested models)
    if isinstance(exp, dict) and isinstance(ext, dict):
        ignored = {"source_quote"} if cfg.ignore_quote_fields else set()
        all_keys = (set(exp.keys()) | set(ext.keys())) - ignored
        for key in all_keys:
            if not values_match(exp.get(key), ext.get(key), cfg):
                return False
        return True

    return exp == ext


def evaluate_document_fields(
    expected_dict: dict[str, Any],
    extracted_dict: dict[str, Any],
    config: Optional[EvaluationConfig] = None,
) -> tuple[list[FieldEvaluationDetail], FieldCounts, bool]:
    """Compare all target fields in one document and return field outcomes + counts."""
    cfg = config or EvaluationConfig()
    details: list[FieldEvaluationDetail] = []
    counts = FieldCounts()
    all_match = True

    target_keys = sorted(
        (set(expected_dict.keys()) | set(extracted_dict.keys())) - _IGNORED_ROOT_KEYS
    )

    for key in target_keys:
        exp_val = unwrap_evidence_value(expected_dict.get(key))
        ext_val = unwrap_evidence_value(extracted_dict.get(key))

        # Unexpected key not present in ground-truth schema at all
        if key not in expected_dict:
            outcome: FieldOutcome = "unexpected"
            all_match = False
        else:
            exp_present = not is_empty_or_null(exp_val)
            ext_present = not is_empty_or_null(ext_val)

            if exp_present and ext_present:
                if values_match(exp_val, ext_val, cfg):
                    outcome = "tp"
                else:
                    outcome = "mismatch"
                    all_match = False
            elif exp_present and not ext_present:
                outcome = "missing"
                all_match = False
            elif not exp_present and ext_present:
                outcome = "unexpected"
                all_match = False
            else:
                outcome = "tn"

        counts.add_outcome(outcome)
        details.append(
            FieldEvaluationDetail(
                field_name=key,
                status=outcome,
                expected_value=exp_val,
                extracted_value=ext_val,
            )
        )

    return details, counts, all_match


def summarize_counts(
    counts: FieldCounts,
    *,
    per_field_counts: Optional[dict[str, FieldCounts]] = None,
    total_documents: int = 0,
    exact_match_documents: int = 0,
) -> MetricSummary:
    """Build a MetricSummary containing micro-averaged and macro-averaged metrics."""
    micro_p = counts.precision()
    micro_r = counts.recall()
    micro_f1 = counts.f1()

    if per_field_counts:
        active_fields = [
            fc for fc in per_field_counts.values() if (fc.tp + fc.fp + fc.fn) > 0
        ]
        if active_fields:
            macro_p = round(
                sum(fc.precision() for fc in active_fields) / len(active_fields), 4
            )
            macro_r = round(
                sum(fc.recall() for fc in active_fields) / len(active_fields), 4
            )
            macro_f1 = round(
                sum(fc.f1() for fc in active_fields) / len(active_fields), 4
            )
        else:
            macro_p = macro_r = macro_f1 = 0.0
    else:
        macro_p, macro_r, macro_f1 = micro_p, micro_r, micro_f1

    exact_acc = (
        round(exact_match_documents / total_documents, 4)
        if total_documents > 0
        else 0.0
    )

    return MetricSummary(
        precision=micro_p,
        recall=micro_r,
        f1=micro_f1,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        exact_match_accuracy=exact_acc,
        field_level_accuracy=counts.field_accuracy(),
        missing_field_rate=counts.missing_rate(),
        unexpected_field_rate=counts.unexpected_rate(),
        tp=counts.tp,
        fp=counts.fp,
        fn=counts.fn,
        tn=counts.tn,
        missing_count=counts.missing_count,
        unexpected_count=counts.unexpected_count,
        expected_present_count=counts.expected_present,
        extracted_present_count=counts.extracted_present,
        total_fields_evaluated=counts.total_evaluated,
        total_documents=total_documents,
        exact_match_documents=exact_match_documents,
    )
