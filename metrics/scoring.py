"""Evaluation metric utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Union

from jsonschema import Draft7Validator


JsonLike = Union[Dict, list, str, int, float, bool, None]

EXTRA_FIELD_WEIGHT = 0.5
BETA = 1.5
BASE_PARSE_SCORE = 0.2
BASE_SCHEMA_SCORE = 0.2
FIELD_WEIGHT = 0.5
COVERAGE_WEIGHT = 0.1


@dataclass(frozen=True)
class FieldCounts:
    correct: int
    wrong: int
    extra: int
    expected_total: int


def _get_all_fields(obj: JsonLike, prefix: str = "") -> Dict[str, JsonLike]:
    """Recursively flatten nested JSON-like structures into dot paths."""
    fields: Dict[str, JsonLike] = {}

    if isinstance(obj, dict):
        for key, value in obj.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, (dict, list)):
                fields.update(_get_all_fields(value, full_key))
            else:
                fields[full_key] = value
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            fields.update(_get_all_fields(item, f"{prefix}[{i}]"))

    return fields


def _tally_fields(expected_fields: Dict[str, JsonLike], predicted_fields: Dict[str, JsonLike]) -> FieldCounts:
    """Count correct, wrong, and extra field predictions."""
    correct = 0
    wrong = 0

    for field_path, expected_value in expected_fields.items():
        if field_path in predicted_fields:
            if predicted_fields[field_path] == expected_value:
                correct += 1
            else:
                wrong += 1

    extra = len(predicted_fields) - len([f for f in predicted_fields if f in expected_fields])
    return FieldCounts(correct=correct, wrong=wrong, extra=max(extra, 0), expected_total=len(expected_fields))


def _f_beta(precision: float, recall: float, beta: float) -> float:
    """Compute the F-beta score with guards against zero division."""
    if precision <= 0.0 and recall <= 0.0:
        return 0.0

    beta_sq = beta * beta
    denominator = (beta_sq * precision) + recall
    if denominator <= 0.0:
        return 0.0

    return ((1 + beta_sq) * precision * recall) / denominator


def precision_recall_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """Balanced metric encouraging both correctness and coverage from extraction models."""
    del trace, pred_name, pred_trace  # Unused callback parameters

    try:
        predicted_json = json.loads(pred.output_json.strip())
        expected_json = json.loads(gold.expected_json.strip())
        schema_json = json.loads(gold.schema)
    except json.JSONDecodeError:
        return 0.0

    score = BASE_PARSE_SCORE

    validator = Draft7Validator(schema_json)
    errors = list(validator.iter_errors(predicted_json))

    if errors:
        # Allow partial credit for nearly valid outputs instead of harshly penalising.
        return max(0.1, score * 0.8)

    score += BASE_SCHEMA_SCORE

    if predicted_json == expected_json:
        return 1.0

    expected_fields = _get_all_fields(expected_json)
    predicted_fields = _get_all_fields(predicted_json)

    if not expected_fields:
        return score

    if not predicted_fields:
        return score

    counts = _tally_fields(expected_fields, predicted_fields)

    denom = counts.correct + counts.wrong + (EXTRA_FIELD_WEIGHT * counts.extra)
    precision = (counts.correct / denom) if denom > 0 else 0.0
    recall = counts.correct / counts.expected_total if counts.expected_total else 0.0

    field_quality = _f_beta(precision, recall, beta=BETA)
    coverage_bonus = recall

    final_score = score + (FIELD_WEIGHT * field_quality) + (COVERAGE_WEIGHT * coverage_bonus)
    return min(final_score, 1.0)

