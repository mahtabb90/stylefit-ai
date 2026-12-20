"""Artifact paths, schema validation and read-only loading for final evaluation.

This module is intentionally lightweight: it imports no model code and never
touches data. Notebook 06 and the visualisation module use it to read the
aggregate evaluation artifact, so reporting can never trigger training or a
holdout evaluation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_EVALUATION_DIR = PROJECT_ROOT / "reports" / "final_evaluation"
FINAL_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "final_evaluation"
PROTOCOL_PATH = FINAL_EVALUATION_DIR / "evaluation_protocol.json"
SUMMARY_PATH = FINAL_EVALUATION_DIR / "final_evaluation_summary.json"
LOCK_PATH = FINAL_EVALUATION_DIR / "final_evaluation.lock"

SUMMARY_SCHEMA_VERSION = "1.0"
CLASS_ORDER: List[str] = ["small", "fit", "large"]
CLASS_TO_INDEX: Dict[str, int] = {name: index for index, name in enumerate(CLASS_ORDER)}

FORBIDDEN_ARTIFACT_KEYS = frozenset(
    ["user_id", "item_id", "review_date", "rating", "review_text", "review_summary"]
)
MAX_ARTIFACT_LIST_LENGTH = 200  # aggregate curves/bins only; never per-row data

REQUIRED_SUMMARY_KEYS = {
    "schema_version",
    "phase",
    "status",
    "final_holdout_evaluated",
    "evaluated_at_utc",
    "protocol_sha256",
    "model",
    "features",
    "class_order",
    "probability_label_encoding",
    "partition",
    "holdout_history",
    "library_versions",
    "random_seeds",
    "metrics",
    "confusion_matrix",
    "reference_dummy",
    "cv_comparison",
    "bootstrap",
    "error_analysis",
    "reliability",
    "curves",
    "subgroups",
    "timing",
}


class FinalEvaluationNotAvailable(RuntimeError):
    """Raised by reporting code when the one-shot evaluation has not been run."""


def _walk(obj: Any, path: str = "$") -> Iterable[tuple]:
    yield path, obj
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            yield from _walk(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from _walk(value, f"{path}[{index}]")


def _keys(obj: Any) -> Iterable[str]:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            yield str(key)
            yield from _keys(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _keys(value)


def assert_aggregate_only(payload: Mapping[str, Any]) -> None:
    """Reject identifiers, non-finite numbers and any per-row sized lists."""
    leaked = FORBIDDEN_ARTIFACT_KEYS & set(_keys(payload))
    if leaked:
        raise ValueError(f"Artifact exposes forbidden fields: {sorted(leaked)}.")
    for path, value in _walk(payload):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Non-finite number at {path}.")
        if isinstance(value, list) and len(value) > MAX_ARTIFACT_LIST_LENGTH:
            raise ValueError(
                f"List at {path} has {len(value)} items; artifacts must stay aggregate "
                f"(max {MAX_ARTIFACT_LIST_LENGTH})."
            )


def validate_final_summary(summary: Mapping[str, Any]) -> None:
    """Validate the final-evaluation summary contract; raise ValueError on violation."""
    missing = REQUIRED_SUMMARY_KEYS - set(summary)
    if missing:
        raise ValueError(f"Summary missing keys: {sorted(missing)}.")
    if summary["schema_version"] != SUMMARY_SCHEMA_VERSION:
        raise ValueError("Unsupported summary schema version.")
    if summary["status"] != "evaluated" or summary["final_holdout_evaluated"] is not True:
        raise ValueError("A published summary must record a completed holdout evaluation.")
    if summary["class_order"] != CLASS_ORDER:
        raise ValueError(f"class_order must be {CLASS_ORDER}.")
    if summary["probability_label_encoding"] != CLASS_TO_INDEX:
        raise ValueError(f"probability_label_encoding must be {CLASS_TO_INDEX}.")
    assert_aggregate_only(summary)

    partition = summary["partition"]
    for check, passed in partition["integrity_checks"].items():
        if passed is not True:
            raise ValueError(f"Partition integrity check failed: {check}.")

    matrix = summary["confusion_matrix"]
    if matrix["labels"] != CLASS_ORDER:
        raise ValueError("Confusion-matrix labels must follow CLASS_ORDER.")
    counts = matrix["counts"]
    if len(counts) != 3 or any(len(row) != 3 for row in counts):
        raise ValueError("Confusion matrix must be 3x3.")
    if sum(map(sum, counts)) != partition["holdout_rows"]:
        raise ValueError("Confusion-matrix total does not equal the holdout row count.")
    per_class = summary["metrics"]["per_class"]
    for index, name in enumerate(CLASS_ORDER):
        if sum(counts[index]) != per_class[name]["support"]:
            raise ValueError(f"Confusion-matrix row for '{name}' does not equal its support.")
        row_total = sum(matrix["row_normalized"][index])
        if abs(row_total - 1.0) > 1e-6:
            raise ValueError("Row-normalised confusion matrix rows must sum to 1.")


def load_final_summary(path: Path = SUMMARY_PATH, required: bool = True) -> Optional[Dict[str, Any]]:
    """Read and validate the published summary (read-only; never evaluates)."""
    path = Path(path)
    if not path.exists():
        if required:
            raise FinalEvaluationNotAvailable(
                "The final evaluation has not been executed yet. It is a separate, "
                "explicitly approved one-shot step: "
                "python3 -m src.final_evaluation --confirm-sealed-holdout-evaluation. "
                "This notebook only reports saved aggregate results."
            )
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    validate_final_summary(summary)
    return summary


def load_protocol(path: Path = PROTOCOL_PATH) -> Dict[str, Any]:
    """Read the pre-registered evaluation protocol."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
