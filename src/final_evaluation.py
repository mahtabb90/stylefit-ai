"""One-shot final evaluation of the locked StyleFit AI production candidate.

Workflow (only via the CLI with an explicit confirmation flag):

    python3 -m src.final_evaluation --confirm-sealed-holdout-evaluation

1. Verify the pre-registered protocol (reports/final_evaluation/evaluation_protocol.json)
   and the locked XGBoost configuration against persisted model-comparison artifacts.
2. Refuse to run if a summary or an execution lock already exists; otherwise acquire
   an exclusive lock BEFORE any data is loaded.
3. Reconstruct the original user-disjoint partition and verify it (development
   fingerprint, counts, user disjointness, complete and disjoint row coverage).
4. Fit preprocessing + XGBoost on the development partition only (balanced sample
   weights from development labels only).
5. Transform the holdout with the fitted pipeline and predict once.
6. Compute aggregate metrics, publish a validated summary atomically and leave the
   lock in place as a permanent record.

The holdout has documented prior exposure (dataset audit/EDA, baseline random split,
baseline unseen-user Dummy/Logistic Regression benchmarking). This module performs
the FIRST holdout evaluation of the locked XGBoost candidate; it does not claim the
holdout is pristine.

Interrupted runs are never retried automatically: the lock records the last stage
reached and whether holdout data was loaded. See README "Final evaluation".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from src.advanced_models import assert_no_forbidden_features
from src.cleaning import GENERAL_FIT_FEATURES, LEAKAGE_COLUMNS, METADATA_COLUMNS, TARGET_COLUMN
from src.evaluation import (
    compute_confusion_matrices,
    compute_overall_metrics,
    compute_per_class_metrics,
)
from src.explainability import (
    XGB_MODEL_NAME,
    _fingerprint,
    fit_explained_model,
    get_model_spec,
    verify_development_partition,
)
from src.final_evaluation_schema import (
    CLASS_ORDER,
    CLASS_TO_INDEX,
    FINAL_EVALUATION_DIR,
    LOCK_PATH,
    PROJECT_ROOT,
    PROTOCOL_PATH,
    SUMMARY_PATH,
    SUMMARY_SCHEMA_VERSION,
    assert_aggregate_only,
    load_protocol,
    validate_final_summary,
)
from src.model_comparison import (
    ComparisonConfig,
    PartitionedData,
    ModelSpec,
    partition_development_and_holdout,
)

COMPARISON_RESULTS_PATH = PROJECT_ROOT / "reports" / "model_comparison" / "model_comparison_results.json"
COMPARISON_SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_comparison" / "model_comparison_summary.csv"
EXPLAINABILITY_SUMMARY_PATH = PROJECT_ROOT / "reports" / "explainability" / "explainability_summary.json"
BASELINE_NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "02_baseline_models.ipynb"

PROTOCOL_VERSION = "1.0"
N_CLASSES = len(CLASS_ORDER)

DEFAULT_ANALYSIS: Dict[str, Any] = {
    "decision_rule": "argmax of predicted class scores (no threshold tuning)",
    "bootstrap": {
        "unit": "user (cluster bootstrap; repeated transactions kept with sampling multiplicity)",
        "n_resamples": 2000,
        "random_state": 42,
        "confidence_level": 0.95,
        "interval": "percentile",
        "refit": False,
    },
    "reliability": {"binning": "equal-width", "n_bins": 10, "calibration_model": None},
    "pr_curve_points": 101,
    "subgroups": {
        "min_rows": 1000,
        "min_small": 100,
        "min_large": 100,
        "top_n_categories": 6,
        "category_selection": "most frequent categories in DEVELOPMENT data",
    },
}

# (summary key, display name, CV summary CSV column stem). The CV column
# "macro_pr_auc" is Average Precision (sklearn average_precision_score).
CV_COMPARISON_METRICS = [
    ("macro_f1", "Macro F1", "macro_f1"),
    ("balanced_accuracy", "Balanced Accuracy", "balanced_accuracy"),
    ("macro_average_precision", "Macro Average Precision", "macro_pr_auc"),
    ("recall_small", "Recall (small)", "recall_small"),
    ("recall_large", "Recall (large)", "recall_large"),
]
BOOTSTRAP_METRICS = [
    "macro_f1",
    "balanced_accuracy",
    "macro_average_precision",
    "recall_small",
    "recall_large",
    "precision_small",
    "precision_large",
]

HOLDOUT_HISTORY = {
    "summary": (
        "First holdout evaluation of the locked XGBoost candidate, with documented "
        "prior baseline exposure. The partition is not pristine."
    ),
    "partition_defined": (
        "2026-08-03 (baseline phase, commit dc7e644) by unseen_user_split(n_splits=5, "
        "random_state=42); labelled 'sealed' from the model-comparison phase (2026-09-07)."
    ),
    "prior_exposure": [
        "Full-dataset dataset audit and exploratory data analysis (cleaning rules, category handling).",
        "Baseline stratified random 80/20 split mixed these rows into baseline training and test sets.",
        "Baseline unseen-user benchmark evaluated Dummy and unweighted Logistic Regression on this partition.",
    ],
    "never_used_for": [
        "Training, selecting, tuning or thresholding any tree model.",
        "Selecting the locked XGBoost configuration (development-only user-disjoint CV).",
        "Explainability analysis (development data only).",
    ],
}

ERROR_CONSEQUENCES = {
    ("small", "fit"): "Missed warning: the garment was reported small but the model indicated a likely fit; a customer could receive an item that feels tight.",
    ("large", "fit"): "Missed warning: the garment was reported large but the model indicated a likely fit; a customer could receive an item that feels loose.",
    ("fit", "small"): "False alarm: the garment fit, but the model warned it may run small; a customer might size up unnecessarily or abandon a suitable choice.",
    ("fit", "large"): "False alarm: the garment fit, but the model warned it may run large; a customer might size down unnecessarily or abandon a suitable choice.",
    ("small", "large"): "Opposite-direction error: guidance points the wrong way (reported small, model indicated large); the most misleading error type.",
    ("large", "small"): "Opposite-direction error: guidance points the wrong way (reported large, model indicated small); the most misleading error type.",
}


class FinalEvaluationError(RuntimeError):
    """Base class for refusals of the one-shot evaluation."""


class AlreadyEvaluatedError(FinalEvaluationError):
    """A published summary or an execution lock already exists."""


class ProtocolMismatchError(FinalEvaluationError):
    """The live configuration does not match the pre-registered protocol."""


class PartitionIntegrityError(FinalEvaluationError):
    """The reconstructed partition does not match the verified original partition."""


def _log(message: str) -> None:
    print(message.encode("ascii", "replace").decode("ascii"), flush=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Label encoding and probability metrics (explicit small=0, fit=1, large=2)
# ---------------------------------------------------------------------------


def encode_labels(labels: Sequence[Any]) -> np.ndarray:
    """Encode class labels explicitly as small=0, fit=1, large=2."""
    values = pd.Series(labels).astype(str)
    unknown = set(values.unique()) - set(CLASS_ORDER)
    if unknown:
        raise ValueError(f"Unknown class labels: {sorted(unknown)}.")
    return values.map(CLASS_TO_INDEX).to_numpy(dtype=int)


def validate_probability_matrix(probabilities: np.ndarray, n_rows: int) -> np.ndarray:
    """Probability columns must be [P(small), P(fit), P(large)] and rows must sum to 1."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (n_rows, N_CLASSES):
        raise ValueError(f"Probabilities must have shape {(n_rows, N_CLASSES)}; got {probabilities.shape}.")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probabilities must be finite and within [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Probability rows must sum to 1.")
    return probabilities


def one_hot(y_index: np.ndarray) -> np.ndarray:
    return np.eye(N_CLASSES)[np.asarray(y_index, dtype=int)]


def multiclass_log_loss(y_index: np.ndarray, probabilities: np.ndarray, eps: float = 1e-15) -> float:
    """Mean negative log probability assigned to the true class (column = class index)."""
    picked = probabilities[np.arange(len(y_index)), y_index]
    return float(-np.mean(np.log(np.clip(picked, eps, 1.0))))


def multiclass_brier_score(y_index: np.ndarray, probabilities: np.ndarray) -> float:
    """Mean over rows of sum_c (p_c - y_c)^2; range [0, 2]."""
    return float(np.mean(np.sum((probabilities - one_hot(y_index)) ** 2, axis=1)))


def trapezoidal_pr_auc(y_binary: np.ndarray, scores: np.ndarray) -> float:
    """Trapezoidal area under the PR curve (reference only; differs from Average Precision)."""
    precision, recall, _ = precision_recall_curve(y_binary, scores)
    return float(auc(recall, precision))


def compute_probability_metrics_encoded(y_index: np.ndarray, probabilities: np.ndarray) -> Dict[str, Any]:
    """One-vs-rest probability metrics using explicit integer class encoding.

    Average Precision = sum_n (R_n - R_{n-1}) P_n (step-wise, sklearn).
    Trapezoidal PR-AUC is reported separately and is NOT Average Precision.
    """
    y_index = np.asarray(y_index, dtype=int)
    probabilities = validate_probability_matrix(probabilities, len(y_index))
    targets = one_hot(y_index)
    per_class: Dict[str, Dict[str, float]] = {}
    for index, name in enumerate(CLASS_ORDER):
        y_binary = targets[:, index]
        if y_binary.min() == y_binary.max():
            raise ValueError(f"Class '{name}' must have positive and negative examples.")
        scores = probabilities[:, index]
        per_class[name] = {
            "prevalence": float(y_binary.mean()),
            "roc_auc_ovr": float(roc_auc_score(y_binary, scores)),
            "average_precision": float(average_precision_score(y_binary, scores)),
            "trapezoidal_pr_auc": trapezoidal_pr_auc(y_binary, scores),
            "brier_ovr": float(np.mean((scores - y_binary) ** 2)),
            "mean_predicted_score": float(scores.mean()),
        }
    return {
        "log_loss": multiclass_log_loss(y_index, probabilities),
        "brier_multiclass": multiclass_brier_score(y_index, probabilities),
        "macro_roc_auc_ovr": float(np.mean([v["roc_auc_ovr"] for v in per_class.values()])),
        "macro_average_precision": float(np.mean([v["average_precision"] for v in per_class.values()])),
        "macro_trapezoidal_pr_auc": float(np.mean([v["trapezoidal_pr_auc"] for v in per_class.values()])),
        "per_class": per_class,
    }


def reliability_bins(y_index: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """One-vs-rest equal-width reliability bins and ECE per class (descriptive only)."""
    probabilities = validate_probability_matrix(probabilities, len(y_index))
    targets = one_hot(y_index)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    result: Dict[str, Any] = {}
    for index, name in enumerate(CLASS_ORDER):
        scores = probabilities[:, index]
        observed = targets[:, index]
        bin_ids = np.minimum((scores * n_bins).astype(int), n_bins - 1)
        bins = []
        ece = 0.0
        max_gap = 0.0
        for b in range(n_bins):
            mask = bin_ids == b
            count = int(mask.sum())
            if count:
                mean_score = float(scores[mask].mean())
                frequency = float(observed[mask].mean())
                gap = abs(frequency - mean_score)
                ece += count / len(scores) * gap
                max_gap = max(max_gap, gap)
            else:
                mean_score = None
                frequency = None
            bins.append(
                {
                    "lower": float(edges[b]),
                    "upper": float(edges[b + 1]),
                    "count": count,
                    "mean_predicted_score": mean_score,
                    "observed_frequency": frequency,
                }
            )
        result[name] = {
            "bins": bins,
            "expected_calibration_error": float(ece),
            "max_calibration_gap": float(max_gap),
        }
    return result


def precision_recall_on_grid(y_binary: np.ndarray, scores: np.ndarray, n_points: int = 101) -> Dict[str, Any]:
    """Interpolated precision (max precision at recall >= r) on a fixed recall grid.

    Only for plotting. Average Precision and trapezoidal PR-AUC are computed from
    the full predictions, never from these reduced points.
    """
    precision, recall, _ = precision_recall_curve(y_binary, scores)
    order = np.argsort(recall, kind="mergesort")
    recall_sorted = recall[order]
    precision_suffix_max = np.maximum.accumulate(precision[order][::-1])[::-1]
    grid = np.linspace(0.0, 1.0, n_points)
    positions = np.searchsorted(recall_sorted, grid, side="left")
    interpolated = np.where(
        positions < len(recall_sorted),
        precision_suffix_max[np.minimum(positions, len(recall_sorted) - 1)],
        0.0,
    )
    return {
        "recall": [round(float(v), 6) for v in grid],
        "precision": [round(float(v), 6) for v in interpolated],
    }


# ---------------------------------------------------------------------------
# Weighted point metrics and user-level cluster bootstrap
# ---------------------------------------------------------------------------


def _metrics_from_counts(confusion: np.ndarray) -> Dict[str, float]:
    confusion = np.asarray(confusion, dtype=float)
    true_totals = confusion.sum(axis=1)
    predicted_totals = confusion.sum(axis=0)
    diagonal = np.diag(confusion)
    recall = np.divide(diagonal, true_totals, out=np.zeros(N_CLASSES), where=true_totals > 0)
    precision = np.divide(diagonal, predicted_totals, out=np.zeros(N_CLASSES), where=predicted_totals > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros(N_CLASSES), where=denominator > 0)
    metrics = {
        "accuracy": float(diagonal.sum() / confusion.sum()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[true_totals > 0].mean()),
    }
    for index, name in enumerate(CLASS_ORDER):
        metrics[f"recall_{name}"] = float(recall[index])
        metrics[f"precision_{name}"] = float(precision[index])
        metrics[f"f1_{name}"] = float(f1[index])
    return metrics


def weighted_point_metrics(
    y_index: np.ndarray,
    predicted_index: np.ndarray,
    probabilities: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Classification + AP metrics with optional integer row weights (= replication)."""
    weights = np.ones(len(y_index)) if weights is None else np.asarray(weights, dtype=float)
    confusion = np.bincount(
        y_index * N_CLASSES + predicted_index, weights=weights, minlength=N_CLASSES**2
    ).reshape(N_CLASSES, N_CLASSES)
    metrics = _metrics_from_counts(confusion)
    targets = one_hot(y_index)
    average_precisions = []
    for index in range(N_CLASSES):
        positive_weight = float(weights[targets[:, index] == 1].sum())
        if positive_weight == 0 or positive_weight == weights.sum():
            average_precisions.append(np.nan)
            continue
        average_precisions.append(
            float(average_precision_score(targets[:, index], probabilities[:, index], sample_weight=weights))
        )
    metrics["macro_average_precision"] = float(np.mean(average_precisions))
    return metrics


def bootstrap_row_weights(user_codes: np.ndarray, n_users: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n_users users with replacement; each row inherits its user's draw count."""
    multiplicity = np.bincount(rng.integers(0, n_users, n_users), minlength=n_users)
    return multiplicity[np.asarray(user_codes)]


def user_cluster_bootstrap(
    y_index: np.ndarray,
    predicted_index: np.ndarray,
    probabilities: np.ndarray,
    users: Sequence[Any],
    n_resamples: int = 2000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    metrics: Sequence[str] = BOOTSTRAP_METRICS,
) -> Dict[str, Any]:
    """Percentile CIs from resampling USERS with replacement (fixed predictions, no refit).

    Each resampled user contributes all of their transactions; a user drawn k times
    contributes each transaction k times (implemented as integer row weights).
    """
    user_codes, unique_users = pd.factorize(pd.Series(users).astype(str))
    n_users = len(unique_users)
    rng = np.random.default_rng(random_state)
    samples = np.full((n_resamples, len(metrics)), np.nan)
    for replicate in range(n_resamples):
        replicate_metrics = weighted_point_metrics(
            y_index, predicted_index, probabilities, weights=bootstrap_row_weights(user_codes, n_users, rng)
        )
        samples[replicate] = [replicate_metrics[name] for name in metrics]
    point = weighted_point_metrics(y_index, predicted_index, probabilities)
    alpha = (1 - confidence_level) / 2
    results = {}
    for column, name in enumerate(metrics):
        values = samples[:, column]
        valid = values[np.isfinite(values)]
        results[name] = {
            "point_estimate": point[name],
            "ci_lower": float(np.percentile(valid, 100 * alpha)),
            "ci_upper": float(np.percentile(valid, 100 * (1 - alpha))),
            "bootstrap_mean": float(valid.mean()),
            "bootstrap_std": float(valid.std(ddof=1)),
            "valid_resamples": int(len(valid)),
        }
    return {
        "n_resamples": int(n_resamples),
        "random_state": int(random_state),
        "confidence_level": float(confidence_level),
        "n_users": int(n_users),
        "n_rows": int(len(y_index)),
        "metrics": results,
    }


# ---------------------------------------------------------------------------
# Error analysis, subgroups and the Dummy reference
# ---------------------------------------------------------------------------


def error_analysis(confusion_counts: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """Business-oriented decomposition of every off-diagonal confusion cell."""
    counts = np.asarray(confusion_counts, dtype=int)
    total = int(counts.sum())
    true_totals = counts.sum(axis=1)
    predicted_totals = counts.sum(axis=0)
    cells = []
    for (actual, predicted), consequence in ERROR_CONSEQUENCES.items():
        i, j = CLASS_TO_INDEX[actual], CLASS_TO_INDEX[predicted]
        count = int(counts[i, j])
        cells.append(
            {
                "actual": actual,
                "predicted": predicted,
                "count": count,
                "share_of_all_rows": count / total,
                "share_of_actual_class": count / true_totals[i] if true_totals[i] else 0.0,
                "share_of_predicted_class": count / predicted_totals[j] if predicted_totals[j] else 0.0,
                "error_type": "opposite_direction" if {actual, predicted} == {"small", "large"} else "adjacent",
                "practical_consequence": consequence,
            }
        )
    reliability = {}
    for name in CLASS_ORDER:
        j = CLASS_TO_INDEX[name]
        predicted = int(predicted_totals[j])
        correct = int(counts[j, j])
        reliability[name] = {
            "predicted_count": predicted,
            "correct_count": correct,
            "share_correct_when_predicted": correct / predicted if predicted else 0.0,
        }
    opposite = sum(c["count"] for c in cells if c["error_type"] == "opposite_direction")
    adjacent = sum(c["count"] for c in cells if c["error_type"] == "adjacent")
    return {
        "cells": cells,
        "when_predicted": reliability,
        "adjacent_error_rate": adjacent / total,
        "opposite_direction_error_rate": opposite / total,
    }


def define_subgroups(X_development: pd.DataFrame, top_n_categories: int) -> List[Dict[str, Any]]:
    """Subgroup definitions derived from DEVELOPMENT features only (never the holdout)."""
    definitions: List[Dict[str, Any]] = []
    for category in X_development["category"].value_counts().head(top_n_categories).index:
        definitions.append({"dimension": "Clothing category", "group": str(category), "column": "category", "kind": "equals", "value": str(category)})
    for column, label in (("parsed_weight_lbs", "Weight"), ("bust_band_size", "Bust size")):
        definitions.append({"dimension": label, "group": "provided", "column": column, "kind": "provided"})
        definitions.append({"dimension": label, "group": "missing", "column": column, "kind": "missing"})
    for body_type in sorted(X_development["body_type"].dropna().astype(str).unique()):
        definitions.append({"dimension": "Body type", "group": body_type, "column": "body_type", "kind": "equals", "value": body_type})
    definitions.append({"dimension": "Body type", "group": "not provided", "column": "body_type", "kind": "missing"})
    return definitions


def _subgroup_mask(X: pd.DataFrame, definition: Mapping[str, Any]) -> np.ndarray:
    column = X[definition["column"]]
    if definition["kind"] == "equals":
        return (column.astype(str) == definition["value"]).to_numpy() & column.notna().to_numpy()
    if definition["kind"] == "missing":
        return column.isna().to_numpy()
    if definition["kind"] == "provided":
        return column.notna().to_numpy()
    raise ValueError(f"Unknown subgroup kind {definition['kind']!r}.")


def subgroup_analysis(
    X: pd.DataFrame,
    y_index: np.ndarray,
    predicted_index: np.ndarray,
    definitions: Sequence[Mapping[str, Any]],
    min_rows: int,
    min_small: int,
    min_large: int,
) -> List[Dict[str, Any]]:
    """Descriptive per-subgroup metrics; groups below thresholds report counts only."""
    rows = []
    for definition in definitions:
        mask = _subgroup_mask(X, definition)
        n = int(mask.sum())
        class_counts = np.bincount(y_index[mask], minlength=N_CLASSES)
        record: Dict[str, Any] = {
            "dimension": definition["dimension"],
            "group": definition["group"],
            "n": n,
            "n_small": int(class_counts[0]),
            "n_fit": int(class_counts[1]),
            "n_large": int(class_counts[2]),
        }
        reasons = []
        if n < min_rows:
            reasons.append(f"n < {min_rows}")
        if class_counts[0] < min_small:
            reasons.append(f"small < {min_small}")
        if class_counts[2] < min_large:
            reasons.append(f"large < {min_large}")
        record["sufficient"] = not reasons
        record["insufficient_reason"] = "; ".join(reasons) or None
        if not reasons:
            confusion = np.bincount(
                y_index[mask] * N_CLASSES + predicted_index[mask], minlength=N_CLASSES**2
            ).reshape(N_CLASSES, N_CLASSES)
            metrics = _metrics_from_counts(confusion)
            for key in ("macro_f1", "balanced_accuracy", "recall_small", "recall_large", "precision_small", "precision_large"):
                record[key] = metrics[key]
        rows.append(record)
    return rows


def dummy_reference(X_development: pd.DataFrame, y_development: pd.Series, X_holdout: pd.DataFrame, y_holdout: pd.Series) -> Dict[str, Any]:
    """Most-frequent Dummy, majority class learned from development labels only."""
    dummy = DummyClassifier(strategy="most_frequent").fit(X_development, y_development)
    predictions = np.asarray(dummy.predict(X_holdout)).astype(str)
    raw, _ = compute_confusion_matrices(y_holdout, predictions, CLASS_ORDER)
    return {
        "strategy": "most_frequent",
        "majority_class_from_development": str(dummy.classes_[np.argmax(dummy.class_prior_)]),
        "overall": compute_overall_metrics(y_holdout, predictions, CLASS_ORDER),
        "per_class": compute_per_class_metrics(y_holdout, predictions, CLASS_ORDER),
        "confusion_matrix": raw.tolist(),
        "note": "Constant predictions; probability metrics are not informative and are omitted.",
    }


# ---------------------------------------------------------------------------
# Persisted references, locked configuration and protocol pre-registration
# ---------------------------------------------------------------------------


def read_historical_holdout_fit_share(notebook_path: Path = BASELINE_NOTEBOOK_PATH) -> float:
    """Baseline Dummy accuracy on the unseen-user test set (= its 'fit' share, rounded)."""
    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            text = "".join(output.get("text", "")) or "".join(output.get("data", {}).get("text/plain", ""))
            for line in text.splitlines():
                if "Dummy (Most Frequent)" in line and "Unseen User" in line:
                    match = re.search(r"Unseen User\s+([0-9.]+)", line)
                    if match:
                        return float(match.group(1))
    raise ValueError("Historical baseline unseen-user Dummy accuracy not found.")


def load_persisted_references(
    comparison_results_path: Path = COMPARISON_RESULTS_PATH,
    comparison_summary_path: Path = COMPARISON_SUMMARY_PATH,
    explainability_summary_path: Path = EXPLAINABILITY_SUMMARY_PATH,
    baseline_notebook_path: Path = BASELINE_NOTEBOOK_PATH,
) -> Dict[str, Any]:
    """Collect every persisted fact the evaluation is pre-registered against (no data access)."""
    results = json.loads(Path(comparison_results_path).read_text(encoding="utf-8"))
    persisted_models = [m for m in results["models"] if m["name"] == XGB_MODEL_NAME]
    if len(persisted_models) != 1:
        raise ProtocolMismatchError(f"Persisted configuration for '{XGB_MODEL_NAME}' not found.")
    explainability = json.loads(Path(explainability_summary_path).read_text(encoding="utf-8"))
    leading = explainability.get("leading_candidate", {}).get("model")
    if leading != XGB_MODEL_NAME:
        raise ProtocolMismatchError(f"Recorded leading candidate is {leading!r}, not {XGB_MODEL_NAME!r}.")
    cv = pd.read_csv(comparison_summary_path).set_index("model").loc[XGB_MODEL_NAME]
    manifest = results["holdout"]
    return {
        "comparison_config": {
            key: results["config"][key]
            for key in ("random_state", "holdout_n_splits", "cv_n_splits", "min_category_frequency")
        },
        "persisted_model": persisted_models[0],
        "comparison_final_holdout_evaluated": bool(results["final_holdout_evaluated"]),
        "expected_partition": {
            "development_rows": int(manifest["development_rows"]),
            "development_unique_users": int(manifest["development_unique_users"]),
            "holdout_rows": int(manifest["rows"]),
            "holdout_unique_users": int(manifest["unique_users"]),
            "total_rows": int(manifest["development_rows"]) + int(manifest["rows"]),
            "manifest_status": manifest["status"],
            "development_fingerprint_sha256": explainability["provenance"]["development_fingerprint_sha256"],
        },
        "historical_holdout_fit_share": read_historical_holdout_fit_share(baseline_notebook_path),
        "cv_reference": {
            key: {"cv_mean": float(cv[f"{column}_mean"]), "cv_std": float(cv[f"{column}_std"]), "cv_column": f"{column}_mean"}
            for key, _, column in CV_COMPARISON_METRICS
        },
        "leading_candidate": leading,
    }


def locked_model_block(spec: ModelSpec, min_category_frequency: int) -> Dict[str, Any]:
    return {
        "name": spec.name,
        "estimator": "xgboost.XGBClassifier wrapped by src.model_comparison.FixedClassXGBClassifier",
        "parameters": dict(spec.parameters),
        "size_strategy": spec.size_strategy,
        "scale_numeric": spec.scale_numeric,
        "balanced_sample_weight": spec.balanced_sample_weight,
        "sample_weight_rule": "sklearn compute_sample_weight('balanced', development labels only)",
        "preprocessing": {
            "builder": "src.preprocessing.build_preprocessor",
            "scale_numeric": spec.scale_numeric,
            "size_strategy": spec.size_strategy,
            "min_category_frequency": int(min_category_frequency),
            "sparse_output": True,
            "numeric": "median imputation, unscaled",
            "categorical": "constant '__missing__' imputation + OneHotEncoder(handle_unknown='infrequent_if_exist')",
            "fit_on": "development partition only; holdout is transform-only",
        },
    }


def verify_locked_configuration(spec: ModelSpec, references: Mapping[str, Any]) -> None:
    """The live spec must equal the persisted model-comparison configuration."""
    persisted = references["persisted_model"]
    live = {
        "name": spec.name,
        "parameters": dict(spec.parameters),
        "size_strategy": spec.size_strategy,
        "scale_numeric": spec.scale_numeric,
        "balanced_sample_weight": spec.balanced_sample_weight,
    }
    expected = {key: persisted[key] for key in live}
    if live != expected:
        raise ProtocolMismatchError(f"Locked configuration drift detected: live={live} persisted={expected}.")


def build_evaluation_protocol(
    references: Mapping[str, Any],
    analysis: Mapping[str, Any] = DEFAULT_ANALYSIS,
) -> Dict[str, Any]:
    """Pre-registered protocol (deterministic; no timestamps, no data)."""
    config = references["comparison_config"]
    spec = get_model_spec(XGB_MODEL_NAME, random_state=config["random_state"])
    verify_locked_configuration(spec, references)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "phase": "final_model_evaluation",
        "model": locked_model_block(spec, config["min_category_frequency"]),
        "features": list(GENERAL_FIT_FEATURES),
        "excluded_from_inputs": [*LEAKAGE_COLUMNS, *METADATA_COLUMNS, TARGET_COLUMN],
        "identifier_use": "user_id only for partition integrity checks and the user-level bootstrap (in memory, never persisted)",
        "class_order": list(CLASS_ORDER),
        "probability_label_encoding": dict(CLASS_TO_INDEX),
        "partition": {
            "method": "src.model_comparison.partition_development_and_holdout -> src.splitting.unseen_user_split",
            "random_state": config["random_state"],
            "holdout_n_splits": config["holdout_n_splits"],
            **references["expected_partition"],
            "primary_integrity_checks": [
                "deterministic reconstruction of the original split",
                "development fingerprint equals the explainability-phase fingerprint",
                "expected development and holdout row and user counts",
                "zero overlapping users",
                "complete and disjoint row coverage of the cleaned, de-duplicated data",
            ],
            "supporting_evidence": {
                "historical_holdout_fit_share": references["historical_holdout_fit_share"],
                "source": "notebooks/02_baseline_models.ipynb, Dummy (Most Frequent) accuracy, Unseen User",
                "comparison": "reconstructed 'fit' share rounded to 6 decimals",
                "role": "supporting evidence only; not a gate",
            },
        },
        "holdout_history": HOLDOUT_HISTORY,
        "cv_reference": references["cv_reference"],
        "analysis": dict(analysis),
        "metrics": {
            "primary": "macro_f1",
            "secondary": ["accuracy", "balanced_accuracy", "weighted_f1", "macro_average_precision", "macro_roc_auc_ovr"],
            "per_class": ["precision", "recall", "f1", "support", "average_precision", "roc_auc_ovr"],
            "probability_reliability": ["log_loss", "brier_multiclass", "brier_ovr", "reliability_bins", "expected_calibration_error"],
            "average_precision_definition": "sklearn average_precision_score: sum_n (R_n - R_(n-1)) P_n; computed from full predictions",
            "trapezoidal_pr_auc": "reported separately as a reference; not Average Precision",
            "uncertainty": "CV std = spread across 3 development folds; bootstrap CI = user-level resampling of fixed holdout predictions",
        },
        "references": {
            "included": "Dummy most_frequent (majority class from development labels)",
            "excluded": "Random Forest or any other learned model is NOT evaluated on the holdout",
        },
        "calibration": "No calibration model. Probabilities are uncalibrated model scores (balanced sample weights).",
        "forbidden": ["hyperparameter tuning", "threshold optimisation", "feature selection", "model switching", "calibration fitted on holdout"],
        "execution": {
            "command": "python3 -m src.final_evaluation --confirm-sealed-holdout-evaluation",
            "single_shot": True,
            "lock_file": "reports/final_evaluation/final_evaluation.lock",
            "summary_file": "reports/final_evaluation/final_evaluation_summary.json",
            "recovery": "Lock persists after success or failure; reruns are refused. A failure after holdout data was loaded counts as an exposure and must be documented before any explicitly approved rerun.",
        },
    }


def protocol_sha256(protocol: Mapping[str, Any]) -> str:
    content = {k: v for k, v in protocol.items() if k not in ("created_at_utc", "protocol_sha256")}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def write_evaluation_protocol(
    path: Path = PROTOCOL_PATH,
    references: Optional[Mapping[str, Any]] = None,
    analysis: Mapping[str, Any] = DEFAULT_ANALYSIS,
) -> Dict[str, Any]:
    """Create the protocol file; refuse to overwrite a different existing protocol."""
    references = references if references is not None else load_persisted_references()
    protocol = build_evaluation_protocol(references, analysis)
    digest = protocol_sha256(protocol)
    path = Path(path)
    if path.exists():
        existing = load_protocol(path)
        if existing.get("protocol_sha256") != digest:
            raise ProtocolMismatchError(f"A different protocol already exists at {path}; it will not be overwritten.")
        return existing
    protocol = {**protocol, "created_at_utc": _utc_now(), "protocol_sha256": digest}
    assert_aggregate_only(protocol)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    return protocol


def verify_protocol(
    stored: Mapping[str, Any],
    references: Mapping[str, Any],
    analysis: Mapping[str, Any] = DEFAULT_ANALYSIS,
) -> str:
    """Stored protocol hash must equal both its own content hash and the live protocol hash."""
    expected = protocol_sha256(build_evaluation_protocol(references, analysis))
    if protocol_sha256(stored) != stored.get("protocol_sha256"):
        raise ProtocolMismatchError("Stored protocol content does not match its recorded hash.")
    if stored.get("protocol_sha256") != expected:
        raise ProtocolMismatchError("Live configuration/analysis differs from the pre-registered protocol.")
    return expected


# ---------------------------------------------------------------------------
# Partition verification
# ---------------------------------------------------------------------------


def verify_partitions(parts: PartitionedData, expected: Mapping[str, Any]) -> Dict[str, bool]:
    """Primary integrity checks. Raises PartitionIntegrityError if any check fails."""
    for frame, context in ((parts.development_X, "development"), (parts.holdout_X, "holdout")):
        assert_no_forbidden_features(frame, context=context)
    development_users = set(parts.development_users.astype(str))
    holdout_users = set(parts.holdout_users.astype(str))
    development_index = parts.development_X.index
    holdout_index = parts.holdout_X.index
    checks = {
        "development_features_exact": list(parts.development_X.columns) == GENERAL_FIT_FEATURES,
        "holdout_features_exact": list(parts.holdout_X.columns) == GENERAL_FIT_FEATURES,
        "development_fingerprint_matches": _fingerprint(
            parts.development_X, parts.development_y, parts.development_users
        ) == expected["development_fingerprint_sha256"],
        "development_rows_match": len(parts.development_X) == expected["development_rows"],
        "development_users_match": len(development_users) == expected["development_unique_users"],
        "holdout_rows_match": len(parts.holdout_X) == expected["holdout_rows"],
        "holdout_users_match": len(holdout_users) == expected["holdout_unique_users"],
        "total_rows_match": len(parts.all_index) == expected["total_rows"],
        "zero_user_overlap": development_users.isdisjoint(holdout_users),
        "rows_disjoint": development_index.intersection(holdout_index).empty,
        "rows_complete": (
            development_index.union(holdout_index).sort_values().equals(parts.all_index.sort_values())
            and len(development_index) + len(holdout_index) == len(parts.all_index)
        ),
        "labels_aligned": parts.holdout_X.index.equals(parts.holdout_y.index)
        and parts.holdout_X.index.equals(parts.holdout_users.index),
        "all_classes_in_holdout": set(parts.holdout_y.astype(str)) == set(CLASS_ORDER),
        "manifest_sealed_status": parts.manifest.get("status") == expected["manifest_status"],
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise PartitionIntegrityError(f"Partition integrity checks failed: {failed}.")
    return checks


def supporting_prevalence_evidence(holdout_y: pd.Series, historical_share: float, decimals: int = 6) -> Dict[str, Any]:
    reconstructed = float((holdout_y.astype(str) == "fit").mean())
    return {
        "historical_holdout_fit_share": float(historical_share),
        "reconstructed_fit_share_rounded": round(reconstructed, decimals),
        "decimals": decimals,
        "consistent": round(reconstructed, decimals) == round(float(historical_share), decimals),
        "role": "supporting evidence only; primary checks are the integrity checks",
    }


# ---------------------------------------------------------------------------
# Execution guard (exclusive lock, staged status, atomic publication)
# ---------------------------------------------------------------------------


class EvaluationGuard:
    """Exclusive, persistent execution lock for the one-shot evaluation."""

    def __init__(self, lock_path: Path = LOCK_PATH, summary_path: Path = SUMMARY_PATH):
        self.lock_path = Path(lock_path)
        self.summary_path = Path(summary_path)
        self.state: Dict[str, Any] = {}

    def preflight(self) -> None:
        if self.summary_path.exists():
            raise AlreadyEvaluatedError(f"Final evaluation already published at {self.summary_path}; it will not be repeated.")
        if self.lock_path.exists():
            raise AlreadyEvaluatedError(
                f"Execution lock exists at {self.lock_path} (another run is active or a previous run "
                f"did not complete): {self.lock_path.read_text(encoding='utf-8')[:500]}"
            )

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise AlreadyEvaluatedError(f"Execution lock already held: {self.lock_path}.") from exc
        self.state = {
            "status": "running",
            "stage": "lock_acquired",
            "holdout_data_loaded": False,
            "pid": os.getpid(),
            "started_at_utc": _utc_now(),
            "history": [{"stage": "lock_acquired", "at_utc": _utc_now()}],
        }
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(self.state, indent=2))

    def update(self, stage: str, **fields: Any) -> None:
        self.state.update(fields)
        self.state["stage"] = stage
        self.state["history"].append({"stage": stage, "at_utc": _utc_now()})
        temporary = self.lock_path.with_name(self.lock_path.name + ".tmp")
        temporary.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(temporary, self.lock_path)

    def fail(self, error: BaseException) -> None:
        self.update(
            "failed",
            status="failed",
            failed_after_stage=self.state["history"][-1]["stage"],
            error_type=type(error).__name__,
            error_message=str(error)[:500].encode("ascii", "replace").decode("ascii"),
            recovery=(
                "Do not rerun automatically. If holdout_data_loaded is true this attempt is an "
                "exposure and must be documented before any explicitly approved rerun."
            ),
        )


def publish_summary(summary: Mapping[str, Any], path: Path = SUMMARY_PATH) -> Path:
    """Validate, write to a temporary file, re-validate, then create the final file exclusively."""
    validate_final_summary(summary)
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    validate_final_summary(json.loads(text))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(temporary, "x", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)  # fails if the summary already exists
        except FileExistsError as exc:
            raise AlreadyEvaluatedError(f"Summary already exists at {path}.") from exc
        except OSError:
            if os.name != "nt":
                raise
            os.rename(temporary, path)  # on Windows rename never overwrites
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


# ---------------------------------------------------------------------------
# Summary assembly
# ---------------------------------------------------------------------------


def _library_versions() -> Dict[str, str]:
    import scipy
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }


def _code_version() -> Dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip())
        return {"git_commit": commit, "working_tree_dirty": dirty}
    except Exception:  # pragma: no cover - git unavailable
        return {"git_commit": None, "working_tree_dirty": None}


def build_final_summary(
    protocol: Mapping[str, Any],
    parts: PartitionedData,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    integrity_checks: Mapping[str, bool],
    supporting_evidence: Mapping[str, Any],
    timing: Mapping[str, float],
) -> Dict[str, Any]:
    """Assemble the aggregate-only summary from fixed holdout predictions."""
    analysis = protocol["analysis"]
    y_true = parts.holdout_y.astype(str).to_numpy()
    y_index = encode_labels(y_true)
    predicted_index = encode_labels(y_pred)
    probabilities = validate_probability_matrix(probabilities, len(y_index))
    if not np.array_equal(predicted_index, probabilities.argmax(axis=1)):
        raise ValueError("Predicted classes must equal the argmax of the aligned class scores.")

    overall = compute_overall_metrics(y_true, y_pred, CLASS_ORDER)
    per_class = compute_per_class_metrics(y_true, y_pred, CLASS_ORDER)
    raw, normalised = compute_confusion_matrices(y_true, y_pred, CLASS_ORDER)
    probability = compute_probability_metrics_encoded(y_index, probabilities)
    for name in CLASS_ORDER:
        per_class[name]["average_precision"] = probability["per_class"][name]["average_precision"]
        per_class[name]["roc_auc_ovr"] = probability["per_class"][name]["roc_auc_ovr"]
        per_class[name]["trapezoidal_pr_auc"] = probability["per_class"][name]["trapezoidal_pr_auc"]

    started = perf_counter()
    bootstrap = user_cluster_bootstrap(
        y_index,
        predicted_index,
        probabilities,
        parts.holdout_users.to_numpy(),
        n_resamples=analysis["bootstrap"]["n_resamples"],
        random_state=analysis["bootstrap"]["random_state"],
        confidence_level=analysis["bootstrap"]["confidence_level"],
    )
    bootstrap_seconds = perf_counter() - started
    bootstrap["settings"] = analysis["bootstrap"]

    holdout_values = {
        "macro_f1": overall["macro_f1"],
        "balanced_accuracy": overall["balanced_accuracy"],
        "macro_average_precision": probability["macro_average_precision"],
        "recall_small": per_class["small"]["recall"],
        "recall_large": per_class["large"]["recall"],
    }
    cv_comparison = []
    for key, display, _ in CV_COMPARISON_METRICS:
        reference = protocol["cv_reference"][key]
        value = holdout_values[key]
        ci = bootstrap["metrics"][key]
        cv_comparison.append(
            {
                "metric": key,
                "display_name": display,
                "cv_mean": reference["cv_mean"],
                "cv_std": reference["cv_std"],
                "holdout": value,
                "difference": value - reference["cv_mean"],
                "absolute_difference": abs(value - reference["cv_mean"]),
                "holdout_ci_lower": ci["ci_lower"],
                "holdout_ci_upper": ci["ci_upper"],
                "cv_mean_inside_holdout_ci": ci["ci_lower"] <= reference["cv_mean"] <= ci["ci_upper"],
                "within_cv_mean_plus_minus_2_std": abs(value - reference["cv_mean"]) <= 2 * reference["cv_std"],
            }
        )

    curves = {"precision_recall": {}}
    targets = one_hot(y_index)
    for index, name in enumerate(CLASS_ORDER):
        curves["precision_recall"][name] = {
            **precision_recall_on_grid(targets[:, index], probabilities[:, index], analysis["pr_curve_points"]),
            "average_precision": probability["per_class"][name]["average_precision"],
            "trapezoidal_pr_auc": probability["per_class"][name]["trapezoidal_pr_auc"],
            "prevalence": probability["per_class"][name]["prevalence"],
            "note": "Plot points are interpolated on a fixed recall grid; AP and trapezoidal PR-AUC use full predictions.",
        }

    subgroup_settings = analysis["subgroups"]
    definitions = define_subgroups(parts.development_X, subgroup_settings["top_n_categories"])
    subgroups = subgroup_analysis(
        parts.holdout_X,
        y_index,
        predicted_index,
        definitions,
        subgroup_settings["min_rows"],
        subgroup_settings["min_small"],
        subgroup_settings["min_large"],
    )

    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "phase": "final_model_evaluation",
        "status": "evaluated",
        "final_holdout_evaluated": True,
        "evaluated_at_utc": _utc_now(),
        "protocol_sha256": protocol["protocol_sha256"],
        "code_version": _code_version(),
        "model": protocol["model"],
        "features": list(GENERAL_FIT_FEATURES),
        "class_order": list(CLASS_ORDER),
        "probability_label_encoding": dict(CLASS_TO_INDEX),
        "partition": {
            "development_rows": int(len(parts.development_X)),
            "development_unique_users": int(parts.development_users.nunique()),
            "holdout_rows": int(len(parts.holdout_X)),
            "holdout_unique_users": int(parts.holdout_users.nunique()),
            "holdout_class_counts": {name: int((y_index == i).sum()) for i, name in enumerate(CLASS_ORDER)},
            "development_fingerprint_sha256": protocol["partition"]["development_fingerprint_sha256"],
            "holdout_fingerprint_sha256": _fingerprint(parts.holdout_X, parts.holdout_y, parts.holdout_users),
            "integrity_checks": dict(integrity_checks),
            "supporting_evidence": dict(supporting_evidence),
        },
        "holdout_history": protocol["holdout_history"],
        "library_versions": _library_versions(),
        "random_seeds": {
            "partition": protocol["partition"]["random_state"],
            "model": protocol["model"]["parameters"]["random_state"],
            "bootstrap": analysis["bootstrap"]["random_state"],
        },
        "metrics": {"overall": overall, "probability": probability, "per_class": per_class},
        "confusion_matrix": {"labels": list(CLASS_ORDER), "counts": raw.tolist(), "row_normalized": normalised.tolist()},
        "reference_dummy": dummy_reference(parts.development_X, parts.development_y, parts.holdout_X, parts.holdout_y),
        "cv_comparison": cv_comparison,
        "bootstrap": bootstrap,
        "error_analysis": error_analysis(raw),
        "reliability": {
            "note": "Uncalibrated model scores from a model trained with balanced sample weights; descriptive only.",
            "per_class": reliability_bins(y_index, probabilities, analysis["reliability"]["n_bins"]),
        },
        "curves": curves,
        "subgroups": {"settings": subgroup_settings, "groups": subgroups},
        "timing": {**{k: float(v) for k, v in timing.items()}, "bootstrap_seconds": float(bootstrap_seconds)},
    }


# ---------------------------------------------------------------------------
# One-shot runner and CLI
# ---------------------------------------------------------------------------


def run_final_evaluation(
    *,
    confirm: bool,
    references: Optional[Mapping[str, Any]] = None,
    raw_loader: Optional[Callable[[], pd.DataFrame]] = None,
    analysis: Mapping[str, Any] = DEFAULT_ANALYSIS,
    protocol_path: Path = PROTOCOL_PATH,
    summary_path: Path = SUMMARY_PATH,
    lock_path: Path = LOCK_PATH,
) -> Dict[str, Any]:
    """Execute the single, pre-registered holdout evaluation."""
    if confirm is not True:
        raise PermissionError("Final holdout evaluation requires explicit confirmation.")
    references = references if references is not None else load_persisted_references()
    if references.get("comparison_final_holdout_evaluated") is not False:
        raise FinalEvaluationError("Persisted model-comparison artifact does not record a sealed holdout.")
    stored_protocol = load_protocol(protocol_path)
    verify_protocol(stored_protocol, references, analysis)
    config = references["comparison_config"]
    spec = get_model_spec(XGB_MODEL_NAME, random_state=config["random_state"])
    verify_locked_configuration(spec, references)

    guard = EvaluationGuard(lock_path, summary_path)
    guard.preflight()
    guard.acquire()  # exclusive lock BEFORE any data is loaded
    try:
        if raw_loader is None:
            from src.dataset_audit import load_dataset

            raw_loader = load_dataset
        _log("Loading raw data and reconstructing the original partition...")
        raw_df = raw_loader()
        parts = partition_development_and_holdout(
            raw_df,
            ComparisonConfig(
                random_state=config["random_state"],
                holdout_n_splits=config["holdout_n_splits"],
                cv_n_splits=config["cv_n_splits"],
                min_category_frequency=config["min_category_frequency"],
            ),
        )
        guard.update("data_loaded", holdout_data_loaded=True)

        expected = stored_protocol["partition"]
        checks = verify_partitions(parts, expected)
        development = verify_development_partition(
            parts.development_X,
            parts.development_y,
            parts.development_users,
            parts.manifest,
            {
                "development_rows": expected["development_rows"],
                "development_unique_users": expected["development_unique_users"],
                "status": expected["manifest_status"],
                "final_holdout_evaluated": False,
            },
        )
        evidence = supporting_prevalence_evidence(
            parts.holdout_y, expected["supporting_evidence"]["historical_holdout_fit_share"]
        )
        guard.update("partitions_verified")
        _log(f"Partition verified: {len(parts.development_X)} development rows, {len(parts.holdout_X)} holdout rows.")
        if not evidence["consistent"]:
            _log("WARNING: historical fit-share evidence is not consistent (supporting evidence only).")

        fitted = fit_explained_model(spec, development.X, development.y, development, config["min_category_frequency"])
        guard.update("model_fitted")
        _log(f"Locked model fitted on development data in {fitted.fit_seconds:.1f} s.")

        assert_no_forbidden_features(parts.holdout_X, context="holdout")
        started = perf_counter()
        holdout_matrix = fitted.transform(parts.holdout_X)  # transform only; never refit
        probabilities = fitted.predict_proba_aligned(holdout_matrix)
        y_pred = np.asarray(CLASS_ORDER)[probabilities.argmax(axis=1)]
        predict_seconds = perf_counter() - started
        model_pred = np.asarray(fitted.model.predict(holdout_matrix)).astype(str)
        if not np.array_equal(model_pred, y_pred):
            raise ValueError("Model predictions disagree with argmax of aligned probabilities.")
        guard.update("holdout_predicted")

        summary = build_final_summary(
            stored_protocol,
            parts,
            y_pred,
            probabilities,
            checks,
            evidence,
            {
                "development_fit_seconds": fitted.fit_seconds,
                "holdout_predict_seconds": predict_seconds,
                "holdout_predict_ms_per_row": 1000 * predict_seconds / len(parts.holdout_X),
            },
        )
        guard.update("metrics_computed")
        publish_summary(summary, summary_path)
        guard.update("published", status="completed", summary_path=Path(summary_path).name)
        _log(f"Published {summary_path}. The lock remains as a permanent record.")
        return summary
    except BaseException as error:
        guard.fail(error)
        raise


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StyleFit AI one-shot final evaluation.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-protocol", action="store_true", help="Create the pre-registered protocol (no data access).")
    group.add_argument("--check", action="store_true", help="Verify protocol and locked configuration (no data access).")
    group.add_argument("--confirm-sealed-holdout-evaluation", action="store_true", help="Run the single holdout evaluation.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.write_protocol:
        protocol = write_evaluation_protocol()
        _log(f"Protocol ready: {PROTOCOL_PATH} sha256={protocol['protocol_sha256']}")
        return 0
    if args.check:
        references = load_persisted_references()
        digest = verify_protocol(load_protocol(), references)
        spec = get_model_spec(XGB_MODEL_NAME, random_state=references["comparison_config"]["random_state"])
        verify_locked_configuration(spec, references)
        _log(f"Protocol verified: sha256={digest}")
        _log("Locked XGBoost configuration matches persisted model-comparison artifacts.")
        _log(f"Summary present: {SUMMARY_PATH.exists()} | Lock present: {LOCK_PATH.exists()}")
        _log("No data was loaded.")
        return 0
    run_final_evaluation(confirm=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
