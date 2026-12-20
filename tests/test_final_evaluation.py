"""Tests for the one-shot final evaluation (synthetic data only; never the real holdout)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import auc, log_loss, precision_recall_curve, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

import src.final_evaluation as fe
from src.cleaning import GENERAL_FIT_FEATURES, clean_dataset, remove_exact_duplicates
from src.evaluation import CLASS_ORDER, align_probability_columns, compute_probability_metrics
from src.explainability import XGB_MODEL_NAME, _fingerprint, fit_explained_model, get_model_spec, verify_development_partition
from src.final_evaluation_schema import (
    CLASS_TO_INDEX,
    FinalEvaluationNotAvailable,
    assert_aggregate_only,
    load_final_summary,
    validate_final_summary,
)
from src.model_comparison import ComparisonConfig, partition_development_and_holdout, prepare_development_data
from src.preprocessing import select_general_fit_features
from src.splitting import unseen_user_split

pytest.importorskip("xgboost")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = ComparisonConfig(random_state=42, holdout_n_splits=5, cv_n_splits=3, min_category_frequency=100)
SMALL_ANALYSIS = {
    **fe.DEFAULT_ANALYSIS,
    "bootstrap": {**fe.DEFAULT_ANALYSIS["bootstrap"], "n_resamples": 25},
    "subgroups": {**fe.DEFAULT_ANALYSIS["subgroups"], "min_rows": 40, "min_small": 5, "min_large": 5},
}


# ---------------------------------------------------------------------------
# Synthetic raw data in the original Rent the Runway record format
# ---------------------------------------------------------------------------


def synthetic_raw(n_users: int = 220, rows_per_user: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_users * rows_per_user
    weight = rng.normal(140, 20, n).round()
    signal = (weight - 140) / 20 + rng.normal(0, 0.9, n)
    fit = np.where(signal < -0.75, "small", np.where(signal > 0.75, "large", "fit"))
    height_inches = rng.integers(60, 72, n)
    return pd.DataFrame(
        {
            "fit": fit,
            "user_id": np.repeat([str(100000 + u) for u in range(n_users)], rows_per_user),
            "bust size": rng.choice(["32b", "34c", "36d", "34dd/e", None], n),
            "item_id": rng.integers(1000, 1100, n).astype(str),
            "weight": [f"{int(w)}lbs" if rng.random() > 0.15 else None for w in weight],
            "rating": rng.choice(["8", "10"], n),
            "rented for": rng.choice(["party", "wedding", "work", "party: cocktail"], n),
            "review_text": "synthetic",
            "body type": rng.choice(["hourglass", "athletic", "petite", None], n),
            "review_summary": "synthetic",
            "category": rng.choice(["dress", "gown", "sheath", "romper"], n),
            "height": [f"{h // 12}' {h % 12}\"" for h in height_inches],
            "size": rng.choice([4, 8, 12, 16], n),
            "age": rng.integers(20, 60, n).astype(str),
            "review_date": "April 20, 2016",
        }
    )


@pytest.fixture(scope="module")
def raw():
    return synthetic_raw()


@pytest.fixture(scope="module")
def parts(raw):
    return partition_development_and_holdout(raw, CONFIG)


def synthetic_references(parts) -> dict:
    spec = get_model_spec(XGB_MODEL_NAME)
    return {
        "comparison_config": {"random_state": 42, "holdout_n_splits": 5, "cv_n_splits": 3, "min_category_frequency": 100},
        "persisted_model": {
            "name": spec.name,
            "parameters": dict(spec.parameters),
            "size_strategy": spec.size_strategy,
            "scale_numeric": spec.scale_numeric,
            "balanced_sample_weight": spec.balanced_sample_weight,
        },
        "comparison_final_holdout_evaluated": False,
        "expected_partition": {
            "development_rows": len(parts.development_X),
            "development_unique_users": int(parts.development_users.nunique()),
            "holdout_rows": len(parts.holdout_X),
            "holdout_unique_users": int(parts.holdout_users.nunique()),
            "total_rows": len(parts.all_index),
            "manifest_status": "sealed_not_evaluated",
            "development_fingerprint_sha256": _fingerprint(parts.development_X, parts.development_y, parts.development_users),
        },
        "historical_holdout_fit_share": round(float((parts.holdout_y == "fit").mean()), 6),
        "cv_reference": {key: {"cv_mean": 0.4, "cv_std": 0.01, "cv_column": f"{col}_mean"} for key, _, col in fe.CV_COMPARISON_METRICS},
        "leading_candidate": XGB_MODEL_NAME,
    }


def evaluation_paths(tmp_path):
    return {
        "protocol_path": tmp_path / "protocol.json",
        "summary_path": tmp_path / "summary.json",
        "lock_path": tmp_path / "evaluation.lock",
    }


# ---------------------------------------------------------------------------
# D3 refactor regression
# ---------------------------------------------------------------------------


def test_prepare_development_data_unchanged_by_refactor(raw):
    X, y, users, manifest = prepare_development_data(raw, CONFIG)
    # Independent re-implementation of the original (pre-refactor) algorithm.
    cleaned = remove_exact_duplicates(clean_dataset(raw))
    frame = select_general_fit_features(cleaned)
    frame["fit"] = cleaned["fit"]
    frame["user_id"] = cleaned["user_id"]
    X_ref, _, y_ref, y_hold, users_ref, users_hold = unseen_user_split(frame, "user_id", "fit", 5, 42)
    pd.testing.assert_frame_equal(X, X_ref[GENERAL_FIT_FEATURES])
    pd.testing.assert_series_equal(y, y_ref)
    pd.testing.assert_series_equal(users, users_ref)
    assert manifest["status"] == "sealed_not_evaluated"
    assert manifest["rows"] == len(y_hold) and manifest["unique_users"] == users_hold.nunique()


def test_partition_helper_is_disjoint_and_complete(parts):
    assert set(parts.development_users).isdisjoint(set(parts.holdout_users))
    assert parts.development_X.index.intersection(parts.holdout_X.index).empty
    assert len(parts.development_X) + len(parts.holdout_X) == len(parts.all_index)
    assert list(parts.holdout_X.columns) == GENERAL_FIT_FEATURES


# ---------------------------------------------------------------------------
# Partition verification
# ---------------------------------------------------------------------------


def test_verify_partitions_passes_for_original_split(parts):
    checks = fe.verify_partitions(parts, synthetic_references(parts)["expected_partition"])
    assert all(checks.values())


@pytest.mark.parametrize(
    "field, value",
    [("development_fingerprint_sha256", "0" * 64), ("holdout_rows", 1), ("development_unique_users", 1), ("total_rows", 5)],
)
def test_verify_partitions_rejects_mismatches(parts, field, value):
    expected = {**synthetic_references(parts)["expected_partition"], field: value}
    with pytest.raises(fe.PartitionIntegrityError):
        fe.verify_partitions(parts, expected)


def test_verify_partitions_rejects_user_overlap(parts):
    holdout_users = parts.holdout_users.copy()
    holdout_users.iloc[0] = parts.development_users.iloc[0]
    tampered = fe.PartitionedData(**{**parts.__dict__, "holdout_users": holdout_users})
    expected = {**synthetic_references(parts)["expected_partition"], "holdout_unique_users": holdout_users.nunique()}
    with pytest.raises(fe.PartitionIntegrityError, match="zero_user_overlap"):
        fe.verify_partitions(tampered, expected)


@pytest.mark.parametrize("column", ["rating", "review_text", "user_id", "item_id", "review_date"])
def test_verify_partitions_rejects_forbidden_columns(parts, column):
    holdout_X = parts.holdout_X.assign(**{column: 1})
    tampered = fe.PartitionedData(**{**parts.__dict__, "holdout_X": holdout_X})
    with pytest.raises(ValueError):
        fe.verify_partitions(tampered, synthetic_references(parts)["expected_partition"])


def test_supporting_evidence_uses_rounding_not_exact_equality():
    y = pd.Series(["fit"] * 737751 + ["small"] * 262249)
    evidence = fe.supporting_prevalence_evidence(y, 0.737751)
    assert evidence["consistent"] is True
    assert fe.supporting_prevalence_evidence(pd.Series(["fit", "fit", "small"]), 0.737751)["consistent"] is False


# ---------------------------------------------------------------------------
# Probability metrics with explicit small=0, fit=1, large=2 encoding
# ---------------------------------------------------------------------------

Y_FIXTURE = np.array([0, 1, 0, 2])  # small, fit, small, large
P_FIXTURE = np.array(
    [
        [0.90, 0.05, 0.05],
        [0.80, 0.10, 0.10],
        [0.70, 0.20, 0.10],
        [0.10, 0.30, 0.60],
    ]
)


def test_label_encoding_is_explicit_business_order():
    assert CLASS_TO_INDEX == {"small": 0, "fit": 1, "large": 2}
    assert fe.encode_labels(["large", "small", "fit"]).tolist() == [2, 0, 1]
    with pytest.raises(ValueError):
        fe.encode_labels(["medium"])


def test_log_loss_and_brier_match_hand_computation():
    expected_log_loss = -np.mean(np.log([0.90, 0.10, 0.70, 0.60]))
    assert fe.multiclass_log_loss(Y_FIXTURE, P_FIXTURE) == pytest.approx(expected_log_loss)
    assert fe.multiclass_log_loss(Y_FIXTURE, P_FIXTURE) == pytest.approx(log_loss(Y_FIXTURE, P_FIXTURE, labels=[0, 1, 2]))
    # (0.015 + 1.46 + 0.14 + 0.26) / 4
    assert fe.multiclass_brier_score(Y_FIXTURE, P_FIXTURE) == pytest.approx(0.46875)


def test_ap_roc_and_trapezoid_match_hand_computation():
    metrics = fe.compute_probability_metrics_encoded(Y_FIXTURE, P_FIXTURE)
    small = metrics["per_class"]["small"]
    # small scores [0.9, 0.8, 0.7, 0.1], positives at 0.9 and 0.7
    assert small["average_precision"] == pytest.approx(0.5 * 1.0 + 0.5 * (2 / 3))
    assert small["roc_auc_ovr"] == pytest.approx(0.75)
    precision, recall, _ = precision_recall_curve([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
    assert small["trapezoidal_pr_auc"] == pytest.approx(auc(recall, precision))
    assert small["trapezoidal_pr_auc"] != pytest.approx(small["average_precision"])
    assert small["brier_ovr"] == pytest.approx(np.mean((np.array([0.9, 0.8, 0.7, 0.1]) - [1, 0, 1, 0]) ** 2))


def test_probability_metrics_fail_if_columns_are_permuted():
    correct = fe.compute_probability_metrics_encoded(Y_FIXTURE, P_FIXTURE)
    permuted = fe.compute_probability_metrics_encoded(Y_FIXTURE, P_FIXTURE[:, [1, 0, 2]])
    assert correct["log_loss"] == pytest.approx(-np.mean(np.log([0.90, 0.10, 0.70, 0.60])))
    assert permuted["log_loss"] != pytest.approx(correct["log_loss"])
    assert permuted["per_class"]["small"]["average_precision"] != pytest.approx(correct["per_class"]["small"]["average_precision"])


def test_macro_metrics_agree_with_sklearn_and_existing_utility():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 3, 300)
    P = rng.dirichlet([1, 1, 1], 300)
    metrics = fe.compute_probability_metrics_encoded(y, P)
    assert metrics["macro_roc_auc_ovr"] == pytest.approx(roc_auc_score(y, P, multi_class="ovr", average="macro", labels=[0, 1, 2]))
    existing = compute_probability_metrics(np.asarray(CLASS_ORDER)[y], P, CLASS_ORDER)
    assert metrics["macro_average_precision"] == pytest.approx(existing["macro_pr_auc"])


def test_probability_alignment_from_alphabetical_estimator_classes():
    raw = P_FIXTURE[:, [1, 2, 0]]  # estimator order: fit, large, small
    aligned = align_probability_columns(raw, ["fit", "large", "small"], CLASS_ORDER)
    assert np.allclose(aligned, P_FIXTURE)


def test_probability_matrix_validation():
    with pytest.raises(ValueError):
        fe.validate_probability_matrix(P_FIXTURE[:, :2], 4)
    with pytest.raises(ValueError):
        fe.validate_probability_matrix(P_FIXTURE * 2, 4)


def test_reliability_bins_hand_computed():
    y = np.array([0, 0, 1, 1])
    P = np.array([[0.05, 0.9, 0.05], [0.95, 0.03, 0.02], [0.05, 0.9, 0.05], [0.15, 0.8, 0.05]])
    bins = fe.reliability_bins(y, P, n_bins=10)["small"]["bins"]
    assert [b["count"] for b in bins] == [2, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    assert bins[0]["observed_frequency"] == pytest.approx(0.5)  # scores 0.05 (small) and 0.05 (fit)
    assert bins[9]["observed_frequency"] == pytest.approx(1.0)
    # ECE = 2/4*|0.5-0.05| + 1/4*|0-0.15| + 1/4*|1-0.95|
    assert fe.reliability_bins(y, P, 10)["small"]["expected_calibration_error"] == pytest.approx(0.225 + 0.0375 + 0.0125)


def test_pr_grid_is_monotone_and_separate_from_ap():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    scores = np.clip(y * 0.2 + rng.random(500) * 0.8, 0, 1)
    grid = fe.precision_recall_on_grid(y, scores, 101)
    assert len(grid["recall"]) == 101 and len(grid["precision"]) == 101
    assert all(a >= b - 1e-12 for a, b in zip(grid["precision"], grid["precision"][1:]))


# ---------------------------------------------------------------------------
# Confusion integrity, bootstrap and error analysis
# ---------------------------------------------------------------------------


def test_weighted_metrics_equal_explicit_replication():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 3, 120)
    pred = rng.integers(0, 3, 120)
    P = rng.dirichlet([1, 1, 1], 120)
    weights = rng.integers(0, 4, 120)
    weighted = fe.weighted_point_metrics(y, pred, P, weights)
    repeat = np.repeat(np.arange(120), weights)
    replicated = fe.weighted_point_metrics(y[repeat], pred[repeat], P[repeat])
    for key in fe.BOOTSTRAP_METRICS:
        assert weighted[key] == pytest.approx(replicated[key])


def test_point_metrics_match_shared_evaluation_utilities():
    from src.evaluation import compute_overall_metrics

    rng = np.random.default_rng(8)
    y = rng.integers(0, 3, 200)
    pred = rng.integers(0, 3, 200)
    ours = fe.weighted_point_metrics(y, pred, rng.dirichlet([1, 1, 1], 200))
    shared = compute_overall_metrics(np.asarray(CLASS_ORDER)[y], np.asarray(CLASS_ORDER)[pred], CLASS_ORDER)
    assert ours["macro_f1"] == pytest.approx(shared["macro_f1"])
    assert ours["balanced_accuracy"] == pytest.approx(shared["balanced_accuracy"])


def test_bootstrap_resamples_whole_users_with_multiplicity():
    codes = np.array([0, 0, 0, 1, 2, 2])
    weights = fe.bootstrap_row_weights(codes, 3, np.random.default_rng(0))
    assert weights[0] == weights[1] == weights[2] and weights[4] == weights[5]
    rng = np.random.default_rng(0)
    draws = np.bincount(rng.integers(0, 3, 3), minlength=3)
    assert weights.sum() == draws[0] * 3 + draws[1] * 1 + draws[2] * 2


def test_bootstrap_is_deterministic_and_uses_fixed_predictions():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, 300)
    pred = np.where(rng.random(300) < 0.6, y, rng.integers(0, 3, 300))
    P = rng.dirichlet([1, 1, 1], 300)
    users = np.repeat(np.arange(100), 3)
    first = fe.user_cluster_bootstrap(y, pred, P, users, n_resamples=50, random_state=42)
    second = fe.user_cluster_bootstrap(y, pred, P, users, n_resamples=50, random_state=42)
    assert first == second
    assert first["n_users"] == 100
    for values in first["metrics"].values():
        assert values["ci_lower"] <= values["ci_upper"]


def test_error_analysis_and_confusion_integrity():
    counts = [[50, 30, 20], [40, 400, 60], [10, 25, 65]]
    analysis = fe.error_analysis(counts)
    assert len(analysis["cells"]) == 6
    cell = {(c["actual"], c["predicted"]): c for c in analysis["cells"]}
    assert cell[("small", "fit")]["share_of_actual_class"] == pytest.approx(0.3)
    assert cell[("small", "large")]["error_type"] == "opposite_direction"
    assert analysis["when_predicted"]["small"]["share_correct_when_predicted"] == pytest.approx(50 / 100)
    assert analysis["opposite_direction_error_rate"] == pytest.approx(30 / 700)


def test_subgroup_thresholds_label_insufficient_groups(parts):
    definitions = fe.define_subgroups(parts.development_X, top_n_categories=2)
    y_index = fe.encode_labels(parts.holdout_y)
    rows = fe.subgroup_analysis(parts.holdout_X, y_index, y_index, definitions, min_rows=10_000, min_small=1, min_large=1)
    assert all(not row["sufficient"] and "n < 10000" in row["insufficient_reason"] for row in rows)
    assert all("macro_f1" not in row for row in rows)
    rows = fe.subgroup_analysis(parts.holdout_X, y_index, y_index, definitions, min_rows=1, min_small=0, min_large=0)
    assert any(row["sufficient"] and row["macro_f1"] == pytest.approx(1.0) for row in rows)


def test_dummy_majority_comes_from_development_labels():
    X_dev = pd.DataFrame({"a": range(5)})
    reference = fe.dummy_reference(
        X_dev, pd.Series(["small"] * 3 + ["fit"] * 2), pd.DataFrame({"a": range(4)}), pd.Series(["fit", "fit", "fit", "small"])
    )
    assert reference["majority_class_from_development"] == "small"
    assert reference["per_class"]["small"]["recall"] == 1.0


# ---------------------------------------------------------------------------
# Locked configuration, protocol and training isolation
# ---------------------------------------------------------------------------


def test_locked_configuration_matches_persisted_artifacts():
    references = fe.load_persisted_references()
    fe.verify_locked_configuration(get_model_spec(XGB_MODEL_NAME), references)
    assert references["persisted_model"]["parameters"]["n_estimators"] == 250


def test_locked_configuration_drift_is_rejected(parts):
    references = synthetic_references(parts)
    references["persisted_model"]["parameters"] = {**references["persisted_model"]["parameters"], "max_depth": 7}
    with pytest.raises(fe.ProtocolMismatchError):
        fe.verify_locked_configuration(get_model_spec(XGB_MODEL_NAME), references)


def test_protocol_hash_is_deterministic_and_detects_changes(parts, tmp_path):
    references = synthetic_references(parts)
    protocol = fe.write_evaluation_protocol(tmp_path / "p.json", references, SMALL_ANALYSIS)
    assert fe.verify_protocol(protocol, references, SMALL_ANALYSIS) == protocol["protocol_sha256"]
    with pytest.raises(fe.ProtocolMismatchError):
        fe.verify_protocol(protocol, references, fe.DEFAULT_ANALYSIS)
    tampered = {**protocol, "features": GENERAL_FIT_FEATURES[:-1]}
    with pytest.raises(fe.ProtocolMismatchError):
        fe.verify_protocol(tampered, references, SMALL_ANALYSIS)
    with pytest.raises(fe.ProtocolMismatchError):
        fe.write_evaluation_protocol(tmp_path / "p.json", references, fe.DEFAULT_ANALYSIS)


def test_sample_weights_come_from_development_labels_only(parts):
    reference = synthetic_references(parts)["expected_partition"]
    development = verify_development_partition(
        parts.development_X, parts.development_y, parts.development_users, parts.manifest,
        {**reference, "status": "sealed_not_evaluated", "final_holdout_evaluated": False},
    )
    recorded = {}

    class SpyModel:
        classes_ = np.asarray(CLASS_ORDER)

        def fit(self, X, y, sample_weight=None):
            recorded.update(n_rows=X.shape[0], y=np.asarray(y), sample_weight=sample_weight)
            return self

    spec = get_model_spec(XGB_MODEL_NAME)
    spy_spec = type(spec)(**{**spec.__dict__, "factory": SpyModel})
    fit_explained_model(spy_spec, development.X, development.y, development)
    assert recorded["n_rows"] == len(parts.development_X)
    assert np.allclose(recorded["sample_weight"], compute_sample_weight("balanced", parts.development_y))


# ---------------------------------------------------------------------------
# Execution guard and end-to-end synthetic run
# ---------------------------------------------------------------------------


def test_runner_requires_explicit_confirmation(tmp_path):
    def loader():
        raise AssertionError("data must not be loaded")

    with pytest.raises(PermissionError):
        fe.run_final_evaluation(confirm=False, raw_loader=loader, **evaluation_paths(tmp_path))


def test_guard_lock_is_exclusive(tmp_path):
    first = fe.EvaluationGuard(tmp_path / "x.lock", tmp_path / "s.json")
    first.acquire()
    second = fe.EvaluationGuard(tmp_path / "x.lock", tmp_path / "s.json")
    with pytest.raises(fe.AlreadyEvaluatedError):
        second.acquire()
    with pytest.raises(fe.AlreadyEvaluatedError):
        second.preflight()


def test_cli_requires_an_explicit_mode():
    with pytest.raises(SystemExit):
        fe.parse_args([])


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory, raw, parts):
    tmp_path = tmp_path_factory.mktemp("final_eval")
    references = synthetic_references(parts)
    paths = evaluation_paths(tmp_path)
    fe.write_evaluation_protocol(paths["protocol_path"], references, SMALL_ANALYSIS)
    holdout_index = set(parts.holdout_X.index)
    calls = {"fit_index": None}
    real_fit = fe.fit_explained_model

    def guarded_fit(spec, X_train, y_train, partition, min_category_frequency=100):
        calls["fit_index"] = X_train.index
        assert holdout_index.isdisjoint(X_train.index), "holdout rows reached training"
        fitted = real_fit(spec, X_train, y_train, partition, min_category_frequency)

        def refuse(*args, **kwargs):
            raise AssertionError("pipeline must not be refitted on holdout data")

        fitted.preprocessor.fit = refuse
        fitted.preprocessor.fit_transform = refuse
        fitted.model.fit = refuse
        return fitted

    original = fe.fit_explained_model
    fe.fit_explained_model = guarded_fit
    try:
        summary = fe.run_final_evaluation(
            confirm=True, references=references, raw_loader=lambda: raw, analysis=SMALL_ANALYSIS, **paths
        )
    finally:
        fe.fit_explained_model = original
    return {"summary": summary, "paths": paths, "references": references, "calls": calls}


def test_end_to_end_synthetic_run_publishes_valid_summary(synthetic_run, parts):
    summary = synthetic_run["summary"]
    validate_final_summary(summary)
    assert synthetic_run["calls"]["fit_index"].equals(parts.development_X.index)
    loaded = load_final_summary(synthetic_run["paths"]["summary_path"])
    assert loaded["protocol_sha256"] == summary["protocol_sha256"]
    assert loaded["partition"]["holdout_rows"] == len(parts.holdout_X)
    assert sum(map(sum, loaded["confusion_matrix"]["counts"])) == len(parts.holdout_X)
    assert loaded["reference_dummy"]["majority_class_from_development"] == "fit"
    lock = json.loads(synthetic_run["paths"]["lock_path"].read_text())
    assert lock["status"] == "completed" and lock["stage"] == "published" and lock["holdout_data_loaded"] is True


def test_summary_contains_no_identifiers_or_row_level_data(synthetic_run):
    text = synthetic_run["paths"]["summary_path"].read_text()
    assert '"user_id"' not in text and '"item_id"' not in text
    assert_aggregate_only(json.loads(text))


def test_second_run_is_refused_before_loading_data(synthetic_run):
    def loader():
        raise AssertionError("data must not be loaded")

    with pytest.raises(fe.AlreadyEvaluatedError):
        fe.run_final_evaluation(
            confirm=True, references=synthetic_run["references"], raw_loader=loader, analysis=SMALL_ANALYSIS,
            **synthetic_run["paths"],
        )


def test_interrupted_run_leaves_failed_lock_and_is_not_retried(tmp_path, parts):
    references = synthetic_references(parts)
    paths = evaluation_paths(tmp_path)
    fe.write_evaluation_protocol(paths["protocol_path"], references, SMALL_ANALYSIS)

    def failing_loader():
        raise OSError("simulated interruption")

    with pytest.raises(OSError):
        fe.run_final_evaluation(confirm=True, references=references, raw_loader=failing_loader, analysis=SMALL_ANALYSIS, **paths)
    lock = json.loads(paths["lock_path"].read_text())
    assert lock["status"] == "failed" and lock["holdout_data_loaded"] is False
    assert lock["failed_after_stage"] == "lock_acquired"
    assert not paths["summary_path"].exists()
    with pytest.raises(fe.AlreadyEvaluatedError):
        fe.run_final_evaluation(confirm=True, references=references, raw_loader=failing_loader, analysis=SMALL_ANALYSIS, **paths)


def test_publish_is_exclusive_and_validates(synthetic_run, tmp_path):
    summary = synthetic_run["summary"]
    target = tmp_path / "published.json"
    fe.publish_summary(summary, target)
    with pytest.raises(fe.AlreadyEvaluatedError):
        fe.publish_summary(summary, target)
    broken = json.loads(json.dumps(summary))
    broken["confusion_matrix"]["counts"][0][0] += 1
    with pytest.raises(ValueError):
        fe.publish_summary(broken, tmp_path / "other.json")
    assert not (tmp_path / "other.json").exists()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s["metrics"].update(user_id="x"),
        lambda s: s["curves"]["precision_recall"]["small"].update(recall=[0.0] * 500),
        lambda s: s["partition"]["integrity_checks"].update(zero_user_overlap=False),
        lambda s: s.update(final_holdout_evaluated=False),
        lambda s: s.update(class_order=["fit", "large", "small"]),
    ],
)
def test_summary_schema_rejects_invalid_artifacts(synthetic_run, mutate):
    broken = json.loads(json.dumps(synthetic_run["summary"]))
    mutate(broken)
    with pytest.raises(ValueError):
        validate_final_summary(broken)


# ---------------------------------------------------------------------------
# Reporting isolation
# ---------------------------------------------------------------------------


def test_reporting_loader_requires_published_summary(tmp_path):
    with pytest.raises(FinalEvaluationNotAvailable):
        load_final_summary(tmp_path / "missing.json")
    assert load_final_summary(tmp_path / "missing.json", required=False) is None


def test_reporting_modules_do_not_import_the_runner():
    code = (
        "import sys; import src.final_evaluation_schema, src.final_evaluation_visualization; "
        "assert 'src.final_evaluation' not in sys.modules; assert 'xgboost' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, check=True)


def test_notebook_06_is_reporting_only():
    notebook = json.loads((PROJECT_ROOT / "notebooks" / "06_final_model_evaluation.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    for forbidden in ("run_final_evaluation", "src.final_evaluation import", "import src.final_evaluation\n", ".fit(", "load_dataset", "partition_development_and_holdout"):
        assert forbidden not in code
    assert "load_final_summary" in code


def test_figures_render_from_summary_only(synthetic_run, tmp_path):
    from src.final_evaluation_visualization import save_all_figures

    paths = save_all_figures(synthetic_run["summary"], tmp_path / "figures")
    assert len(paths) == 6 and all(p.exists() and p.stat().st_size > 0 for p in paths)
