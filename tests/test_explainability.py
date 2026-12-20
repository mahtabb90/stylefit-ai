"""Tests for the development-only explainability layer."""

import numpy as np
import pandas as pd
import pytest

from src.cleaning import GENERAL_FIT_FEATURES
from src.evaluation import CLASS_ORDER
from src.explainability import (
    GROUP_KEYS,
    RF_MODEL_NAME,
    XGB_MODEL_NAME,
    FeatureGroupMap,
    assert_development_subset,
    build_explanation_payload,
    build_feature_group_map,
    class_alignment_indices,
    explain_rows,
    fit_explained_model,
    get_model_spec,
    global_importance,
    group_shap_values,
    grouped_permutation_importance,
    save_explainability_summary,
    select_local_examples,
    stratified_development_sample,
    to_canonical_shap,
    validate_explanation_payload,
    verify_development_partition,
    xgboost_native_contributions,
)
from src.preprocessing import build_preprocessor

pytest.importorskip("shap")
pytest.importorskip("xgboost")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _synthetic_frame(n_rows: int, seed: int, index_offset: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "parsed_height_inches": rng.normal(66, 3, n_rows).round(),
            "parsed_weight_lbs": rng.normal(140, 20, n_rows).round(),
            "bust_band_size": rng.choice([32.0, 34.0, 36.0, np.nan], n_rows),
            "bust_cup_size": rng.choice(["b", "c", "dd/e"], n_rows),
            "body_type": rng.choice(["athletic", "straight & narrow", "petite"], n_rows),
            "age": rng.normal(34, 7, n_rows).round(),
            "size": rng.choice([4, 8, 12, 99], n_rows, p=[0.32, 0.32, 0.32, 0.04]),
            "category": rng.choice(["dress", "gown", "sheath"], n_rows),
            "rented_for": rng.choice(["party", "wedding", "work"], n_rows),
        },
        index=pd.RangeIndex(index_offset, index_offset + n_rows),
    )
    # Mild signal so models are not degenerate.
    signal = (X["parsed_weight_lbs"] - 140) / 20 + rng.normal(0, 0.8, n_rows)
    y = pd.Series(
        np.where(signal < -0.6, "small", np.where(signal > 0.6, "large", "fit")),
        index=X.index,
        name="fit",
    )
    return X, y


@pytest.fixture(scope="module")
def partition():
    X, y = _synthetic_frame(360, seed=7)
    groups = pd.Series([f"user_{i // 3}" for i in range(len(X))], index=X.index, name="user_id")
    reference = {
        "development_rows": len(X),
        "development_unique_users": int(groups.nunique()),
        "status": "sealed_not_evaluated",
        "final_holdout_evaluated": False,
    }
    manifest = {
        "status": "sealed_not_evaluated",
        "selection_role": "none",
        "development_rows": len(X),
        "development_unique_users": int(groups.nunique()),
    }
    return verify_development_partition(X, y, groups, manifest, reference)


@pytest.fixture(scope="module")
def fitted_models(partition):
    return {
        name: fit_explained_model(
            get_model_spec(name), partition.X, partition.y, partition, min_category_frequency=20
        )
        for name in (RF_MODEL_NAME, XGB_MODEL_NAME)
    }


# ---------------------------------------------------------------------------
# Guard A: full development partition
# ---------------------------------------------------------------------------


def _guard_inputs(partition):
    reference = {
        "development_rows": len(partition.X),
        "development_unique_users": int(partition.groups.nunique()),
        "status": "sealed_not_evaluated",
        "final_holdout_evaluated": False,
    }
    manifest = {**reference, "selection_role": "none"}
    manifest.pop("final_holdout_evaluated")
    return reference, manifest


def test_full_guard_verifies_signature(partition):
    provenance = partition.provenance()
    assert provenance["final_holdout_evaluated"] is False
    assert provenance["data_scope"] == "development_only"
    assert len(provenance["development_fingerprint_sha256"]) == 64


@pytest.mark.parametrize(
    "reference_change, manifest_change",
    [
        ({"development_rows": 999}, {}),
        ({"development_unique_users": 1}, {}),
        ({"status": "evaluated"}, {}),
        ({"final_holdout_evaluated": True}, {}),
        ({}, {"status": "evaluated"}),
        ({}, {"selection_role": "model_selection"}),
        ({}, {"development_rows": 1}),
    ],
)
def test_full_guard_rejects_mismatched_manifest(partition, reference_change, manifest_change):
    reference, manifest = _guard_inputs(partition)
    reference.update(reference_change)
    manifest.update(manifest_change)
    with pytest.raises((RuntimeError, ValueError)):
        verify_development_partition(
            partition.X, partition.y, partition.groups, manifest, reference
        )


def test_full_guard_rejects_dropped_rows(partition):
    reference, manifest = _guard_inputs(partition)
    with pytest.raises(RuntimeError):
        verify_development_partition(
            partition.X.iloc[:-3], partition.y.iloc[:-3], partition.groups.iloc[:-3],
            manifest, reference,
        )


@pytest.mark.parametrize("column", ["rating", "review_text", "user_id", "item_id", "review_date"])
def test_full_guard_rejects_forbidden_columns(partition, column):
    reference, manifest = _guard_inputs(partition)
    X = partition.X.copy()
    X[column] = 1
    with pytest.raises(ValueError):
        verify_development_partition(X, partition.y, partition.groups, manifest, reference)


# ---------------------------------------------------------------------------
# Guard B: development subsets
# ---------------------------------------------------------------------------


def test_subset_guard_allows_legitimate_subsets(partition):
    assert_development_subset(partition.X.iloc[::7], partition)
    assert_development_subset(partition.X.iloc[[5]], partition)


def test_subset_guard_rejects_foreign_rows(partition):
    foreign, _ = _synthetic_frame(10, seed=99, index_offset=10_000)
    with pytest.raises(ValueError, match="do not originate"):
        assert_development_subset(foreign, partition)


def test_subset_guard_rejects_tampered_values(partition):
    tampered = partition.X.iloc[:5].copy()
    tampered.iloc[0, tampered.columns.get_loc("parsed_weight_lbs")] += 1
    with pytest.raises(ValueError, match="differ"):
        assert_development_subset(tampered, partition)


def test_subset_guard_rejects_relabelled_rows(partition):
    relabelled = partition.X.iloc[:5].copy()
    relabelled.index = partition.X.index[10:15]
    with pytest.raises(ValueError):
        assert_development_subset(relabelled, partition)


def test_subset_guard_rejects_scope_violations(partition):
    with pytest.raises(ValueError):
        assert_development_subset(partition.X.iloc[:5].assign(user_id="u1"), partition)
    with pytest.raises(ValueError):
        assert_development_subset(partition.X.iloc[:5, :-1], partition)
    with pytest.raises(ValueError):
        assert_development_subset(partition.X.iloc[:0], partition)


def test_explain_and_fit_refuse_foreign_rows(partition, fitted_models):
    foreign, foreign_y = _synthetic_frame(30, seed=5, index_offset=50_000)
    with pytest.raises(ValueError):
        explain_rows(fitted_models[RF_MODEL_NAME], foreign, partition)
    with pytest.raises(ValueError):
        fit_explained_model(get_model_spec(RF_MODEL_NAME), foreign, foreign_y, partition)


def test_partition_rows_rejects_unknown_labels(partition):
    with pytest.raises(ValueError):
        partition.rows([10_000_000])


# ---------------------------------------------------------------------------
# Feature-group mapping
# ---------------------------------------------------------------------------


def test_feature_map_covers_every_column_once(partition):
    preprocessor = build_preprocessor(
        scale_numeric=False, size_strategy="categorical", min_frequency=20, sparse_output=True
    )
    transformed = preprocessor.fit_transform(partition.X)
    feature_map = build_feature_group_map(preprocessor)
    assert feature_map.n_features == transformed.shape[1]
    assert set(feature_map.source_columns) == set(GENERAL_FIT_FEATURES)
    assert feature_map.membership_matrix().sum(axis=1).tolist() == [1.0] * feature_map.n_features
    frame = feature_map.to_frame().set_index("encoded_feature")
    # Prefix-collision safety: size_* belongs to size, bust_cup_size_* to bust cup.
    assert frame.loc["cat__size_8", "business_group"] == "selected_size"
    assert frame.loc["cat__bust_cup_size_b", "business_group"] == "bust_cup"
    # Infrequent bucket and missing token stay in their parent group.
    assert frame.loc["cat__size_infrequent_sklearn", "business_group"] == "selected_size"
    assert frame.loc["cat__body_type_straight & narrow", "business_group"] == "body_type"
    assert frame.loc["num__parsed_height_inches", "business_group"] == "height"


def test_feature_map_rejects_unapproved_sources():
    with pytest.raises(ValueError):
        FeatureGroupMap(encoded_names=("num__rating",), source_columns=("rating",))


def test_feature_map_requires_fitted_preprocessor():
    with pytest.raises(ValueError):
        build_feature_group_map(build_preprocessor(scale_numeric=False, size_strategy="categorical"))


# ---------------------------------------------------------------------------
# Shapes, class order and aggregation
# ---------------------------------------------------------------------------


def test_canonical_shap_accepts_known_layouts():
    rng = np.random.default_rng(0)
    cube = rng.normal(size=(4, 5, 3))
    assert np.array_equal(to_canonical_shap(cube, 4, 5), cube)
    as_list = [cube[:, :, c] for c in range(3)]
    assert np.array_equal(to_canonical_shap(as_list, 4, 5), cube)

    class FakeExplanation:
        values = cube

    assert np.array_equal(to_canonical_shap(FakeExplanation(), 4, 5), cube)


@pytest.mark.parametrize(
    "bad",
    [np.zeros((4, 3, 5)), np.zeros((4, 5)), np.zeros((4, 5, 2)), [np.zeros((4, 5))] * 2],
)
def test_canonical_shap_rejects_unexpected_shapes(bad):
    with pytest.raises(ValueError):
        to_canonical_shap(bad, 4, 5)


def test_class_alignment_reorders_and_validates():
    assert class_alignment_indices(["fit", "large", "small"]) == [2, 0, 1]
    assert class_alignment_indices(CLASS_ORDER) == [0, 1, 2]
    with pytest.raises(ValueError):
        class_alignment_indices(["fit", "large"])
    with pytest.raises(ValueError):
        class_alignment_indices(["fit", "fit", "small"])


def test_xgboost_native_contributions_enforces_strict_shape():
    class FakeBooster:
        def __init__(self, contrib_shape):
            self.contrib_shape = contrib_shape

        def predict(self, dmatrix, pred_contribs=False, output_margin=False, strict_shape=False):
            assert strict_shape is True
            return np.zeros(self.contrib_shape) if pred_contribs else np.zeros((4, 3))

    values, bias, margin = xgboost_native_contributions(FakeBooster((4, 3, 6)), None, 4, 5)
    assert values.shape == (4, 5, 3) and bias.shape == (4, 3) and margin.shape == (4, 3)
    with pytest.raises(ValueError):
        xgboost_native_contributions(FakeBooster((4, 5, 3)), None, 4, 5)


@pytest.mark.parametrize("model_name", [RF_MODEL_NAME, XGB_MODEL_NAME])
def test_explain_rows_is_aligned_and_additive(partition, fitted_models, model_name):
    fitted = fitted_models[model_name]
    rows = partition.X.iloc[:25]
    result = explain_rows(fitted, rows, partition)
    n_features = fitted.feature_map.n_features
    assert result.values.shape == (25, n_features, 3)
    expected_proba = fitted.predict_proba_aligned(fitted.transform(rows))
    assert np.allclose(result.probabilities, expected_proba)
    grouped = result.grouped()
    assert grouped.shape == (25, len(GROUP_KEYS), 3)
    reconstructed = result.base_values + grouped.sum(axis=1)
    assert np.allclose(reconstructed, result.model_output, atol=1e-3)
    if model_name == RF_MODEL_NAME:
        # Alphabetical estimator classes were explicitly realigned.
        assert list(fitted.model.classes_) != CLASS_ORDER
        assert np.allclose(result.model_output, expected_proba, atol=1e-6)


def test_grouped_aggregation_preserves_signed_sum():
    feature_map = FeatureGroupMap(
        encoded_names=tuple(f"f{i}" for i in range(11)),
        source_columns=(*GENERAL_FIT_FEATURES, "category", "category"),
    )
    rng = np.random.default_rng(1)
    values = rng.normal(size=(6, 11, 3))
    grouped = group_shap_values(values, feature_map)
    assert np.allclose(grouped.sum(axis=1), values.sum(axis=1))
    category = GROUP_KEYS.index("category")
    assert np.allclose(grouped[:, category, :], values[:, [7, 9, 10], :].sum(axis=1))


def test_global_importance_is_mean_abs_of_grouped_sum():
    grouped = np.zeros((2, len(GROUP_KEYS), 3))
    category = GROUP_KEYS.index("category")
    # Offsetting one-hot contributions: +0.3 and -0.2 inside the same group.
    grouped[0, category, 0] = 0.3 - 0.2
    grouped[1, category, 0] = -0.3
    importance = global_importance(grouped)
    assert importance.loc["category", "small"] == pytest.approx((0.1 + 0.3) / 2)
    assert importance["share"].sum() == pytest.approx(1.0)
    assert list(importance.index) == GROUP_KEYS


# ---------------------------------------------------------------------------
# Sampling and local example selection
# ---------------------------------------------------------------------------


def test_stratified_sample_is_deterministic_subset(partition):
    first = stratified_development_sample(partition, 90, random_state=3)
    second = stratified_development_sample(partition, 90, random_state=3)
    assert first.equals(second) and len(first) == 90
    assert first.isin(partition.index).all()


def test_local_example_selection_is_deterministic_and_correct():
    index = pd.Index([10, 11, 12, 13, 14, 15, 16, 17])
    y = pd.Series(["small", "small", "fit", "fit", "large", "large", "small", "fit"], index=index)
    pred_a = pd.Series(["small", "small", "fit", "fit", "large", "large", "fit", "fit"], index=index)
    pred_b = pred_a.copy()
    rng = np.random.default_rng(0)
    probs = pd.DataFrame(rng.dirichlet([1, 1, 1], len(index)), index=index, columns=CLASS_ORDER)
    args = (y, {"a": pred_a, "b": pred_b}, {"a": probs, "b": probs})
    first = select_local_examples(*args)
    second = select_local_examples(*args)
    pd.testing.assert_frame_equal(first, second)
    assert first["scenario"].tolist() == [
        "correct_small", "correct_fit", "correct_large", "misclassified_small_as_fit"
    ]
    for _, row in first.iterrows():
        assert y.loc[row["row_label"]] == row["actual"]
        assert pred_a.loc[row["row_label"]] == row["predicted"]
    assert first.loc[3, "row_label"] == 16
    assert "user_id" not in first.columns


def test_local_example_selection_requires_agreement():
    index = pd.Index([0, 1, 2])
    y = pd.Series(["small", "fit", "large"], index=index)
    probs = pd.DataFrame(np.full((3, 3), 1 / 3), index=index, columns=CLASS_ORDER)
    with pytest.raises(ValueError):
        select_local_examples(
            y,
            {"a": pd.Series(["small", "fit", "large"], index=index),
             "b": pd.Series(["fit", "fit", "large"], index=index)},
            {"a": probs, "b": probs},
            scenarios=[("correct_small", "small", "small")],
        )


# ---------------------------------------------------------------------------
# Product-facing payload
# ---------------------------------------------------------------------------


def _payload_inputs(partition):
    grouped_row = np.zeros((len(GROUP_KEYS), 3))
    grouped_row[GROUP_KEYS.index("selected_size"), 1] = 0.20
    grouped_row[GROUP_KEYS.index("category"), 1] = 0.10
    grouped_row[GROUP_KEYS.index("body_type"), 1] = -0.05
    grouped_row[GROUP_KEYS.index("weight"), 0] = 0.40  # other class: ignored
    raw_inputs = partition.X.iloc[0].to_dict()
    return grouped_row, np.array([0.18, 0.70, 0.12]), raw_inputs


def test_payload_schema_and_directions(partition):
    payload = build_explanation_payload(*_payload_inputs(partition))
    assert payload["prediction"] == "fit"
    assert payload["confidence"] == pytest.approx(0.70)
    assert list(payload["class_probabilities"]) == CLASS_ORDER
    assert [f["feature"] for f in payload["top_factors"]] == ["selected_size", "category"]
    assert payload["competing_factors"][0]["feature"] == "body_type"
    assert payload["top_factors"][0]["relative_contribution"] == pytest.approx(0.20 / 0.35, abs=1e-4)
    for factor in payload["top_factors"] + payload["competing_factors"]:
        assert "caus" not in factor["statement"].lower()
        assert isinstance(factor["input_value"], str)


def test_payload_never_exposes_identifiers(partition):
    grouped_row, probabilities, raw_inputs = _payload_inputs(partition)
    with pytest.raises(ValueError):
        build_explanation_payload(grouped_row, probabilities, {**raw_inputs, "user_id": "123"})
    payload = build_explanation_payload(grouped_row, probabilities, raw_inputs)
    payload["top_factors"][0]["user_id"] = "123"
    with pytest.raises(ValueError, match="forbidden"):
        validate_explanation_payload(payload)


def test_payload_validation_rejects_inconsistent_prediction(partition):
    payload = build_explanation_payload(*_payload_inputs(partition))
    payload["prediction"] = "small"
    with pytest.raises(ValueError):
        validate_explanation_payload(payload)


def test_payload_from_real_shap_output(partition, fitted_models):
    result = explain_rows(fitted_models[XGB_MODEL_NAME], partition.X.iloc[:3], partition)
    payload = build_explanation_payload(
        result.grouped()[0], result.probabilities[0], partition.X.iloc[0].to_dict()
    )
    assert payload["prediction"] == result.predicted_classes[0]
    validate_explanation_payload(payload)


# ---------------------------------------------------------------------------
# Secondary checks and persistence
# ---------------------------------------------------------------------------


def test_grouped_permutation_importance_covers_business_groups(partition, fitted_models):
    rows = partition.X.iloc[:120]
    frame = grouped_permutation_importance(
        fitted_models[RF_MODEL_NAME], rows, partition.y.loc[rows.index], partition, n_repeats=2
    )
    assert list(frame.index) == GROUP_KEYS
    assert 0.0 <= frame.attrs["baseline_macro_f1"] <= 1.0


def test_summary_persistence_refuses_holdout_claims(tmp_path):
    with pytest.raises(ValueError):
        save_explainability_summary(
            {"final_holdout_evaluated": True, "data_scope": "development_only"}, tmp_path / "s.json"
        )
    with pytest.raises(ValueError):
        save_explainability_summary(
            {"final_holdout_evaluated": False, "data_scope": "development_only",
             "examples": [{"user_id": "x"}]},
            tmp_path / "s.json",
        )
    path = save_explainability_summary(
        {"final_holdout_evaluated": False, "data_scope": "development_only"}, tmp_path / "s.json"
    )
    assert path.exists()
