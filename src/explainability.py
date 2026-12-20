"""Explainability layer for StyleFit AI (development data only).

Explains the two strongest practical candidates from the model-comparison phase:

  * Random Forest (Balanced)             -> shap.TreeExplainer (probability units)
  * XGBoost (Balanced Sample Weights)    -> native Booster TreeSHAP via
                                            ``pred_contribs=True, strict_shape=True``
                                            (raw log-odds margin units)

Design invariants
-----------------
* Data provenance is enforced at two levels:
    A. ``load_development_partition`` verifies that the full development partition
       matches the persisted model-comparison manifest (row count, unique users,
       sealed-holdout status) and records an authoritative fingerprint.
    B. ``assert_development_subset`` verifies that every row passed to an
       explanation, validation or SHAP call originates from that partition
       (index labels AND feature values), while allowing legitimate subsets.
  The sealed holdout is never returned by ``prepare_development_data`` and is
  therefore never available to this module.
* Only GENERAL_FIT_FEATURES enter any model. Leakage and metadata columns are
  rejected before preprocessing.
* Model configurations are reused verbatim from ``build_model_specs``; nothing is
  tuned here. Preprocessing mirrors ``run_cross_validation`` exactly
  (sparse one-hot output, same ``min_frequency``).
* SHAP class axes are explicitly aligned to CLASS_ORDER = ["small", "fit", "large"]
  and every explanation is checked for additivity against the model output.
* Explanations describe what the model associated with its output. They are
  not causal statements.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from src.advanced_models import assert_no_forbidden_features
from src.cleaning import (
    GENERAL_FIT_FEATURES,
    LEAKAGE_COLUMNS,
    METADATA_COLUMNS,
)
from src.evaluation import CLASS_ORDER, align_probability_columns, evaluate_predictions
from src.model_comparison import (
    PROJECT_ROOT,
    RANDOM_STATE,
    ComparisonConfig,
    ModelSpec,
    build_model_specs,
    prepare_development_data,
)
from src.preprocessing import build_preprocessor
from src.splitting import make_group_cv_splits


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RF_MODEL_NAME = "Random Forest (Balanced)"
XGB_MODEL_NAME = "XGBoost (Balanced Sample Weights)"
EXPLAINED_MODELS: Tuple[str, str] = (RF_MODEL_NAME, XGB_MODEL_NAME)

COMPARISON_DIR = PROJECT_ROOT / "reports" / "model_comparison"
COMPARISON_RESULTS_PATH = COMPARISON_DIR / "model_comparison_results.json"
COMPARISON_FOLD_METRICS_PATH = COMPARISON_DIR / "model_comparison_fold_metrics.csv"
EXPLAINABILITY_OUTPUT_DIR = PROJECT_ROOT / "reports" / "explainability"
EXPLAINABILITY_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "explainability"

SEALED_STATUS = "sealed_not_evaluated"

# Raw approved column -> (business key, display name). Order follows
# GENERAL_FIT_FEATURES so presentation order is stable.
BUSINESS_GROUPS: Dict[str, Tuple[str, str]] = {
    "parsed_height_inches": ("height", "Height"),
    "parsed_weight_lbs": ("weight", "Weight"),
    "bust_band_size": ("bust_band", "Bust band"),
    "bust_cup_size": ("bust_cup", "Bust cup"),
    "body_type": ("body_type", "Body type"),
    "age": ("age", "Age"),
    "size": ("selected_size", "Selected size"),
    "category": ("category", "Clothing category"),
    "rented_for": ("rental_occasion", "Rental occasion"),
}
GROUP_KEYS: List[str] = [BUSINESS_GROUPS[col][0] for col in GENERAL_FIT_FEATURES]
GROUP_DISPLAY_NAMES: Dict[str, str] = {
    key: display for key, display in BUSINESS_GROUPS.values()
}
GROUP_SOURCE_COLUMN: Dict[str, str] = {
    key: column for column, (key, _) in BUSINESS_GROUPS.items()
}

FORBIDDEN_OUTPUT_KEYS = frozenset([*METADATA_COLUMNS, *LEAKAGE_COLUMNS])

EXPLANATION_NOTE = (
    "Factors show which inputs the model associated with this prediction and how "
    "strongly they influenced the model output. They describe the model, not causes."
)

LOCAL_EXAMPLE_SCENARIOS: List[Tuple[str, str, str]] = [
    ("correct_small", "small", "small"),
    ("correct_fit", "fit", "fit"),
    ("correct_large", "large", "large"),
    ("misclassified_small_as_fit", "small", "fit"),
]


# ---------------------------------------------------------------------------
# A. Full development load guard
# ---------------------------------------------------------------------------


def load_reference_manifest(path: Path = COMPARISON_RESULTS_PATH) -> Dict[str, Any]:
    """Read the authoritative development/holdout manifest persisted by model comparison."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    holdout = payload["holdout"]
    return {
        "development_rows": int(holdout["development_rows"]),
        "development_unique_users": int(holdout["development_unique_users"]),
        "status": str(holdout["status"]),
        "final_holdout_evaluated": bool(payload["final_holdout_evaluated"]),
        "random_state": int(payload["config"]["random_state"]),
        "holdout_n_splits": int(payload["config"]["holdout_n_splits"]),
        "cv_n_splits": int(payload["config"]["cv_n_splits"]),
        "min_category_frequency": int(payload["config"]["min_category_frequency"]),
    }


def _fingerprint(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> str:
    digest = hashlib.sha256()
    for obj in (X, y, groups):
        digest.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _assert_feature_scope(X: pd.DataFrame, context: str) -> None:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{context}: expected a pandas DataFrame of raw approved features.")
    assert_no_forbidden_features(X, context=context)
    if list(X.columns) != GENERAL_FIT_FEATURES:
        raise ValueError(
            f"{context}: columns must be exactly GENERAL_FIT_FEATURES in order; "
            f"got {list(X.columns)}."
        )


@dataclass(frozen=True)
class DevelopmentPartition:
    """Verified, authoritative development partition (sealed holdout excluded)."""

    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    manifest: Dict[str, Any]
    fingerprint: str

    @property
    def index(self) -> pd.Index:
        return self.X.index

    def rows(self, labels: Sequence[Any]) -> Tuple[pd.DataFrame, pd.Series]:
        """Return validated development rows (features, target) by index label."""
        labels = pd.Index(labels)
        unknown = labels.difference(self.X.index)
        if len(unknown):
            raise ValueError(
                f"{len(unknown)} requested row label(s) are not part of the "
                "approved development partition."
            )
        return self.X.loc[labels], self.y.loc[labels]

    def provenance(self) -> Dict[str, Any]:
        """Identifier-free provenance summary suitable for reports."""
        return {
            "data_scope": "development_only",
            "development_rows": int(len(self.X)),
            "development_unique_users": int(self.groups.nunique()),
            "sealed_holdout_status": self.manifest["status"],
            "final_holdout_evaluated": False,
            "development_fingerprint_sha256": self.fingerprint,
        }


def verify_development_partition(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    manifest: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> DevelopmentPartition:
    """Guard A: verify the full development partition against the persisted manifest."""
    if reference.get("final_holdout_evaluated") is not False:
        raise RuntimeError("Reference manifest reports the final holdout as evaluated.")
    if manifest.get("status") != SEALED_STATUS or reference.get("status") != SEALED_STATUS:
        raise RuntimeError(
            f"Sealed holdout status must be '{SEALED_STATUS}'; got "
            f"manifest={manifest.get('status')!r}, reference={reference.get('status')!r}."
        )
    if manifest.get("selection_role", "none") != "none":
        raise RuntimeError("The sealed holdout must have no selection role.")

    _assert_feature_scope(X, "development partition")
    if not (X.index.equals(y.index) and X.index.equals(groups.index)):
        raise ValueError("Development X, y and groups must share an identical index.")
    if not X.index.is_unique:
        raise ValueError("Development index labels must be unique for provenance tracking.")

    expected_rows = int(reference["development_rows"])
    expected_users = int(reference["development_unique_users"])
    if len(X) != expected_rows or int(manifest.get("development_rows", -1)) != expected_rows:
        raise RuntimeError(
            f"Development rows {len(X):,} do not match the persisted manifest "
            f"({expected_rows:,}). The split may have changed."
        )
    if int(groups.nunique()) != expected_users or int(
        manifest.get("development_unique_users", -1)
    ) != expected_users:
        raise RuntimeError(
            f"Development unique users {groups.nunique():,} do not match the "
            f"persisted manifest ({expected_users:,})."
        )
    if set(pd.Series(y).unique()) != set(CLASS_ORDER):
        raise ValueError(f"Development target classes must be exactly {CLASS_ORDER}.")

    return DevelopmentPartition(
        X=X,
        y=y,
        groups=groups,
        manifest=dict(manifest),
        fingerprint=_fingerprint(X, y, groups),
    )


def load_development_partition(
    raw_df: Optional[pd.DataFrame] = None,
    reference_path: Path = COMPARISON_RESULTS_PATH,
) -> DevelopmentPartition:
    """Recreate and verify the development partition used in model comparison.

    ``prepare_development_data`` keeps the sealed holdout local to itself; only
    development rows and an aggregate manifest are returned.
    """
    reference = load_reference_manifest(reference_path)
    if raw_df is None:
        from src.dataset_audit import load_dataset

        raw_df = load_dataset()
    config = ComparisonConfig(
        random_state=reference["random_state"],
        holdout_n_splits=reference["holdout_n_splits"],
        cv_n_splits=reference["cv_n_splits"],
        min_category_frequency=reference["min_category_frequency"],
    )
    X, y, groups, manifest = prepare_development_data(raw_df, config)
    return verify_development_partition(X, y, groups, manifest, reference)


# ---------------------------------------------------------------------------
# B. Development-subset guard
# ---------------------------------------------------------------------------


def assert_development_subset(
    X_subset: pd.DataFrame,
    partition: DevelopmentPartition,
    context: str = "explanation input",
) -> None:
    """Guard B: every row must originate from the approved development partition.

    Subsets of any size are allowed. Rows are rejected when their index label is
    unknown (foreign rows, e.g. holdout or fabricated data) or when their feature
    values differ from the authoritative development rows (tampered provenance).
    """
    _assert_feature_scope(X_subset, context)
    if X_subset.empty:
        raise ValueError(f"{context}: at least one development row is required.")
    if not X_subset.index.is_unique:
        raise ValueError(f"{context}: row labels must be unique.")
    foreign = X_subset.index.difference(partition.index)
    if len(foreign):
        raise ValueError(
            f"{context}: {len(foreign)} row(s) do not originate from the approved "
            "development partition."
        )
    reference_rows = partition.X.loc[X_subset.index]
    if not reference_rows.equals(X_subset):
        raise ValueError(
            f"{context}: feature values differ from the authoritative development rows."
        )


# ---------------------------------------------------------------------------
# Feature-group mapping (encoded columns -> business concepts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureGroupMap:
    """Structural mapping from transformed columns to raw columns and business groups."""

    encoded_names: Tuple[str, ...]
    source_columns: Tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.encoded_names) != len(self.source_columns):
            raise ValueError("encoded_names and source_columns must align.")
        unknown = set(self.source_columns) - set(GENERAL_FIT_FEATURES)
        if unknown:
            raise ValueError(f"Encoded columns map to unapproved sources: {sorted(unknown)}.")
        missing = set(GENERAL_FIT_FEATURES) - set(self.source_columns)
        if missing:
            raise ValueError(f"No encoded columns found for approved features: {sorted(missing)}.")

    @property
    def n_features(self) -> int:
        return len(self.encoded_names)

    @property
    def group_keys(self) -> Tuple[str, ...]:
        return tuple(BUSINESS_GROUPS[col][0] for col in self.source_columns)

    def membership_matrix(self) -> np.ndarray:
        """Binary matrix (n_encoded, n_groups) in GROUP_KEYS order."""
        matrix = np.zeros((self.n_features, len(GROUP_KEYS)), dtype=float)
        for row, key in enumerate(self.group_keys):
            matrix[row, GROUP_KEYS.index(key)] = 1.0
        return matrix

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "encoded_feature": self.encoded_names,
                "source_column": self.source_columns,
                "business_group": self.group_keys,
                "display_name": [GROUP_DISPLAY_NAMES[k] for k in self.group_keys],
            }
        )


def build_feature_group_map(preprocessor: Any) -> FeatureGroupMap:
    """Map every transformed column of a fitted ColumnTransformer to its raw column.

    The mapping is derived structurally from the fitted transformers rather than
    by parsing encoded names:
      * ``num`` columns map one-to-one.
      * ``cat`` columns are attributed per input column using the fitted
        OneHotEncoder ``categories_`` and ``infrequent_categories_`` counts
        (frequent categories + one ``infrequent_sklearn`` column if any).
        Each derived name is then asserted to carry that column's prefix.
    Missing tokens (``__missing__``) and infrequent buckets stay in their parent group.
    """
    if not hasattr(preprocessor, "transformers_"):
        raise ValueError("The preprocessor must be fitted before building a feature map.")

    positioned: List[Tuple[int, str, str]] = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder":
            continue
        output_slice = preprocessor.output_indices_[name]
        columns = list(columns)
        if name == "num":
            encoded = [(f"num__{col}", col) for col in columns]
        elif name == "cat":
            encoder = transformer.named_steps["encoder"]
            if getattr(encoder, "drop", None) is not None:
                raise ValueError("Feature mapping assumes OneHotEncoder(drop=None).")
            names = list(encoder.get_feature_names_out(columns))
            infrequent = getattr(encoder, "infrequent_categories_", [None] * len(columns))
            encoded = []
            cursor = 0
            for col, categories, infrequent_cats in zip(
                columns, encoder.categories_, infrequent
            ):
                n_infrequent = 0 if infrequent_cats is None else len(infrequent_cats)
                width = len(categories) - n_infrequent + (1 if n_infrequent else 0)
                for encoded_name in names[cursor : cursor + width]:
                    if not encoded_name.startswith(f"{col}_"):
                        raise ValueError(
                            f"Encoded column '{encoded_name}' does not belong to '{col}'."
                        )
                    encoded.append((f"cat__{encoded_name}", col))
                cursor += width
            if cursor != len(names):
                raise ValueError("Encoded categorical column count mismatch.")
        else:
            raise ValueError(f"Unexpected transformer '{name}' in preprocessor.")

        width = output_slice.stop - output_slice.start
        if width != len(encoded):
            raise ValueError(
                f"Transformer '{name}' produced {width} columns but {len(encoded)} were mapped."
            )
        positioned.extend(
            (output_slice.start + offset, enc_name, col)
            for offset, (enc_name, col) in enumerate(encoded)
        )

    positioned.sort(key=lambda item: item[0])
    if [p[0] for p in positioned] != list(range(len(positioned))):
        raise ValueError("Transformed columns are not contiguously mapped.")
    return FeatureGroupMap(
        encoded_names=tuple(p[1] for p in positioned),
        source_columns=tuple(p[2] for p in positioned),
    )


# ---------------------------------------------------------------------------
# Model fitting (reuses model-comparison specs verbatim)
# ---------------------------------------------------------------------------


@dataclass
class FittedModel:
    """Preprocessor + estimator pair, plus the derived feature-group map."""

    name: str
    family: str  # "random_forest" | "xgboost"
    preprocessor: Any
    model: Any
    feature_map: FeatureGroupMap
    training_rows: int
    fit_seconds: float
    _tree_explainer: Any = field(default=None, repr=False)

    def transform(self, X: pd.DataFrame) -> Any:
        transformed = self.preprocessor.transform(X)
        if transformed.shape[1] != self.feature_map.n_features:
            raise ValueError("Transformed width does not match the feature-group map.")
        return transformed

    def predict_proba_aligned(self, X_transformed: Any) -> np.ndarray:
        return align_probability_columns(
            self.model.predict_proba(X_transformed), self.model.classes_, CLASS_ORDER
        )


def get_model_spec(name: str, random_state: int = RANDOM_STATE) -> ModelSpec:
    """Return the exact model-comparison spec by name (no re-declared parameters)."""
    for spec in build_model_specs(random_state=random_state, include_xgboost=True):
        if spec.name == name:
            return spec
    raise KeyError(f"Model spec '{name}' is not defined in build_model_specs().")


def _family_for(spec: ModelSpec) -> str:
    if spec.name == RF_MODEL_NAME:
        return "random_forest"
    if spec.name == XGB_MODEL_NAME:
        return "xgboost"
    raise ValueError(f"Explainability is scoped to {EXPLAINED_MODELS}; got '{spec.name}'.")


def fit_explained_model(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    partition: DevelopmentPartition,
    min_category_frequency: int = 100,
) -> FittedModel:
    """Fit a model exactly as in ``run_cross_validation`` on development rows."""
    family = _family_for(spec)
    assert_development_subset(X_train, partition, context=f"{spec.name} training rows")
    preprocessor = build_preprocessor(
        scale_numeric=spec.scale_numeric,
        size_strategy=spec.size_strategy,
        min_frequency=min_category_frequency,
        sparse_output=True,
    )
    started = perf_counter()
    X_transformed = preprocessor.fit_transform(X_train)
    sample_weight = (
        compute_sample_weight(class_weight="balanced", y=y_train)
        if spec.balanced_sample_weight
        else None
    )
    model = spec.factory()
    fit_kwargs = {"sample_weight": sample_weight} if sample_weight is not None else {}
    model.fit(X_transformed, y_train, **fit_kwargs)
    fit_seconds = perf_counter() - started
    return FittedModel(
        name=spec.name,
        family=family,
        preprocessor=preprocessor,
        model=model,
        feature_map=build_feature_group_map(preprocessor),
        training_rows=int(len(X_train)),
        fit_seconds=float(fit_seconds),
    )


# ---------------------------------------------------------------------------
# Multiclass SHAP shape and class-order handling
# ---------------------------------------------------------------------------


def class_alignment_indices(
    model_classes: Sequence[Any], target_order: Sequence[str] = CLASS_ORDER
) -> List[int]:
    """Indices that reorder a model's class axis into ``target_order``."""
    classes = [str(c) for c in model_classes]
    if len(classes) != len(set(classes)):
        raise ValueError(f"Model classes contain duplicates: {classes}.")
    if set(classes) != set(target_order):
        raise ValueError(f"Model classes {classes} do not match target order {list(target_order)}.")
    return [classes.index(c) for c in target_order]


def to_canonical_shap(raw: Any, n_rows: int, n_features: int, n_classes: int = 3) -> np.ndarray:
    """Normalise TreeExplainer multiclass output to shape (rows, features, classes).

    Accepted layouts (validated, never assumed):
      * list/tuple of ``n_classes`` arrays shaped (rows, features)  [older SHAP]
      * ndarray shaped (rows, features, classes)                     [SHAP >= 0.45]
      * ``shap.Explanation`` wrapping either of the above
    The class axis is still in the *model's* class order; use
    ``class_alignment_indices`` to reorder it.
    """
    if hasattr(raw, "values") and not isinstance(raw, (np.ndarray, list, tuple)):
        raw = raw.values
    if isinstance(raw, (list, tuple)):
        if len(raw) != n_classes:
            raise ValueError(f"Expected {n_classes} per-class SHAP arrays, got {len(raw)}.")
        arrays = [np.asarray(a, dtype=float) for a in raw]
        for array in arrays:
            if array.shape != (n_rows, n_features):
                raise ValueError(
                    f"Per-class SHAP array has shape {array.shape}; "
                    f"expected {(n_rows, n_features)}."
                )
        return np.stack(arrays, axis=-1)
    array = np.asarray(raw, dtype=float)
    if array.shape == (n_rows, n_features, n_classes):
        return array
    raise ValueError(
        f"Unsupported SHAP output shape {array.shape}; expected "
        f"{(n_rows, n_features, n_classes)} or a list of {n_classes} arrays."
    )


def xgboost_native_contributions(
    booster: Any, dmatrix: Any, n_rows: int, n_features: int, n_classes: int = 3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact TreeSHAP from XGBoost with a deterministic multiclass shape.

    ``strict_shape=True`` yields (rows, classes, features + 1) where the last
    feature slot is the bias term. Returns (values[rows, features, classes],
    bias[rows, classes], margin[rows, classes]) in the booster's class order.
    """
    contributions = booster.predict(dmatrix, pred_contribs=True, strict_shape=True)
    expected = (n_rows, n_classes, n_features + 1)
    if contributions.shape != expected:
        raise ValueError(f"XGBoost contributions shape {contributions.shape} != {expected}.")
    margin = booster.predict(dmatrix, output_margin=True, strict_shape=True)
    if margin.shape != (n_rows, n_classes):
        raise ValueError(f"XGBoost margin shape {margin.shape} != {(n_rows, n_classes)}.")
    values = np.transpose(contributions[:, :, :-1], (0, 2, 1)).astype(float)
    bias = contributions[:, :, -1].astype(float)
    return values, bias, margin.astype(float)


def _softmax(margin: np.ndarray) -> np.ndarray:
    shifted = margin - margin.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class ShapResult:
    """Aligned SHAP explanation for a set of development rows."""

    model_name: str
    family: str
    units: str
    index: pd.Index
    values: np.ndarray  # (rows, encoded_features, 3) aligned to CLASS_ORDER
    base_values: np.ndarray  # (rows, 3)
    model_output: np.ndarray  # (rows, 3) in explanation units
    probabilities: np.ndarray  # (rows, 3) aligned to CLASS_ORDER
    feature_map: FeatureGroupMap
    seconds: float

    def grouped(self) -> np.ndarray:
        """Signed SHAP summed within business groups: (rows, groups, 3)."""
        return group_shap_values(self.values, self.feature_map)

    @property
    def predicted_classes(self) -> np.ndarray:
        return np.asarray(CLASS_ORDER)[self.probabilities.argmax(axis=1)]


def explain_rows(
    fitted: FittedModel,
    X_rows: pd.DataFrame,
    partition: DevelopmentPartition,
    additivity_atol: Optional[float] = None,
) -> ShapResult:
    """Compute class-aligned SHAP values for verified development rows."""
    assert_development_subset(X_rows, partition, context=f"{fitted.name} SHAP rows")
    X_transformed = fitted.transform(X_rows)
    n_rows, n_features = X_transformed.shape
    probabilities = fitted.predict_proba_aligned(X_transformed)
    order = class_alignment_indices(fitted.model.classes_)

    started = perf_counter()
    if fitted.family == "random_forest":
        import shap

        dense = X_transformed.toarray() if sparse.issparse(X_transformed) else np.asarray(
            X_transformed
        )
        if not np.allclose(fitted.predict_proba_aligned(dense), probabilities, atol=1e-12):
            raise RuntimeError("Random Forest predictions differ between sparse and dense input.")
        if fitted._tree_explainer is None:
            fitted._tree_explainer = shap.TreeExplainer(fitted.model)
        explainer = fitted._tree_explainer
        raw = explainer.shap_values(dense, check_additivity=False)
        values = to_canonical_shap(raw, n_rows, n_features)[:, :, order]
        expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        if expected.shape != (len(CLASS_ORDER),):
            raise ValueError(f"Unexpected RF expected_value shape {expected.shape}.")
        base_values = np.tile(expected[order], (n_rows, 1))
        model_output = probabilities
        units = "probability"
        atol = 1e-6 if additivity_atol is None else additivity_atol
    elif fitted.family == "xgboost":
        import xgboost as xgb

        booster = fitted.model.model.get_booster()
        dmatrix = xgb.DMatrix(X_transformed)
        values, base_values, margin = xgboost_native_contributions(
            booster, dmatrix, n_rows, n_features
        )
        values, base_values, margin = values[:, :, order], base_values[:, order], margin[:, order]
        if not np.allclose(_softmax(margin), probabilities, atol=1e-5):
            raise RuntimeError("softmax(XGBoost margin) does not reproduce predict_proba.")
        model_output = margin
        units = "log-odds margin"
        atol = 1e-3 if additivity_atol is None else additivity_atol
    else:
        raise ValueError(f"Unsupported model family '{fitted.family}'.")
    seconds = perf_counter() - started

    reconstructed = base_values + values.sum(axis=1)
    max_error = float(np.max(np.abs(reconstructed - model_output)))
    if max_error > atol:
        raise RuntimeError(
            f"SHAP additivity check failed for {fitted.name}: max error {max_error:.2e} > {atol:.0e}."
        )

    return ShapResult(
        model_name=fitted.name,
        family=fitted.family,
        units=units,
        index=X_rows.index,
        values=values,
        base_values=base_values,
        model_output=model_output,
        probabilities=probabilities,
        feature_map=fitted.feature_map,
        seconds=float(seconds),
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def group_shap_values(values: np.ndarray, feature_map: FeatureGroupMap) -> np.ndarray:
    """Sum signed SHAP values within each business group.

    values: (rows, encoded_features, classes) -> (rows, groups, classes).
    Signed summation preserves additivity, so grouped values still sum to
    ``model_output - base_value`` for every row and class.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 3 or values.shape[1] != feature_map.n_features:
        raise ValueError(
            f"SHAP values shape {values.shape} incompatible with "
            f"{feature_map.n_features} encoded features."
        )
    return np.einsum("nfc,fg->ngc", values, feature_map.membership_matrix())


def global_importance(grouped: np.ndarray) -> pd.DataFrame:
    """Global grouped importance = mean(|grouped signed SHAP|) per class.

    Absolute values are taken AFTER grouping, so offsetting contributions of
    inactive one-hot columns do not inflate high-cardinality groups.
    Columns: small, fit, large (class-specific), overall (sum over classes),
    share (overall / total overall).
    """
    grouped = np.asarray(grouped, dtype=float)
    if grouped.ndim != 3 or grouped.shape[1:] != (len(GROUP_KEYS), len(CLASS_ORDER)):
        raise ValueError(f"Grouped SHAP must be (rows, {len(GROUP_KEYS)}, 3); got {grouped.shape}.")
    magnitude = np.abs(grouped).mean(axis=0)
    frame = pd.DataFrame(magnitude, index=GROUP_KEYS, columns=CLASS_ORDER)
    frame["overall"] = frame[CLASS_ORDER].sum(axis=1)
    frame["share"] = frame["overall"] / frame["overall"].sum()
    frame.insert(0, "display_name", [GROUP_DISPLAY_NAMES[k] for k in GROUP_KEYS])
    frame.index.name = "feature"
    return frame


def class_shares(importance: pd.DataFrame) -> pd.DataFrame:
    """Normalise class-specific importance within each class (unit-free shares)."""
    shares = importance[CLASS_ORDER] / importance[CLASS_ORDER].sum(axis=0)
    shares.insert(0, "display_name", importance["display_name"])
    return shares


def encoded_importance(result: ShapResult) -> pd.DataFrame:
    """Technical view: mean |SHAP| per encoded column and class (not for business reporting)."""
    magnitude = np.abs(result.values).mean(axis=0)
    frame = result.feature_map.to_frame()
    for i, class_name in enumerate(CLASS_ORDER):
        frame[class_name] = magnitude[:, i]
    frame["overall"] = frame[CLASS_ORDER].sum(axis=1)
    return frame.sort_values("overall", ascending=False).reset_index(drop=True)


def importance_consistency(
    importance_a: pd.DataFrame, importance_b: pd.DataFrame, top_k: int = 3
) -> Dict[str, Any]:
    """Unit-free agreement between two models' grouped importances."""
    result: Dict[str, Any] = {}
    for column in ["share", *CLASS_ORDER]:
        rho, _ = spearmanr(importance_a.loc[GROUP_KEYS, column], importance_b.loc[GROUP_KEYS, column])
        result[f"spearman_{column}"] = float(rho)
    top_a = list(importance_a.sort_values("share", ascending=False).index[:top_k])
    top_b = list(importance_b.sort_values("share", ascending=False).index[:top_k])
    result[f"top{top_k}_a"] = top_a
    result[f"top{top_k}_b"] = top_b
    result[f"top{top_k}_overlap"] = len(set(top_a) & set(top_b))
    return result


# ---------------------------------------------------------------------------
# Deterministic sampling, OOF predictions and local example selection
# ---------------------------------------------------------------------------


def stratified_development_sample(
    partition: DevelopmentPartition, n_rows: int, random_state: int = RANDOM_STATE
) -> pd.Index:
    """Deterministic class-stratified sample of development row labels (partition order)."""
    if n_rows >= len(partition.X):
        return partition.index
    labels, _ = train_test_split(
        partition.index.to_numpy(),
        train_size=n_rows,
        stratify=partition.y.to_numpy(),
        random_state=random_state,
    )
    keep = set(labels.tolist())
    return pd.Index([label for label in partition.index if label in keep])


def make_development_splits(
    partition: DevelopmentPartition,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Recreate the user-disjoint CV folds used in model comparison."""
    return make_group_cv_splits(
        partition.X, partition.y, partition.groups, n_splits=n_splits, random_state=random_state
    )


@dataclass
class OOFResult:
    """Out-of-fold predictions on user-disjoint development folds."""

    model_name: str
    predictions: pd.Series
    probabilities: pd.DataFrame
    fold: pd.Series
    fold_models: List[FittedModel]
    fold_metrics: pd.DataFrame


def run_out_of_fold(
    spec: ModelSpec,
    partition: DevelopmentPartition,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    min_category_frequency: int = 100,
) -> OOFResult:
    """Refit the fixed configuration per fold and collect OOF predictions."""
    X, y = partition.X, partition.y
    predictions = pd.Series(index=X.index, dtype=object)
    probabilities = pd.DataFrame(index=X.index, columns=CLASS_ORDER, dtype=float)
    fold_ids = pd.Series(0, index=X.index, dtype=int)
    models: List[FittedModel] = []
    rows: List[Dict[str, Any]] = []

    for fold_number, (train_idx, validation_idx) in enumerate(splits, start=1):
        fitted = fit_explained_model(
            spec, X.iloc[train_idx], y.iloc[train_idx], partition, min_category_frequency
        )
        X_validation, y_validation = X.iloc[validation_idx], y.iloc[validation_idx]
        assert_development_subset(X_validation, partition, context="validation rows")
        X_transformed = fitted.transform(X_validation)
        proba = fitted.predict_proba_aligned(X_transformed)
        predicted = np.asarray(fitted.model.predict(X_transformed)).astype(str)
        evaluation = evaluate_predictions(
            y_true=y_validation,
            y_pred=predicted,
            aligned_proba=proba,
            model_name=spec.name,
            split_type=f"group_cv_fold_{fold_number}",
        )
        predictions.loc[X_validation.index] = predicted
        probabilities.loc[X_validation.index, CLASS_ORDER] = proba
        fold_ids.loc[X_validation.index] = fold_number
        models.append(fitted)
        rows.append(
            {
                "model": spec.name,
                "fold": fold_number,
                "macro_f1": evaluation["overall"]["macro_f1"],
                "balanced_accuracy": evaluation["overall"]["balanced_accuracy"],
                "macro_pr_auc": (evaluation["probability_metrics"] or {}).get("macro_pr_auc"),
                "recall_small": evaluation["per_class"]["small"]["recall"],
                "recall_large": evaluation["per_class"]["large"]["recall"],
                "fit_seconds": fitted.fit_seconds,
            }
        )
        print(
            f"[OOF {fold_number}/{len(splits)}] {spec.name}: "
            f"macro_f1={evaluation['overall']['macro_f1']:.4f}"
        )

    if (fold_ids == 0).any():
        raise RuntimeError("Some development rows did not receive an OOF prediction.")
    return OOFResult(
        model_name=spec.name,
        predictions=predictions.astype(str),
        probabilities=probabilities,
        fold=fold_ids,
        fold_models=models,
        fold_metrics=pd.DataFrame(rows),
    )


def verify_cv_parity(
    oof: OOFResult,
    fold_metrics_path: Path = COMPARISON_FOLD_METRICS_PATH,
    atol: float = 1e-3,
) -> pd.DataFrame:
    """Compare recomputed fold Macro F1 with the persisted model-comparison values."""
    persisted = pd.read_csv(fold_metrics_path)
    persisted = persisted.loc[persisted["model"] == oof.model_name, ["fold", "macro_f1"]]
    merged = oof.fold_metrics[["fold", "macro_f1"]].merge(
        persisted, on="fold", suffixes=("_recomputed", "_persisted")
    )
    if len(merged) != len(oof.fold_metrics):
        raise RuntimeError(f"Persisted fold metrics missing for {oof.model_name}.")
    merged["abs_diff"] = (merged["macro_f1_recomputed"] - merged["macro_f1_persisted"]).abs()
    if (merged["abs_diff"] > atol).any():
        raise RuntimeError(
            f"CV parity failed for {oof.model_name}: max diff {merged['abs_diff'].max():.2e}."
        )
    merged.insert(0, "model", oof.model_name)
    return merged


def select_local_examples(
    y_true: pd.Series,
    predictions: Mapping[str, pd.Series],
    probabilities: Mapping[str, pd.DataFrame],
    scenarios: Sequence[Tuple[str, str, str]] = LOCAL_EXAMPLE_SCENARIOS,
) -> pd.DataFrame:
    """Deterministically pick one real development row per scenario.

    Candidates are rows where the actual class matches the scenario and EVERY
    model predicted the scenario class out-of-fold. The score is the mean
    predicted-class probability across models; the row closest to the median
    score is chosen (a typical, not extreme, example). Ties break by position
    in ``y_true``. No randomness is involved.
    """
    if not predictions:
        raise ValueError("At least one model's predictions are required.")
    position = pd.Series(np.arange(len(y_true)), index=y_true.index)
    records = []
    for scenario, actual, predicted in scenarios:
        mask = y_true == actual
        for model_name, model_predictions in predictions.items():
            mask &= model_predictions.loc[y_true.index] == predicted
        candidates = y_true.index[mask.to_numpy()]
        if len(candidates) == 0:
            raise ValueError(f"No development rows satisfy scenario '{scenario}'.")
        score = np.mean(
            [probabilities[name].loc[candidates, predicted].to_numpy() for name in predictions],
            axis=0,
        )
        distance = np.abs(score - np.median(score))
        order = np.lexsort((position.loc[candidates].to_numpy(), distance))
        chosen = order[0]
        records.append(
            {
                "example_id": f"Example {chr(ord('A') + len(records))}",
                "scenario": scenario,
                "row_label": candidates[chosen],
                "actual": actual,
                "predicted": predicted,
                "mean_predicted_probability": float(score[chosen]),
                "candidate_pool_size": int(len(candidates)),
            }
        )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Local explanation tables and the product-facing "Why this fit?" payload
# ---------------------------------------------------------------------------


def format_input_value(column: str, value: Any) -> str:
    """Human-readable rendering of an original (pre-encoding) input value."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "Not provided"
    if column == "parsed_height_inches":
        inches = int(round(float(value)))
        return f"{inches // 12}' {inches % 12}\""
    if column == "parsed_weight_lbs":
        return f"{int(round(float(value)))} lbs"
    if column in ("bust_band_size", "age", "size"):
        number = float(value)
        return str(int(number)) if number.is_integer() else f"{number:g}"
    return str(value)


def local_explanation_table(
    grouped_row: np.ndarray,
    probabilities: Sequence[float],
    raw_inputs: Mapping[str, Any],
) -> pd.DataFrame:
    """Signed grouped contributions toward the predicted class for one row."""
    grouped_row = np.asarray(grouped_row, dtype=float)
    if grouped_row.shape != (len(GROUP_KEYS), len(CLASS_ORDER)):
        raise ValueError(f"grouped_row must be ({len(GROUP_KEYS)}, 3); got {grouped_row.shape}.")
    unknown = set(raw_inputs) - set(GENERAL_FIT_FEATURES)
    if unknown:
        raise ValueError(f"Raw inputs contain non-approved fields: {sorted(unknown)}.")
    predicted_index = int(np.argmax(probabilities))
    contribution = grouped_row[:, predicted_index]
    total = float(np.abs(contribution).sum())
    frame = pd.DataFrame(
        {
            "feature": GROUP_KEYS,
            "display_name": [GROUP_DISPLAY_NAMES[k] for k in GROUP_KEYS],
            "input_value": [
                format_input_value(GROUP_SOURCE_COLUMN[k], raw_inputs.get(GROUP_SOURCE_COLUMN[k]))
                for k in GROUP_KEYS
            ],
            "contribution": contribution,
            "signed_share": contribution / total if total > 0 else 0.0,
        }
    )
    frame["direction"] = np.where(frame["contribution"] >= 0, "supports", "against")
    return frame.reindex(frame["contribution"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )


def _factor_statement(display_name: str, direction: str, predicted: str) -> str:
    if direction == "supports":
        return f"{display_name} contributed toward the '{predicted}' prediction."
    return f"{display_name} pulled the model output away from '{predicted}'."


def build_explanation_payload(
    grouped_row: np.ndarray,
    probabilities: Sequence[float],
    raw_inputs: Mapping[str, Any],
    top_k: int = 3,
    competing_k: int = 2,
) -> Dict[str, Any]:
    """Model-agnostic "Why this fit?" payload derived from real SHAP output.

    ``relative_contribution`` is |grouped contribution| / sum of |grouped
    contributions| for the predicted class, a unit-free share that is
    comparable across Random Forest (probability units) and XGBoost (log-odds).
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(CLASS_ORDER),):
        raise ValueError("probabilities must contain one value per class in CLASS_ORDER.")
    predicted = CLASS_ORDER[int(np.argmax(probabilities))]
    table = local_explanation_table(grouped_row, probabilities, raw_inputs)

    def factor(row: pd.Series) -> Dict[str, Any]:
        return {
            "feature": row["feature"],
            "display_name": row["display_name"],
            "input_value": row["input_value"],
            "direction": row["direction"],
            "relative_contribution": round(float(abs(row["signed_share"])), 4),
            "statement": _factor_statement(row["display_name"], row["direction"], predicted),
        }

    supporting = table.loc[table["contribution"] > 0].head(top_k)
    competing = table.loc[table["contribution"] < 0].head(competing_k)
    payload = {
        "schema_version": "1.0",
        "prediction": predicted,
        "confidence": round(float(probabilities.max()), 4),
        "class_probabilities": {
            name: round(float(p), 4) for name, p in zip(CLASS_ORDER, probabilities)
        },
        "top_factors": [factor(row) for _, row in supporting.iterrows()],
        "competing_factors": [factor(row) for _, row in competing.iterrows()],
        "explanation_note": EXPLANATION_NOTE,
    }
    validate_explanation_payload(payload)
    return payload


def _all_keys(obj: Any) -> List[str]:
    keys: List[str] = []
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            keys.append(str(key))
            keys.extend(_all_keys(value))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            keys.extend(_all_keys(item))
    return keys


def validate_explanation_payload(payload: Mapping[str, Any]) -> None:
    """Validate the "Why this fit?" contract; raise ValueError on any violation."""
    required = {
        "schema_version",
        "prediction",
        "confidence",
        "class_probabilities",
        "top_factors",
        "competing_factors",
        "explanation_note",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Payload missing keys: {sorted(missing)}.")
    leaked = FORBIDDEN_OUTPUT_KEYS & set(_all_keys(payload))
    if leaked:
        raise ValueError(f"Payload exposes forbidden fields: {sorted(leaked)}.")
    if payload["prediction"] not in CLASS_ORDER:
        raise ValueError("Payload prediction must be one of CLASS_ORDER.")
    probabilities = payload["class_probabilities"]
    if list(probabilities) != CLASS_ORDER:
        raise ValueError("class_probabilities must be keyed in CLASS_ORDER.")
    if abs(sum(probabilities.values()) - 1.0) > 1e-3:
        raise ValueError("class_probabilities must sum to 1.")
    if max(probabilities, key=probabilities.get) != payload["prediction"]:
        raise ValueError("prediction must be the highest-probability class.")
    if abs(payload["confidence"] - probabilities[payload["prediction"]]) > 1e-4:
        raise ValueError("confidence must equal the predicted-class probability.")
    for section, expected_direction in (("top_factors", "supports"), ("competing_factors", "against")):
        for item in payload[section]:
            if item["feature"] not in GROUP_KEYS:
                raise ValueError(f"Unknown factor feature '{item['feature']}'.")
            if item["direction"] != expected_direction:
                raise ValueError(f"{section} entries must have direction '{expected_direction}'.")
            if not 0.0 <= item["relative_contribution"] <= 1.0:
                raise ValueError("relative_contribution must lie in [0, 1].")


# ---------------------------------------------------------------------------
# Grouped permutation importance (secondary sanity check)
# ---------------------------------------------------------------------------


def grouped_permutation_importance(
    fitted: FittedModel,
    X_rows: pd.DataFrame,
    y_rows: pd.Series,
    partition: DevelopmentPartition,
    n_repeats: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Macro-F1 drop after shuffling each raw approved feature (= business group).

    Shuffling happens BEFORE preprocessing, so all one-hot columns of a group
    are permuted together. This measures performance degradation, not
    attribution, and is reported separately from SHAP.
    """
    assert_development_subset(X_rows, partition, context="permutation-importance rows")
    if not X_rows.index.equals(y_rows.index):
        raise ValueError("X_rows and y_rows must share an index.")
    rng = np.random.default_rng(random_state)

    def score(frame: pd.DataFrame) -> float:
        predicted = np.asarray(fitted.model.predict(fitted.transform(frame))).astype(str)
        return float(f1_score(y_rows, predicted, labels=CLASS_ORDER, average="macro"))

    baseline = score(X_rows)
    rows = []
    for column in GENERAL_FIT_FEATURES:
        drops = []
        for _ in range(n_repeats):
            shuffled = X_rows.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            drops.append(baseline - score(shuffled))
        key = BUSINESS_GROUPS[column][0]
        rows.append(
            {
                "feature": key,
                "display_name": GROUP_DISPLAY_NAMES[key],
                "macro_f1_drop_mean": float(np.mean(drops)),
                "macro_f1_drop_std": float(np.std(drops)),
            }
        )
    frame = pd.DataFrame(rows).set_index("feature")
    frame.attrs["baseline_macro_f1"] = baseline
    return frame


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _json_ready(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _json_ready(obj.tolist())
    return obj


def save_explainability_summary(
    summary: Mapping[str, Any],
    output_path: Path = EXPLAINABILITY_OUTPUT_DIR / "explainability_summary.json",
) -> Path:
    """Persist an identifier-free JSON summary; refuses holdout claims or identifiers."""
    if summary.get("final_holdout_evaluated") is not False:
        raise ValueError("Summary must state final_holdout_evaluated = false.")
    if summary.get("data_scope") != "development_only":
        raise ValueError("Summary must state data_scope = 'development_only'.")
    leaked = FORBIDDEN_OUTPUT_KEYS & set(_all_keys(summary))
    if leaked:
        raise ValueError(f"Summary exposes forbidden fields: {sorted(leaked)}.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(_json_ready(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return output_path
