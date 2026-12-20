"""Reporting tables and figures for the final evaluation (read-only).

Every function consumes the validated aggregate summary produced by the one-shot
evaluation. Nothing here trains a model, loads data or evaluates the holdout; this
module deliberately does not import ``src.final_evaluation``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.final_evaluation_schema import CLASS_ORDER
from src.model_comparison_visualization import PRIMARY, SECONDARY, _save, _style

ORANGE = "#E76F51"  # validated with PRIMARY/SECONDARY (CVD dE >= 8.8)
INK = "#2B2D42"
MUTED = "#6B7080"
GRID_GRAY = "#B8BCC8"


def _subtitle(ax: plt.Axes, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")


def _clean(ax: plt.Axes) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def partition_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    p = summary["partition"]
    return pd.DataFrame(
        {
            "rows": [p["development_rows"], p["holdout_rows"]],
            "unique_users": [p["development_unique_users"], p["holdout_unique_users"]],
        },
        index=["Development (training)", "Final evaluation partition"],
    )


def integrity_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    checks = summary["partition"]["integrity_checks"]
    return pd.DataFrame({"passed": list(checks.values())}, index=list(checks.keys()))


def overall_metrics_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    overall = summary["metrics"]["overall"]
    probability = summary["metrics"]["probability"]
    dummy = summary["reference_dummy"]["overall"]
    rows = {
        "Macro F1 (primary)": (overall["macro_f1"], dummy["macro_f1"]),
        "Accuracy": (overall["accuracy"], dummy["accuracy"]),
        "Balanced Accuracy": (overall["balanced_accuracy"], dummy["balanced_accuracy"]),
        "Weighted F1": (overall["weighted_f1"], dummy["weighted_f1"]),
        "Macro Average Precision": (probability["macro_average_precision"], np.nan),
        "Macro ROC-AUC (OvR)": (probability["macro_roc_auc_ovr"], np.nan),
        "Macro trapezoidal PR-AUC (reference only)": (probability["macro_trapezoidal_pr_auc"], np.nan),
        "Multiclass log loss (lower is better)": (probability["log_loss"], np.nan),
        "Multiclass Brier score (lower is better)": (probability["brier_multiclass"], np.nan),
    }
    return pd.DataFrame(rows, index=["XGBoost (locked)", "Dummy (most frequent)"]).T


def per_class_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    per_class = summary["metrics"]["per_class"]
    columns = ["precision", "recall", "f1", "support", "average_precision", "roc_auc_ovr", "trapezoidal_pr_auc"]
    return pd.DataFrame({name: [per_class[name][c] for c in columns] for name in CLASS_ORDER}, index=columns).T


def cv_comparison_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(summary["cv_comparison"]).set_index("display_name")
    return frame[
        ["cv_mean", "cv_std", "holdout", "difference", "absolute_difference",
         "holdout_ci_lower", "holdout_ci_upper", "cv_mean_inside_holdout_ci", "within_cv_mean_plus_minus_2_std"]
    ]


def confusion_tables(summary: Mapping[str, Any]) -> Dict[str, pd.DataFrame]:
    matrix = summary["confusion_matrix"]
    index = [f"actual {c}" for c in CLASS_ORDER]
    columns = [f"predicted {c}" for c in CLASS_ORDER]
    return {
        "counts": pd.DataFrame(matrix["counts"], index=index, columns=columns),
        "row_normalized": pd.DataFrame(matrix["row_normalized"], index=index, columns=columns),
    }


def error_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(summary["error_analysis"]["cells"]).set_index(["actual", "predicted"])


def when_predicted_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(summary["error_analysis"]["when_predicted"]).T


def reliability_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    per_class = summary["reliability"]["per_class"]
    probability = summary["metrics"]["probability"]["per_class"]
    return pd.DataFrame(
        {
            name: {
                "prevalence": probability[name]["prevalence"],
                "mean_predicted_score": probability[name]["mean_predicted_score"],
                "brier_ovr": probability[name]["brier_ovr"],
                "expected_calibration_error": per_class[name]["expected_calibration_error"],
                "max_calibration_gap": per_class[name]["max_calibration_gap"],
            }
            for name in CLASS_ORDER
        }
    ).T


def subgroup_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(summary["subgroups"]["groups"]).set_index(["dimension", "group"])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_cv_vs_holdout(summary: Mapping[str, Any], output_path: Path) -> Path:
    """CV mean +/- 1 std (3 development folds) next to holdout value with bootstrap CI."""
    _style()
    rows = summary["cv_comparison"][::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, row in enumerate(rows):
        ax.errorbar(row["cv_mean"], i + 0.12, xerr=row["cv_std"], fmt="o", color=PRIMARY, markersize=8,
                    capsize=3, label="Development CV: mean +/- 1 std (3 user-disjoint folds)" if i == 0 else None)
        ax.errorbar(row["holdout"], i - 0.12,
                    xerr=[[row["holdout"] - row["holdout_ci_lower"]], [row["holdout_ci_upper"] - row["holdout"]]],
                    fmt="D", color=SECONDARY, markersize=7, capsize=3,
                    label="Final evaluation: value with 95% user-bootstrap CI" if i == 0 else None)
        ax.text(max(row["cv_mean"] + row["cv_std"], row["holdout_ci_upper"]) + 0.01, i,
                f"diff {row['difference']:+.4f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [r["display_name"] for r in rows])
    ax.set_xlabel("Metric value")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=8.5)
    ax.set_title("Development CV vs final evaluation (locked XGBoost)", loc="left", pad=22)
    _subtitle(ax, "CV std and bootstrap CI measure different things; no significance test is implied")
    _clean(ax)
    return _save(fig, output_path)


def plot_confusion_matrix(summary: Mapping[str, Any], output_path: Path) -> Path:
    _style()
    matrix = summary["confusion_matrix"]
    normalised = np.asarray(matrix["row_normalized"])
    counts = np.asarray(matrix["counts"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(normalised, cmap="Purples", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{normalised[i, j]:.1%}\n(n={counts[i, j]:,})", ha="center", va="center",
                    fontsize=10, color="white" if normalised[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), [f"pred. {c}" for c in CLASS_ORDER])
    ax.set_yticks(range(3), [f"actual {c}" for c in CLASS_ORDER])
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Share of actual class (row-normalised)")
    ax.set_title("Final evaluation confusion matrix", loc="left", pad=22)
    _subtitle(ax, f"Locked XGBoost | n={counts.sum():,} rows")
    return _save(fig, output_path)


def plot_per_class_metrics(summary: Mapping[str, Any], output_path: Path) -> Path:
    _style()
    per_class = summary["metrics"]["per_class"]
    metrics = [("precision", "Precision", PRIMARY), ("recall", "Recall", SECONDARY), ("f1", "F1", ORANGE)]
    x = np.arange(len(CLASS_ORDER))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for offset, (key, label, color) in zip((-width, 0, width), metrics):
        values = [per_class[c][key] for c in CLASS_ORDER]
        bars = ax.bar(x + offset, values, width - 0.02, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [f"{c}\n(support {per_class[c]['support']:,})" for c in CLASS_ORDER])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_title("Per-class precision, recall and F1 (final evaluation)", loc="left", pad=22)
    _subtitle(ax, "Decision rule: argmax of uncalibrated class scores; no threshold tuning")
    _clean(ax)
    return _save(fig, output_path)


def plot_minority_pr_curves(summary: Mapping[str, Any], output_path: Path) -> Path:
    _style()
    curves = summary["curves"]["precision_recall"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, name, color in zip(axes, ("small", "large"), (ORANGE, SECONDARY)):
        curve = curves[name]
        ax.plot(curve["recall"], curve["precision"], color=color, linewidth=2,
                label=f"AP {curve['average_precision']:.3f} | trapezoidal {curve['trapezoidal_pr_auc']:.3f}")
        ax.axhline(curve["prevalence"], color=GRID_GRAY, linestyle="--", linewidth=1.5,
                   label=f"No-skill baseline (prevalence {curve['prevalence']:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Recall")
        ax.set_title(f"Class: {name}", loc="left")
        ax.legend(frameon=False, loc="upper right", fontsize=8.5)
        _clean(ax)
    axes[0].set_ylabel("Precision (interpolated)")
    fig.suptitle("Precision-recall for the minority classes (final evaluation)", x=0.01, y=0.99, ha="left", va="top", fontweight="bold")
    fig.text(0.01, 0.915, "AP = step-wise Average Precision from full predictions; curve drawn on a 101-point recall grid",
             fontsize=9, color=MUTED, va="top")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.8, bottom=0.12, wspace=0.08)
    return _save(fig, output_path)


def plot_reliability(summary: Mapping[str, Any], output_path: Path) -> Path:
    """One-vs-rest reliability diagrams with bin counts in a separate panel (no dual axis)."""
    _style()
    per_class = summary["reliability"]["per_class"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    for column, name in enumerate(CLASS_ORDER):
        bins = per_class[name]["bins"]
        filled = [b for b in bins if b["count"]]
        top, bottom = axes[0, column], axes[1, column]
        top.plot([0, 1], [0, 1], color=GRID_GRAY, linestyle="--", linewidth=1.5, label="Perfect reliability")
        top.plot([b["mean_predicted_score"] for b in filled], [b["observed_frequency"] for b in filled],
                 color=PRIMARY, marker="o", markersize=7, linewidth=2, markeredgecolor="white", label="Observed")
        top.set_xlim(0, 1)
        top.set_ylim(0, 1)
        top.set_title(f"Class: {name} | ECE {per_class[name]['expected_calibration_error']:.3f}", loc="left")
        _clean(top)
        centers = [(b["lower"] + b["upper"]) / 2 for b in bins]
        bottom.bar(centers, [b["count"] for b in bins], width=0.09, color=SECONDARY)
        bottom.set_xlabel(f"Model score for '{name}'")
        _clean(bottom)
    axes[0, 0].set_ylabel("Observed frequency")
    axes[1, 0].set_ylabel("Rows per bin")
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle("Probability reliability (one-vs-rest, 10 equal-width bins)", x=0.01, y=0.99, ha="left", va="top", fontweight="bold")
    fig.text(0.01, 0.94, "Uncalibrated model scores from balanced sample weights - not real-world confidence",
             fontsize=9, color=MUTED, va="top")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.09, wspace=0.12, hspace=0.12)
    return _save(fig, output_path)


def plot_subgroups(summary: Mapping[str, Any], output_path: Path) -> Path:
    """Macro F1 and minority recall for sufficiently sized subgroups (n labelled)."""
    _style()
    groups: List[Dict[str, Any]] = [g for g in summary["subgroups"]["groups"] if g["sufficient"]]
    excluded = len(summary["subgroups"]["groups"]) - len(groups)
    overall = summary["metrics"]
    reference = {
        "macro_f1": overall["overall"]["macro_f1"],
        "recall_small": overall["per_class"]["small"]["recall"],
        "recall_large": overall["per_class"]["large"]["recall"],
    }
    height = max(3.8, 0.42 * len(groups) + 2.2)
    fig, axes = plt.subplots(1, 3, figsize=(13, height), sharey=True)
    labels = [f"{g['dimension']}: {g['group']} (n={g['n']:,})" for g in groups][::-1]
    y = np.arange(len(groups))
    for ax, (key, title, color) in zip(
        axes, (("macro_f1", "Macro F1", PRIMARY), ("recall_small", "Recall (small)", ORANGE), ("recall_large", "Recall (large)", SECONDARY))
    ):
        values = [g[key] for g in groups][::-1]
        ax.axvline(reference[key], color=GRID_GRAY, linestyle="--", linewidth=1.5, zorder=2)
        ax.scatter(values, y, color=color, s=55, edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", "0.25", "0.50", "0.75"])
        ax.set_ylim(-0.6, len(groups) - 0.4)
        _clean(ax)
    axes[0].set_yticks(y, labels, fontsize=8.5)
    settings = summary["subgroups"]["settings"]
    fig.suptitle("Descriptive subgroup performance (final evaluation)", x=0.01, y=1 - 0.12 / height, ha="left", va="top", fontweight="bold")
    fig.text(0.01, 1 - 0.5 / height,
             f"Dashed line = all final-evaluation rows. Shown: n >= {settings['min_rows']:,}, small >= {settings['min_small']}, "
             f"large >= {settings['min_large']}; {excluded} group(s) below thresholds omitted. Not used for tuning.",
             fontsize=9, color=MUTED, va="top")
    fig.subplots_adjust(left=0.27, right=0.99, top=1 - 1.15 / height, bottom=0.6 / height, wspace=0.1)
    return _save(fig, output_path)


FIGURE_FUNCTIONS = {
    "01_cv_vs_final_evaluation.png": plot_cv_vs_holdout,
    "02_confusion_matrix_normalized.png": plot_confusion_matrix,
    "03_per_class_metrics.png": plot_per_class_metrics,
    "04_minority_precision_recall_curves.png": plot_minority_pr_curves,
    "05_probability_reliability.png": plot_reliability,
    "06_subgroup_performance.png": plot_subgroups,
}


def save_all_figures(summary: Mapping[str, Any], figures_dir: Path) -> List[Path]:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [function(summary, figures_dir / name) for name, function in FIGURE_FUNCTIONS.items()]
