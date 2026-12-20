"""Reporting figures for the StyleFit AI explainability phase.

All figures use unit-free shares where models are compared, because Random
Forest SHAP values are in probability units and XGBoost values in log-odds.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import CLASS_ORDER
from src.explainability import GROUP_DISPLAY_NAMES, GROUP_KEYS
from src.model_comparison_visualization import PRIMARY, SECONDARY, _save, _style

RF_COLOR = PRIMARY  # validated pair: purple / teal (CVD dE 19.9)
XGB_COLOR = SECONDARY
INK = "#2B2D42"
MUTED = "#6B7080"
MODEL_COLORS = {"Random Forest": RF_COLOR, "XGBoost": XGB_COLOR}


def _subtitle(ax: plt.Axes, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")


def _clean_axes(ax: plt.Axes, axis: str = "x") -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y" if axis == "x" else "x", visible=False)


def plot_global_importance(
    importance: pd.DataFrame,
    model_label: str,
    output_path: Path,
    n_rows: int,
    units: str,
) -> Path:
    """Grouped global SHAP importance (share of total) for one model."""
    _style()
    ordered = importance.sort_values("share")
    color = MODEL_COLORS[model_label]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(ordered["display_name"], ordered["share"], color=color, height=0.6)
    for bar, share in zip(bars, ordered["share"]):
        ax.text(
            bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2,
            f"{share:.1%}", va="center", fontsize=9, color=INK,
        )
    ax.set_xlim(0, ordered["share"].max() * 1.18)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of total grouped importance")
    ax.set_title(f"{model_label}: which inputs influenced the model output most", loc="left", pad=22)
    _subtitle(
        ax,
        f"mean |grouped SHAP| summed over small/fit/large ({units}) | "
        f"development sample, n={n_rows:,}",
    )
    _clean_axes(ax)
    return _save(fig, output_path)


def plot_class_importance(
    rf_shares: pd.DataFrame,
    xgb_shares: pd.DataFrame,
    output_path: Path,
    n_rows: int,
) -> Path:
    """Class-specific grouped importance (share within class) for both models."""
    _style()
    order = (rf_shares[CLASS_ORDER].mean(axis=1) + xgb_shares[CLASS_ORDER].mean(axis=1)).sort_values().index
    labels = [GROUP_DISPLAY_NAMES[k] for k in order]
    y = np.arange(len(order))
    height = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    max_value = max(rf_shares[CLASS_ORDER].values.max(), xgb_shares[CLASS_ORDER].values.max())
    for ax, class_name in zip(axes, CLASS_ORDER):
        ax.barh(y + height / 2 + 0.01, rf_shares.loc[order, class_name], height, color=RF_COLOR, label="Random Forest")
        ax.barh(y - height / 2 - 0.01, xgb_shares.loc[order, class_name], height, color=XGB_COLOR, label="XGBoost")
        ax.set_title(f"Class: {class_name}", loc="left")
        ax.set_xlim(0, max_value * 1.1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        _clean_axes(ax)
    axes[0].set_yticks(y, labels)
    axes[1].set_xlabel("Share of class-specific grouped importance")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 0.985))
    fig.suptitle(
        "Do important inputs differ between small, fit and large?",
        x=0.01, y=0.975, ha="left", va="top", fontweight="bold",
    )
    fig.text(
        0.01, 0.915,
        f"mean |grouped SHAP| for each class, normalised within model and class | development sample, n={n_rows:,}",
        fontsize=9, color=MUTED, va="top",
    )
    # Explicit margins instead of tight_layout, which reserved extra space for the suptitle.
    fig.subplots_adjust(left=0.105, right=0.99, top=0.83, bottom=0.11, wspace=0.08)
    return _save(fig, output_path)


def plot_importance_consistency(
    rf_importance: pd.DataFrame,
    xgb_importance: pd.DataFrame,
    consistency: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Rank slope chart comparing grouped global importance between models."""
    _style()
    rf_rank = rf_importance["share"].rank(ascending=False, method="first")
    xgb_rank = xgb_importance["share"].rank(ascending=False, method="first")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for key in GROUP_KEYS:
        moved = abs(rf_rank[key] - xgb_rank[key]) >= 2
        ax.plot(
            [0, 1], [rf_rank[key], xgb_rank[key]],
            color="#E76F51" if moved else "#B8BCC8", linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, zorder=3,
        )
        name = GROUP_DISPLAY_NAMES[key]
        ax.text(-0.04, rf_rank[key], f"{name}  {rf_importance.loc[key, 'share']:.0%}", ha="right", va="center", fontsize=9, color=INK)
        ax.text(1.04, xgb_rank[key], f"{xgb_importance.loc[key, 'share']:.0%}  {name}", ha="left", va="center", fontsize=9, color=INK)
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(len(GROUP_KEYS) + 0.6, 0.4)
    ax.set_xticks([0, 1], ["Random Forest", "XGBoost"], fontweight="bold")
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Do Random Forest and XGBoost rely on similar signals?", loc="left", pad=22)
    _subtitle(
        ax,
        f"Rank of grouped global importance (1 = most important) | Spearman rho = "
        f"{consistency['spearman_share']:.2f} | orange = rank shift >= 2",
    )
    return _save(fig, output_path)


def plot_local_explanations(examples: List[Dict[str, Any]], output_path: Path) -> Path:
    """2x2 panel: signed grouped contributions toward the predicted class, both models.

    Each example dict needs: title, subtitle, rf (Series of signed shares by group
    key), xgb (Series), inputs (Mapping group key -> human-readable value).
    """
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
    limit = max(max(ex["rf"].abs().max(), ex["xgb"].abs().max()) for ex in examples) * 1.15
    height = 0.38
    for ax, example in zip(axes.ravel(), examples):
        order = (example["rf"].abs() + example["xgb"].abs()).sort_values().index
        y = np.arange(len(order))
        ax.barh(y + height / 2 + 0.01, example["rf"].loc[order], height, color=RF_COLOR, label="Random Forest")
        ax.barh(y - height / 2 - 0.01, example["xgb"].loc[order], height, color=XGB_COLOR, label="XGBoost")
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_yticks(y, [f"{GROUP_DISPLAY_NAMES[k]}: {example['inputs'][k]}" for k in order], fontsize=8.5)
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0%}" if v else "0"))
        ax.set_title(example["title"], loc="left", fontsize=10.5, pad=20)
        _subtitle(ax, example["subtitle"])
        ax.text(0.99, 0.02, "supports prediction ->", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
        ax.text(0.01, 0.02, "<- pushes against", transform=ax.transAxes, ha="left", fontsize=8, color=MUTED)
        _clean_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(
        "Why did the models predict this fit? Real out-of-fold development examples",
        x=0.01, ha="left", fontweight="bold",
    )
    fig.text(
        0.01, 0.955,
        "Signed share of grouped SHAP toward the predicted class (unit-free; bars within a model sum to 100% in absolute value). "
        "Associations, not causes.",
        fontsize=9, color=MUTED,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, output_path)


def plot_permutation_importance(
    rf_perm: pd.DataFrame,
    xgb_perm: pd.DataFrame,
    output_path: Path,
    n_rows: int,
) -> Path:
    """Grouped permutation importance (Macro F1 drop) for both models."""
    _style()
    order = (rf_perm["macro_f1_drop_mean"] + xgb_perm["macro_f1_drop_mean"]).sort_values().index
    y = np.arange(len(order))
    height = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.barh(
        y + height / 2 + 0.01, rf_perm.loc[order, "macro_f1_drop_mean"], height,
        xerr=rf_perm.loc[order, "macro_f1_drop_std"], color=RF_COLOR, label="Random Forest",
        error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 2},
    )
    ax.barh(
        y - height / 2 - 0.01, xgb_perm.loc[order, "macro_f1_drop_mean"], height,
        xerr=xgb_perm.loc[order, "macro_f1_drop_std"], color=XGB_COLOR, label="XGBoost",
        error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 2},
    )
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(y, [GROUP_DISPLAY_NAMES[k] for k in order])
    ax.set_xlabel("Macro F1 drop after shuffling the input (higher = model depends on it more)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Sanity check: grouped permutation importance", loc="left", pad=22)
    _subtitle(
        ax,
        f"Fold-1 user-disjoint validation subset, n={n_rows:,}, 5 repeats, mean +/- std | "
        "measures performance loss, not SHAP attribution",
    )
    _clean_axes(ax)
    return _save(fig, output_path)
