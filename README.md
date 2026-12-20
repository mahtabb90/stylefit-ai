# 👗 StyleFit AI

**Personalized Clothing Fit & Size Intelligence**

StyleFit AI is a full-stack machine learning product that predicts how a selected clothing size is likely to fit:

- Small
- Fit
- Large

The project combines data analysis, machine learning, explainability, customer insights and a modern full-stack product experience.

## Project status

🚧 Final model evaluation prepared, not yet executed

Completed: dataset audit, EDA, deterministic cleaning, leakage-safe preprocessing,
user-aware splitting, baseline evaluation, group-aware model comparison, advanced ML
experiments, and grouped-SHAP explainability. The leading production candidate is
**XGBoost (Balanced Sample Weights)**; Random Forest (Balanced) is the strongest
Macro-F1 benchmark. Final generalisation performance has **not** been established yet.

### Evaluation partition history (corrected)

A user-disjoint evaluation partition (38,471 rows, 21,441 users) is held out from all
model development since the model-comparison phase. It is **not pristine**:

- It was first created on 2026-08-03 in the baseline phase by
  `unseen_user_split(n_splits=5, random_state=42)`, the same deterministic split that
  model comparison later labelled "sealed".
- The full-dataset audit and EDA, and the baseline stratified random 80/20 split,
  included these rows.
- The baseline "Unseen User" benchmark evaluated the Dummy and unweighted Logistic
  Regression references on exactly this partition (`notebooks/02_baseline_models.ipynb`).

It was never used to train, select, tune or threshold any tree model. The locked
XGBoost configuration was declared in advance and selected by development-only,
user-disjoint cross-validation. The upcoming final evaluation is therefore the
**first holdout evaluation of the locked XGBoost candidate, with documented prior
baseline exposure**. Historical artifacts (for example
`reports/model_comparison/model_comparison_results.json`, which records
`final_holdout_evaluated: false` for that phase) are kept unchanged.

## Reproducible model comparison

Install the focused ML environment:

```bash
python3 -m pip install -r requirements-ml.txt
```

Run the full comparison from the project root:

```bash
python3 -m src.model_comparison
```

The command compares the existing dummy and unweighted logistic references with
balanced Logistic Regression, balanced Random Forest, and XGBoost using balanced
sample weights. The primary selection metric is mean Macro F1 across three
`StratifiedGroupKFold` folds. Results are written to `reports/model_comparison/`
and figures to `reports/figures/model_comparison/`.

No threshold tuning was performed; predictions use the argmax of the class scores.

## Final evaluation (one-shot, pre-registered)

The final evaluation is a single, explicitly approved step:

```bash
python3 -m src.final_evaluation --check                                 # verify protocol + locked config, no data access
python3 -m src.final_evaluation --confirm-sealed-holdout-evaluation    # the one-shot evaluation
```

- **Pre-registration:** `reports/final_evaluation/evaluation_protocol.json` fixes the
  locked XGBoost configuration, features, class order (small=0, fit=1, large=2),
  partition expectations, metrics, bootstrap settings (2,000 user-level resamples,
  seed 42, percentile 95% CI) and subgroup thresholds (n >= 1,000, small >= 100,
  large >= 100). The run aborts if the live configuration differs from it.
- **Integrity:** the original partition is reconstructed and verified through the
  development fingerprint, expected counts, zero user overlap, and complete, disjoint
  row coverage. The historical baseline "fit" share (0.737751) is supporting evidence only.
- **Training:** preprocessing and XGBoost are fitted on the development partition only,
  with balanced sample weights computed from development labels only. The holdout is
  transformed with the fitted pipeline and predicted once.
- **Metrics:** Macro F1 (primary); accuracy, balanced accuracy, weighted F1, Macro
  Average Precision (step-wise AP, not trapezoidal PR-AUC) and Macro ROC-AUC (OvR);
  per-class metrics and confusion matrices. The comparison against development CV uses
  CV mean and std alongside user-level bootstrap CIs, with no significance claims.
  Only the most-frequent Dummy (majority class from development labels) is used as a
  reference; no other model is evaluated.
- **Probabilities:** these are uncalibrated model scores from a model trained with
  balanced sample weights. Reliability is reported descriptively (log loss, Brier
  score, one-vs-rest reliability diagrams). No calibration model is fitted.
- **Repeat protection:** an exclusive lock (`final_evaluation.lock`) is acquired before
  any data is loaded and is never removed automatically. The summary is validated and
  published atomically and is never overwritten.
- **Interrupted runs:** the lock records the last stage reached and whether holdout data
  was loaded. A failed run is not retried. If holdout data had been loaded, the attempt
  counts as an exposure and must be documented before any explicitly approved rerun.
- **Reporting:** `notebooks/06_final_model_evaluation.ipynb` only reads the aggregate
  summary and regenerates figures in `reports/figures/final_evaluation/`. It cannot
  train a model or evaluate the holdout.

## Planned ML pipeline

Dataset audit → preprocessing → baselines → model comparison → advanced ML → explainability → final evaluation → customer insights → model export → FastAPI → React → deployment

## Dataset

The project uses the public Clothing Fit datasets published by UCSD:

- Rent the Runway
- ModCloth

Raw and processed datasets are excluded from this repository.

The active pipeline uses Rent the Runway only. ModCloth is reserved for a later,
explicit integration phase.
