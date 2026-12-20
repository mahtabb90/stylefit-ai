# 👗 StyleFit AI

**Personalized Clothing Fit & Size Intelligence**

StyleFit AI is an experimental, explainable clothing-fit prediction and analytics product. Its model estimates how a selected clothing size is likely to fit, as guidance rather than a guaranteed recommendation:

- Small
- Fit
- Large

The project combines data analysis, machine learning, explainability, customer insights and a modern full-stack product experience.

## Project status

✅ Final model evaluation completed (2026-12-20). The model is not production-ready.

Completed: dataset audit, EDA, deterministic cleaning, leakage-safe preprocessing,
user-aware splitting, baseline evaluation, group-aware model comparison, advanced ML
experiments, grouped-SHAP explainability, and the one-shot final evaluation of the
locked candidate, **XGBoost (Balanced Sample Weights)**. Random Forest (Balanced) is
the strongest Macro-F1 benchmark from development CV; it was not evaluated on the
final partition.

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
baseline exposure**. That evaluation has now been run once (see "Final evaluation
results"). Historical artifacts (for example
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

## Final evaluation results

The evaluation ran once, on 2026-12-20, at commit `b53828e`, with protocol hash
`3d042a12...6114`. It is the **first evaluation of the locked XGBoost candidate** on
38,471 rows from 21,441 previously unseen users. The partition itself had prior
baseline exposure (see above).

All 14 partition integrity checks passed. The model was fitted on 153,884
development rows.

| Metric | Development CV (mean ± std) | Final evaluation (95% user-bootstrap CI) |
|---|---|---|
| **Macro F1** (primary) | 0.3612 ± 0.0032 | **0.3613** (0.3557-0.3672) |
| Balanced Accuracy | 0.4768 ± 0.0014 | 0.4815 (0.4746-0.4886) |
| Macro Average Precision | 0.4208 ± 0.0023 | 0.4198 (0.4146-0.4256) |
| Recall small | 0.5705 ± 0.0071 | 0.5925 (0.5780-0.6070) |
| Recall large | 0.5166 ± 0.0056 | 0.5158 (0.5010-0.5312) |

Other final-evaluation metrics:

| Metric | Locked XGBoost | Dummy (most frequent) |
|---|---|---|
| Accuracy | 0.3935 | 0.7378 |
| Weighted F1 | 0.4287 | 0.6264 |
| Macro ROC-AUC (OvR) | 0.6397 | - |
| Multiclass log loss / Brier | 1.038 / 0.643 | - |

Per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| small | 0.218 | 0.593 | 0.318 | 5,149 |
| fit | 0.794 | 0.336 | 0.472 | 28,382 |
| large | 0.205 | 0.516 | 0.293 | 4,940 |

**Findings**

Metrics are rounded from the full-precision values in the summary; for example,
small-class F1 is 0.318493.

**Findings** (descriptive; no significance tests)

- **Generalisation:** performance on unseen users is close to development CV, and there
  is no evidence of a generalisation gap. For small-class recall, the final point
  estimate (0.5925) lies inside its own bootstrap interval (0.5780-0.6070), and the CV
  mean (0.5705) falls below that interval. Small-class recall was therefore observed to
  be somewhat higher on the final partition.
- **Warnings (`small` or `large` predictions):** 26,450 warnings were issued, for 68.8% of
  rentals, while 26.2% of rentals actually ran small or large. The aggregate confusion
  matrix breaks them down as:

  | Warning outcome | Count | Share of warnings |
  |---|---|---|
  | Correct direction (exact directional warning precision) | 5,599 | 21.2% |
  | False warning: the garment actually fit | 18,842 | 71.2% |
  | Real fit problem, wrong direction (small <-> large) | 2,009 | 7.6% |

  Per predicted class, a `small` warning is correct 21.8% of the time and a `large`
  warning 20.5% of the time, roughly 1.6x the base rates. The 18,842 false warnings
  equal 66.4% of all actual-fit rentals.
- **Scores are not probabilities:** scores for `small` and `large` are inflated
  (mean 0.33 vs prevalence 0.13) and scores for `fit` are deflated (0.35 vs 0.74).
  The scores rank outcomes but are not calibrated.
- **Subgroups:** in these aggregates, garment categories differ more than body types.
  Minority recall is low for gowns, for sheaths (large) and for tops (small). Missing
  weight is *associated with* lower observed performance (Macro F1 0.321 vs 0.369);
  this is not a causal finding. Similar aggregate metrics across body types do not
  establish fairness, and no fairness analysis was performed.

**Assessment:** the model is not production-ready as a sizing decision system. StyleFit
AI is positioned as an experimental, explainable clothing-fit prediction and analytics
product. It is suitable for a portfolio demo framed as fit *guidance*, with "Why this
fit?" explanations, clear disclaimers, and class scores shown as model scores rather
than confidence. It makes no claims of guaranteed sizing accuracy, calibrated customer
probabilities, reliable automatic size recommendations or reduced returns.

**Provenance note:** the immutable summary records commit `b53828e` with
`working_tree_dirty: true`. The reported explanation is that the run's own untracked
lock file already existed when the evaluation ran its internal `git status` check.
Supporting evidence:

- the pre-run check showed a clean tree;
- in the code, the lock is created before the summary is assembled;
- the lock timestamp precedes the summary timestamp.

The internal `git status` output was not recorded, so the explanation is consistent
with the evidence but not independently verified.

Full analysis: `notebooks/06_final_model_evaluation.ipynb`. Aggregate results:
`reports/final_evaluation/final_evaluation_summary.json`.

## Planned ML pipeline

Dataset audit → preprocessing → baselines → model comparison → advanced ML → explainability → final evaluation → customer insights → model export → FastAPI → React → deployment

## Dataset

The project uses the public Clothing Fit datasets published by UCSD:

- Rent the Runway
- ModCloth

Raw and processed datasets are excluded from this repository.

The active pipeline uses Rent the Runway only. ModCloth is reserved for a later,
explicit integration phase.
