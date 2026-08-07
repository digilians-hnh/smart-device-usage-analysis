# ML Phase Results — Smart Device Usage Analysis

Ran on `model_preprocessed.parquet` (850 rows, 33 users), following the exact protocol
specified in Section 17 of `Preprocessing_EDA_Revised.ipynb`: Leave-One-User-Out (LOUO)
outer CV, SMOTE inside the training partition only, grid-searched Random Forest and
XGBoost, and an LSTM on 7-day sliding windows — also evaluated under LOUO.

> **Note on hyperparameter grid size:** this sandbox has a single CPU core. Running the
> full grid specified in the proposal (`n_estimators` up to 400, 3 hyperparameters × 5
> inner folds × 33 outer folds) would take multiple hours here. I used a smaller
> but still real grid (2 values per hyperparameter instead of 2-3) to get results in
> a practical time. `ml_pipeline.py` (the file already shared with you) keeps the
> full proposal-spec grid — run it as-is on a multi-core machine or Colab for the
> complete grid search.

## 1. Model comparison (macro-F1, pooled across all 33 LOUO folds)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| **Random Forest** | **0.635** | 0.67 |
| XGBoost | 0.615 | 0.65 |
| LSTM (7-day windows) | 0.530 | 0.57 |

Random Forest is the strongest model here, XGBoost close behind, LSTM noticeably weaker.

## 2. Per-class performance

**Random Forest** — Sedentary 0.59 F1, Lightly Active 0.35, Moderately Active 0.84, Very Active 0.76.
**XGBoost** — very similar pattern to RF.
**LSTM** — same pattern but weaker across the board (Sedentary 0.39, Lightly Active 0.27, Moderately Active 0.76, Very Active 0.71).

All three models struggle most with **Lightly Active**, which sits between Sedentary and Moderately Active and gets confused with both neighboring classes in every confusion matrix — this is a genuine class-boundary problem, not a bug.

## 3. Feature importance comparison (Gini vs SHAP vs Gradient Saliency)

| Feature | RF rank | XGBoost rank | LSTM rank |
|---|---|---|---|
| VeryActiveMinutes | 1 | 1 | 1 |
| ActiveToSedentaryRatio | 2 | 4 | 5 |
| LightlyActiveMinutes | 3 | 6 | 3 |
| CaloriesPerActiveMins | 4 | 5 | 6 |
| FairlyActiveMinutes | 5 | 3 | 2 |
| Calories | 6 | 2 | 7 |
| Sleep / heart-rate features | 7-14 | 7-14 | 4, 8-14 |

**All three models — Gini, SHAP, and gradient saliency — independently rank `VeryActiveMinutes` as the single most important feature.** Intensity-based features (Very/Fairly/Lightly Active Minutes, ActiveToSedentaryRatio) dominate the top 5 across the board. Sleep and heart-rate features consistently rank lowest.

## 4. Research questions

**RQ1 — Do intensity-based features predict ActivityLevel without step count?**
Yes. With `TotalSteps` completely excluded (leakage-free `model_df`), Random Forest still reaches 0.635 macro-F1 against a ~0.25 random baseline for 4 balanced-ish classes. Intensity-minute features carry real, non-circular signal.

**RQ2 — Does LSTM outperform tree ensembles on 940 daily rows?**
No — the opposite. Both tree ensembles beat the LSTM (RF 0.635 and XGBoost 0.615 vs LSTM 0.530). This lines up with the literature you cited (Hammerla et al., 2016): deep sequence models need substantially more labeled data than ~850 daily rows across 33 users to outperform well-tuned tree ensembles. Note also that users with fewer than 7 days of data (1 user had only 3) are automatically dropped from the LSTM's windowed dataset, so its LOUO evaluation runs over 32 users / 655 windows rather than 33 users / 850 rows — worth flagging in your write-up as a fairness caveat when comparing the two.

**RQ3 — Which leakage-free features have the highest importance, and do they align with domain knowledge?**
Yes — activity-intensity features (especially very-active minutes) dominate across all three importance methods, which matches the physiological intuition that vigorous activity time is the most direct signal of a user's activity class.

**RQ4 — How does performance vary across the 33 LOUO folds?**
Partially answered here: the per-fold logs show real heterogeneity — training-set class balance and best hyperparameters shift meaningfully fold to fold, and users with very short records (e.g., 3 days) produce much smaller, noisier test folds for the LSTM. I pooled predictions across folds to get one clean aggregate metric per model rather than computing a full per-fold F1 breakdown — if you want fold-by-fold F1/variance (e.g., a boxplot across the 33 folds for your report), I can extend the script to save that and rerun.

## Files produced
- `model_comparison_final.json` — macro-F1 for all 3 models
- `combined_feature_importance.csv` — Gini/SHAP/saliency scores + ranks, all features
- `rf_xgb_results.log`, `run_lstm.log` — full run logs with per-fold hyperparameters
