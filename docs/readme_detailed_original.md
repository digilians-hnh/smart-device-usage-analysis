# Smart Device Usage Analysis
### Activity Classification & Predictive Modeling Using FitBit Fitness Tracker Data

**Course:** AI Tools
**Dataset:** FitBit Fitness Tracker Data (Kaggle – Mobius)
**Reference notebook:** *Smart Device Usage Analysis* – Jose Santibanez

---

## 1. Overview

This project builds a **leakage-free, subject-independent** machine learning pipeline that classifies a user's daily activity level (`ActivityLevel`) from FitBit wearable signals — **without using step count**, which is the variable the label itself is derived from. Three model families (Random Forest, XGBoost, and an LSTM sequence model) are compared under an identical **Leave-One-User-Out (LOUO)** cross-validation protocol, and a secondary regression task predicts daily `Calories`.

The notebook is organized in two parts:
1. A preprocessing/EDA phase (data cleaning → feature engineering → leakage verification → exploratory analysis).
2. A machine learning phase (LOUO training, evaluation, interpretability, and a regression sub-task) built on the leakage-free output of part 1.

## 2. Research Questions

| RQ | Question |
|----|----------|
| RQ1 | Can leakage-free intensity/sleep/heart-rate features classify daily activity level without step count? |
| RQ2 | Does the LSTM outperform tree-based ensembles under an identical LOUO protocol? |
| RQ3 | Do Gini importance (Random Forest), SHAP values (XGBoost), and gradient saliency (LSTM) agree on which features matter? |
| RQ4 | How much does performance vary across the individual LOUO test folds? |

## 3. Dataset

- **Source:** FitBit Fitness Tracker Data, Kaggle (Mobius), collected via Amazon Mechanical Turk.
- **Raw files used:** `dailyActivity_merged.csv`, `dailyCalories_merged.csv`, `dailySteps_merged.csv`, `sleepDay_merged.csv`, `heartrate_seconds_merged.csv`, `hourlySteps_merged.csv`, `hourlyCalories_merged.csv`, `weightLogInfo_merged.csv`.
- **Final analytical dataset:** 850 daily records across **33 users** (2016-04-12 to 2016-05-12), after a wear-time filter and a zero-step exclusion.
- **Target (classification):** `ActivityLevel` — 4 classes (Sedentary, Lightly Active, Moderately Active, Very Active), derived from `TotalSteps` via WHO/CDC thresholds.
- **Target (regression):** `Calories` (daily device-estimated calorie expenditure).

## 4. Data Leakage Prevention

`ActivityLevel` is derived directly from `TotalSteps`, so `TotalSteps` and every step-derived distance column are excluded from all models. This is enforced through a **two-dataframe architecture** (`master_df` for EDA, `model_df` for modelling) and **three independent leakage checks** (Stage A – whitelist definition, Stage B – `model_df` columns, Stage C – re-verification inside the ML notebook). See `DOCUMENTATION.md` Section 6 for details.

## 5. Validation Strategy

All models are evaluated with **Leave-One-User-Out (LOUO) cross-validation**: for each of the 33 users, the model trains on the other 32 users and is tested only on the held-out user's own days. This directly measures how well the model generalizes to a **brand-new user it has never seen** — the realistic deployment scenario for a wearable app — rather than the optimistic estimate a random row-wise split would give. Random Forest and XGBoost run the full 33 folds; the LSTM runs 30 folds (3 users produce no usable 7-day sequence).

## 6. Models

| Model | Task | Folds | Headline result (mean-of-folds macro-F1) |
|---|---|---|---|
| Random Forest | Classification (`ActivityLevel`) | 33 | **0.518 ± 0.192** |
| XGBoost | Classification (`ActivityLevel`) | 33 | 0.499 ± 0.177 |
| LSTM (7-day sequences) | Classification (`ActivityLevel`) | 30 | 0.384 ± 0.221 |
| Random Forest Regressor | Regression (`Calories`) | 33 | RMSE 315.5 (naive baseline: 624.1) |
| XGBoost Regressor | Regression (`Calories`) | 33 | RMSE 223.4 (naive baseline: 624.1) |

Random Forest and XGBoost are statistically indistinguishable from each other (paired Wilcoxon, p = 0.405) but both **significantly outperform the LSTM** (p = 0.014 and p = 0.031 respectively, on a matched 30-user comparison).

## 7. Key Findings

- Leakage-free intensity, sleep, and heart-rate features classify daily activity level well above chance (RQ1), but performance caps around macro-F1 ≈ 0.52 — the "Moderately Active" class is consistently the hardest (F1 ≈ 0.35–0.37), and confusions are ordinal (adjacent classes get mixed up, not distant ones).
- Tree ensembles clearly beat the LSTM on this cohort size (RQ2), consistent with known results that gradient-boosted/tree models tend to outperform deep learning on small tabular datasets.
- `VeryActiveMinutes` is ranked the single most important feature by **all three** interpretability methods (Gini, SHAP, gradient saliency) with no exceptions (RQ3); agreement is strongest between the two tree ensembles (Spearman ρ = 0.859).
- Removing `Calories` from the classifier's inputs makes **no significant difference** (p = 0.719) — its predictive signal is redundant with the intensity-minute features.
- Regression R² is **negative** for both regressors under LOUO — this is expected and explained in `DOCUMENTATION.md` Section 10, not a modelling failure: both regressors clearly beat a naive global-mean baseline on RMSE (XGBoost cuts RMSE by ≈64%).

## 8. Repository Structure

See `DOCUMENTATION.md` Section 14 for the full project structure.

## 9. Documents in This Deliverable

- **`README.md`** — this file.
- **`DOCUMENTATION.md`** — full technical documentation (methodology, EDA, preprocessing, leakage prevention, validation, models, results, discussion, limitations).
- **`EXECUTIVE_SUMMARY.md`** — short portfolio/LinkedIn-style summary.

## 10. Known Limitations (flagged, not glossed over)

- No ROC-AUC is computed anywhere in the notebook for the classification task — only accuracy, precision, recall, and macro-F1.
- Two internal numeric inconsistencies exist between narrative text and actual code output (heart-rate correlation values in the EDA section, and Random Forest regressor importance percentages in the feature-importance section). Both are documented explicitly in `DOCUMENTATION.md` Section 4 and Section 8 rather than silently resolved.
- The cohort is small (33 users, 850 records), which produces high fold-to-fold variance (std of macro-F1 up to ±0.22).
