# Smart Device Usage Analysis
## Activity Classification & Predictive Modeling Using FitBit Fitness Tracker Data
### Full Technical Documentation

**Course:** AI Tools
**Dataset:** FitBit Fitness Tracker Data (Kaggle – Mobius)
**Reference notebook:** *Smart Device Usage Analysis* – Jose Santibanez
**Source notebook analyzed:** `EDA_and_models_revised (2).ipynb` (266 cells: 139 markdown, 127 code)

> **Methodology note:** This document was produced by reading the submitted notebook cell by cell, including printed outputs. Every number, table, and finding below is taken directly from the notebook's own executed output or its markdown commentary. Where the notebook itself contains an internal inconsistency (narrative text disagreeing with the code's printed output), both values are reported and the discrepancy is flagged rather than silently resolved. Nothing not present in the notebook has been added.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Dataset](#3-dataset)
4. [Exploratory Data Analysis (EDA)](#4-exploratory-data-analysis-eda)
5. [Data Preprocessing](#5-data-preprocessing)
6. [Data Leakage Prevention](#6-data-leakage-prevention)
7. [Validation Strategy](#7-validation-strategy)
8. [Machine Learning Models](#8-machine-learning-models)
9. [Evaluation Metrics](#9-evaluation-metrics)
10. [Results](#10-results)
11. [Discussion](#11-discussion)
12. [Challenges](#12-challenges)
13. [Future Improvements](#13-future-improvements)
14. [Project Structure](#14-project-structure)
15. [Conclusion](#15-conclusion)

---

## 1. Project Overview

### 1.1 Purpose

The project analyzes FitBit fitness-tracker data to classify a user's daily **activity level** (`ActivityLevel`, a 4-class label) from wearable-device signals, and secondarily to predict daily **Calories** burned. The central methodological constraint is that the classification label is itself derived from step count, so the entire pipeline is built around **excluding step count and every step-derived feature from the models** while still achieving useful predictive performance from the remaining signals (activity-intensity minutes, sleep, heart rate, and engineered behavioral ratios).

### 1.2 Problem Statement

A consumer wearable app that wants to classify a user's daily activity level cannot always rely on step count alone (e.g., step sensors can be unreliable, or a design goal may be to see whether *other* signals — intensity minutes, sleep, heart rate — carry the same information independently). This project asks: **can a model built only from intensity, sleep, and heart-rate signals reproduce a WHO/CDC step-based activity classification, without ever seeing the steps that defined the label?**

### 1.3 Business / Practical Motivation

Wearable and fitness-app providers use activity-level classification to personalize coaching, set goals, and flag inactivity risk. A model that works without step count would be useful wherever step data is missing, noisy, or intentionally withheld (e.g., cross-device consistency, sensor fallback, or privacy-preserving feature sets), and the leakage-free design provides methodological rigor that a naive "predict the label from the feature that defines it" pipeline would lack.

---

## 2. Objectives

As stated in the notebook's introduction:

1. Derive a four-class `ActivityLevel` label from daily step counts using WHO/CDC thresholds.
2. Build a **leakage-free** feature set from intensity minutes, sleep, heart rate, and behavioral ratios — explicitly excluding step count and all step-derived distances.
3. Compare **Random Forest**, **XGBoost**, and **LSTM** classifiers under an identical **Leave-One-User-Out (LOUO)** cross-validation protocol.
4. Interpret feature-importance patterns (Gini, SHAP, gradient saliency) and compare them to domain knowledge about physical activity.

### Research Questions and Expected Outcomes

| RQ | Question | Answered by |
|----|----------|-------------|
| RQ1 | Do intensity-based features predict `ActivityLevel` without step count? | All three classifiers |
| RQ2 | Does the LSTM outperform tree ensembles on this cohort size? | Model comparison |
| RQ3 | Which leakage-free features have the highest importance? | Gini + SHAP + gradient saliency |
| RQ4 | How does performance vary across the LOUO folds? | Fold-level metrics |

---

## 3. Dataset

### 3.1 Description

The FitBit Fitness Tracker Data (Kaggle, distributed by user "Mobius") consists of personal fitness-tracker data from consenting FitBit users, covering **one month** (2016-04-12 to 2016-05-12 in the final cleaned dataset).

The following raw CSV files were loaded and used in the pipeline:

| File | Raw shape | Role |
|---|---|---|
| `dailyActivity_merged.csv` | 940 × 15 | Base table: steps, distances, intensity minutes, calories |
| `dailyCalories_merged.csv` | — | Loaded, cross-checked against `dailyActivity_merged` |
| `dailySteps_merged.csv` | — | Loaded, cross-checked against `dailyActivity_merged` |
| `sleepDay_merged.csv` | 413 × 5 | Sleep records (3 duplicate rows found and removed) |
| `heartrate_seconds_merged.csv` | 2,483,658 × 3 | Per-second heart rate, 14 users; aggregated to daily level |
| `hourlySteps_merged.csv`, `hourlyCalories_merged.csv` | — | Used only for hourly/temporal EDA plots, not merged into the modelling table |
| `weightLogInfo_merged.csv` | 67 × 8 | Weight/BMI log; only 8 of the 33 users have any entry |

The notebook's file-discovery cell (`glob("*.csv")`) also detected several minute-level and intensity files in the working directory (`dailyIntensities_merged.csv`, `minuteStepsWide_merged.csv`, `minuteCaloriesWide_merged.csv`, `minuteIntensitiesWide_merged.csv`, `minuteStepsNarrow_merged.csv`, `minuteIntensitiesNarrow_merged.csv`, `minuteCaloriesNarrow_merged.csv`, `minuteMETsNarrow_merged.csv`, `minuteSleep_merged.csv`, `hourlyIntensities_merged.csv`). These were scanned for datetime-column detection only; **none of them are loaded into the analytical pipeline or used as features.**

### 3.2 Number of Users and Records

- **33 unique users** in the final dataset.
- **850 daily records** in the final dataset (`master_df` / `model_df`), down from 940 raw daily-activity records:
  - 940 → **925** after the wear-time filter (removed 15 records logging < 600 total minutes).
  - 925 → **850** after the zero-step exclusion (removed 75 records with `TotalSteps = 0`).
- Records per user range from **3 to 31**, mean **25.8** — a substantial imbalance in how much data each user contributes, which matters for LOUO fold sizes (Section 7).

### 3.3 Features

**All columns present in `master_df` after feature engineering (33 columns)** include the original activity, sleep, and heart-rate columns; step-derived distance columns (retained for EDA only); engineered ratios; binary data-availability flags; temporal columns (`DayOfWeek`, `Month`); and grouping columns (`SleepCategory`, `StepCategory` in Appendix A, `ActivityLevel`).

**The approved, leakage-free predictor whitelist (`CLASSIFICATION_PREDICTORS`, 17 features)** used as the authoritative source for modelling inputs:

| Group | Features |
|---|---|
| Activity intensity | `VeryActiveMinutes`, `FairlyActiveMinutes`, `LightlyActiveMinutes`, `SedentaryMinutes` |
| Calorie estimate | `Calories` |
| Sleep | `TotalMinutesAsleep`, `TotalTimeInBed`, `HasSleepData`, `SleepEfficiency` |
| Engineered ratios | `ActiveToSedentaryRatio`, `CaloriesPerActiveMins` |
| Heart rate | `AvgHeartRate`, `MaxHeartRate`, `HasHRData`, `DailyHeartRateRange` |
| Anthropometric | `BMI`, `HasWeightData` |

For the actual classifier/regressor training in the ML notebook, the three binary completeness flags (`HasSleepData`, `HasHRData`, `HasWeightData`) are excluded from the model input, leaving **14 features** (`features_clf`) for classification and **13 features** for the regression sub-task (`Calories` also removed, since it is the regression target).

### 3.4 Target Variables

- **Classification target — `ActivityLevel`** (4 ordered classes), derived from `TotalSteps` using WHO/CDC step-count thresholds:

  | ActivityLevel | TotalSteps | Clinical interpretation |
  |---|---|---|
  | Sedentary | < 5,000 | High metabolic/cardiovascular risk |
  | Lightly Active | 5,000 – 7,499 | Below WHO guidelines |
  | Moderately Active | 7,500 – 9,999 | Approaching WHO recommendation |
  | Very Active | ≥ 10,000 | Meets or exceeds general guidelines |

  Final class distribution (850 records, 0 unlabeled): **Sedentary 213, Lightly Active 171, Moderately Active 163, Very Active 303.**

- **Regression target — `Calories`** (continuous, device-estimated daily calorie expenditure). Range: 1,002–4,900, mean 2,380.8, std 686.5.

---

## 4. Exploratory Data Analysis (EDA)

### 4.1 Initial Dataset Statistics

A first-pass file-level scan (rows, columns, missing values, duplicates) found the datasets generally clean: `dailyActivity`, `dailyCalories`, and `dailySteps` each had 940 records with no missing values and no duplicates; `sleepDay` had 413 records with **3 duplicate rows**; `heartrate_seconds` was the largest file by far, at over 2.4 million per-second readings.

### 4.2 Missing Values

- **Before merging**, the primary daily-level files had no missing values.
- **After merging** activity + sleep + heart rate + weight into `master_df` (850 × 22 at that stage), missing values appeared because not every user logged every signal:

  | Feature group | Records available | Missing |
  |---|---|---|
  | Sleep | 398 | 452 |
  | Heart rate | 326 | 524 |
  | Weight/BMI | 227 | 623 |

  These gaps were addressed with per-user imputation and binary "was observed" flags (Section 5.4).
- **After feature engineering**, the only remaining missing values in `master_df` were **7 records (0.82%)** in the engineered `CaloriesPerActiveMins` column — a structural division-by-zero on days with zero minutes logged in every active-intensity band, not conventional missing data (see Section 5.5).

### 4.3 Duplicates

3 duplicate rows were found and removed from `sleepDay_merged.csv` during initial cleaning. No duplicates were found in `master_df` after integration.

### 4.4 Outlier Detection

Outliers were assessed visually (per-column boxplots) and quantitatively (IQR rule: values beyond Q1 − 1.5×IQR or Q3 + 1.5×IQR) on every numeric column of `master_df`. Selected counts:

| Feature | Outlier count | Feature | Outlier count |
|---|---|---|---|
| TotalSteps | 15 | SedentaryActiveDistance | 82 |
| VeryActiveMinutes | 49 | TotalSleepRecords | 82 |
| FairlyActiveMinutes | 45 | TotalMinutesAsleep | 143 |
| SedentaryMinutes | 0 | TotalTimeInBed | 149 |
| Calories | 7 | AvgHeartRate | 350 |
| VeryActiveDistance | 59 | MinHeartRate | 324 |
| ModeratelyActiveDistance | 43 | MaxHeartRate | 340 |
| LightActiveDistance | 7 | BMI | 196 |
| SleepEfficiency | 119 | ActiveToSedentaryRatio | 31 |
| CaloriesPerActiveMins | 75 | DailyHeartRateRange | 343 |

Heart-rate features carry the largest outlier counts, consistent with genuine physiological variability across users rather than data-entry errors. No outlier removal was applied beyond the wear-time and zero-step filters already described — the notebook proceeds to non-linear, tree-based models that are naturally robust to outliers.

### 4.5 Class Distribution

The `ActivityLevel` target is **imbalanced**, and notably **Very Active (303) is the largest class**, not Sedentary (213) — this is called out explicitly in the notebook as a genuine finding: the cohort's high day-to-day step variance pushes a large share of user-days above the 10,000-step threshold rather than clustering them toward inactivity. Moderately Active (163) is the smallest class.

### 4.6 Sleep Analysis

Sleep duration was binned into `SleepCategory` (`<6 Hours`, `6-7 Hours`, `7-8 Hours`, `>8 Hours`) and cross-tabulated against mean Calories, mean Steps, and mean Active Minutes:

| SleepCategory | Avg Calories | Avg Steps | Avg Active Minutes | Count |
|---|---|---|---|---|
| <6 Hours | 2,263.77 | 8,565.96 | 22.35 | 192 |
| 6-7 Hours | 2,462.78 | 8,980.54 | 26.46 | 387 |
| 7-8 Hours | 2,476.89 | 8,365.78 | 23.52 | 133 |
| >8 Hours | 2,220.92 | 6,621.29 | 15.45 | 138 |

Users sleeping >8 hours show the lowest average steps and active minutes, while 6–8 hours of sleep is associated with the highest activity and calorie averages in this cohort.

### 4.7 Heart Rate Analysis

`AvgHeartRate` ranges roughly 59–110 bpm, mean 78.7 bpm. An hourly heart-rate profile (aggregated across all users) shows a clear daily rhythm — low in early morning, rising through the day, peaking roughly 16:00–18:00, consistent with typical activity timing.

**⚠ Internal inconsistency in the notebook (flagged, not resolved):** the notebook's narrative interpretation of heart-rate correlations with `Calories` (Section 12.7 commentary) states r = 0.111 (AvgHeartRate), r = −0.369 (MinHeartRate), r = 0.511 (MaxHeartRate), and r = 0.583 (DailyHeartRateRange). However, the **actual executed correlation output** in the same section (and reproduced again in Section 13's correlation table) computes different values: `AvgHeartRate` r = 0.048, `MinHeartRate` r = −0.302, `MaxHeartRate` r = 0.390, `DailyHeartRateRange` r = 0.434. A separate single-line correlation check elsewhere in the notebook prints "Correlation between AvgHeartRate and Calories: 0.05", which agrees with the 0.048 figure, not the 0.111 figure in the narrative. **The qualitative conclusion is unaffected either way** (DailyHeartRateRange > MaxHeartRate > AvgHeartRate ≈ 0, MinHeartRate negative), but the exact quoted numbers disagree between prose and code output, and this documentation reports both rather than picking one silently.

### 4.8 Activity Intensity Analysis

Approved (leakage-free) activity-intensity features (`VeryActiveMinutes`, `FairlyActiveMinutes`, `LightlyActiveMinutes`, `SedentaryMinutes`) were described and correlated against `Calories`; regression plots show a positive relationship between more time in higher-intensity bands and calorie expenditure.

### 4.9 Temporal Patterns

Calories and steps were plotted by day of week (boxplot/barplot); no single day dominates, but the notebook visualizes the distribution for descriptive purposes. Hourly heart-rate patterns are described in Section 4.7 above.

### 4.10 Correlation Analysis (Two Layers)

The notebook explicitly separates two correlation layers:

- **13.1 Exploratory layer (`master_df`, includes step-derived columns):** top correlates with `Calories` are `VeryActiveMinutes` (0.617), `TrackerDistance`/`TotalDistance` (≈0.616, both step-derived and later excluded), `TotalSteps` (0.548, excluded), `VeryActiveDistance` (0.485, excluded), `DailyHeartRateRange` (0.434), `MaxHeartRate` (0.390).
- **13.2 Modelling-support layer (`model_df`, leakage-free):** the same ranking with step-derived features absent — `VeryActiveMinutes` (0.617) is the strongest leakage-free correlate with `Calories`, followed by `DailyHeartRateRange` (0.434), `MaxHeartRate` (0.390), `ActiveToSedentaryRatio` (0.295), `SleepEfficiency` (0.285), `FairlyActiveMinutes` (0.256). (Note: `Id` shows r = 0.471 with `Calories` — this is a numeric-ID artifact, not a meaningful physiological relationship, and `Id` is never used as a model feature.)

The notebook explicitly instructs that only the leakage-free (13.2) layer should inform modelling decisions.

### 4.11 Additional Exploratory Analysis — User Segmentation (K-Means)

Beyond the documented 17-section outline, the notebook also contains an unlabeled exploratory clustering analysis: users are segmented via **K-Means** on scaled features, with silhouette scores checked for K = 3–10 (best silhouette at K = 3, score 0.378) before settling on a **K = 4** model for interpretability. Four qualitative clusters are described narratively (e.g., "higher activity, higher calories, lower sleep" vs. "low activity, low calories, longer sleep") but this clustering is exploratory only — it is not part of the classification/regression pipeline and has no quantitative validation of cluster quality reported beyond the silhouette scan.

---

## 5. Data Preprocessing

### 5.1 Cleaning

1. **Duplicate removal** — applied to all five primary datasets; only `sleepDay_merged.csv` had duplicates (3, removed).
2. **Wear-time filter** — days with fewer than 600 total logged minutes (< 10 hours) across `VeryActiveMinutes + FairlyActiveMinutes + LightlyActiveMinutes + SedentaryMinutes` are treated as device non-wear and removed. Removed 15 records (940 → 925).
3. **Zero-step exclusion** — records with `TotalSteps = 0` are removed as likely non-wear artefacts rather than genuine sedentary days, applied **before** label generation to avoid artificially inflating the Sedentary class. Removed 75 records (925 → 850).

### 5.2 Date Processing

All date/time columns (`ActivityDate`, `ActivityDay`, `SleepDay`, `Time`) are converted to `datetime64[ns]`. A custom `detect_datetime_columns()` function programmatically identifies genuine datetime columns by attempting `pd.to_datetime()` conversion (≥80% success rate), rather than relying on column-name heuristics — this correctly excludes numeric fields like `TotalTimeInBed` that contain the word "Time" but are not timestamps.

### 5.3 Dataset Integration

`master_df` is built by left-joining, on `(Id, date)`:
1. **Base:** `daily_activity` (850 records post-cleaning).
2. **+ Sleep** (`sleepDay_merged`, joined on `Id` + `ActivityDate`/`SleepDay`).
3. **+ Heart rate**, first aggregated from ~2.4M per-second readings to **daily** level per user (`AvgHeartRate`, `MinHeartRate`, `MaxHeartRate` via groupby mean/min/max) — this aggregation reduced the heart-rate data to 334 daily records across 14 users.
4. **+ Weight/BMI** (`weightLogInfo_merged`), using each user's **most recent** BMI entry, joined on `Id` only (not date) since only 8 of 33 users have any weight log at all — 227 of 850 records end up with a BMI value.

Duplicate date columns (`SleepDay`, `Date`) are dropped after each merge. The result before feature engineering is `master_df` at **850 rows × 22 columns**.

### 5.4 Missing Value Imputation

**Binary indicator flags are created first** (before imputation), so the "was this value observed or imputed" information is never lost:
- `HasSleepData` = 1 if `TotalMinutesAsleep` observed (398 observed / 452 to impute).
- `HasHRData` = 1 if `AvgHeartRate` observed (326 observed / 524 to impute).
- `HasWeightData` = 1 if `BMI` observed (227 observed / 623 unavailable).

**Imputation strategy** (per proposal Section 5.1): for each user with at least one observed record, missing days are filled with that user's own **expanding mean** (preserves temporal order, so early gaps still use only past-and-present information available up to that point); any user with no records at all for that signal falls back to the **cohort median**. Applied to sleep columns (`TotalMinutesAsleep`, `TotalTimeInBed`, `TotalSleepRecords`), heart-rate columns (`AvgHeartRate`, `MinHeartRate`, `MaxHeartRate`), and BMI (per-user mean, then cohort median fallback). All target columns confirmed 0 remaining NaN after imputation.

### 5.5 Feature Engineering

Computed **before** label generation, using only non-step predictor variables:

| Feature | Formula | Notes |
|---|---|---|
| `SleepEfficiency` | `TotalMinutesAsleep / TotalTimeInBed` | Sleep quality indicator |
| `ActiveToSedentaryRatio` | `(VeryActiveMinutes + FairlyActiveMinutes + LightlyActiveMinutes) / SedentaryMinutes` | Zero-safe (0 in denominator → NaN, not divide error); mean 0.297, std 0.181 |
| `CaloriesPerActiveMins` | `Calories / (VeryActiveMinutes + FairlyActiveMinutes + LightlyActiveMinutes)` | Exercise-intensity proxy; NaN for 7 records with zero active minutes in every band |
| `DailyHeartRateRange` | `MaxHeartRate − MinHeartRate` | HR variability; mean 81.9, std 16.8; strongest leakage-free correlate with Calories among HR features |
| `DayOfWeek`, `Month` | from `ActivityDate` | Temporal context for EDA |
| `SleepCategory` | binned `TotalMinutesAsleep` | EDA grouping only |

The 7 `CaloriesPerActiveMins` NaNs are later (in the ML notebook) inspected and found to correspond to 7 days where `SedentaryMinutes = 1440` (Fitbit's intensity algorithm scored the entire day sedentary), yet 2 of those 7 days are labelled Moderately Active and 2 are labelled Very Active by the step-count threshold rule — a genuine internal inconsistency between Fitbit's own step-based and intensity-based algorithms on those specific days (not introduced by this pipeline). These 7 values are filled with 0 (a zero-active-minute day correctly implies a zero ratio; this is treated as a structural boundary case, not conventional missing data to be estimated with a central-tendency value).

### 5.6 Label Generation

`ActivityLevel` is derived from `TotalSteps` using the WHO/CDC thresholds in Section 3.4, **after** all feature engineering and **before** any EDA that references `ActivityLevel`. `TotalSteps` and step-derived columns remain in `master_df` (for unrestricted EDA) but are removed from `model_df` before any model sees the data (Section 6). The dataset is then sorted by `(Id, ActivityDate)` and index-reset, in preparation for the LSTM's sequential windowing.

### 5.7 Sequence Creation (LSTM only)

For the LSTM, `model_df` is turned into 7-day sliding-window sequences (`SEQUENCE_LENGTH = 7`, stride 1) **per user**, using a **consecutive-day gap check**: because non-wear and zero-step days were dropped earlier, some users have gaps in their date sequence, and a window is only built from 7 truly consecutive calendar days. This produced **566 sequences across 30 of the 33 users** (3 users produce zero sequences — see Section 12). Each sequence's label is the `ActivityLevel` of its final day. A manual spot-check re-derives the first sequence directly from `model_df` and confirms it matches the constructed array exactly.

### 5.8 Train/Test Preparation

No single fixed train/test split is used anywhere in this project — every model is evaluated exclusively via Leave-One-User-Out cross-validation (Section 7). Feature matrix `X` and target `y` are defined from `model_df` using the approved predictor list; the `Id` column is retained separately as the LOUO grouping variable (`groups`), never as a model feature. Both `master_df` (850×33) and `model_df` (850×25) are saved to Parquet (`master_preprocessed.parquet`, `model_preprocessed.parquet`) at the end of preprocessing, and the ML notebook loads `model_preprocessed.parquet` as its sole input.

---

## 6. Data Leakage Prevention

### 6.1 Why Leakage Is a Central Concern Here

`ActivityLevel` is a deterministic function of `TotalSteps` (a simple threshold rule). `TotalSteps` correlates at r ≈ 0.98 with `TrackerDistance` and `TotalDistance`, and moderately with the per-intensity distance columns (`VeryActiveDistance` r ≈ 0.76, `LightActiveDistance` r ≈ 0.60). **Any model given `TotalSteps` or these distance columns could trivially reconstruct the label**, producing an inflated, meaningless accuracy score. The entire preprocessing pipeline is architected around preventing this.

### 6.2 The Excluded Feature Set

`LEAKAGE_FEATURES` (8 columns, defined once and reused everywhere): `TotalSteps`, `TotalDistance`, `TrackerDistance`, `LoggedActivitiesDistance`, `VeryActiveDistance`, `ModeratelyActiveDistance`, `LightActiveDistance`, `SedentaryActiveDistance`.

### 6.3 The Two-Dataframe Architecture

| Dataframe | Created | Contents | Used by |
|---|---|---|---|
| `master_df` | Data integration step | All columns, including leakage features | EDA and visualization only |
| `model_df` | Immediately after Stage A | Leakage columns dropped (850×25) | All modelling-support analysis and ML training |

This separation means every EDA plot can freely reference `TotalSteps` for descriptive/explanatory purposes (e.g., "why do steps predict calories?"), while every modelling step is physically incapable of seeing it.

### 6.4 Three Independent Verification Gates

| Stage | Where | What it checks | Result |
|---|---|---|---|
| **Stage A** | Preprocessing notebook, Section 11 | `CLASSIFICATION_PREDICTORS` (the whitelist definition) contains no `LEAKAGE_FEATURES` entry | ✅ PASS |
| **Stage B** | Preprocessing notebook, Section 16 | `model_df`'s actual columns contain no `LEAKAGE_FEATURES` entry | ✅ PASS |
| **Stage C** | ML notebook, load-data cell | Re-verifies `model_df` (loaded fresh from Parquet) against `LEAKAGE_FEATURES` again, independently of the preprocessing notebook's checks | ✅ PASS |

Each check uses an `assert` statement, so the notebook would halt with an error rather than silently proceed if leakage were ever detected.

### 6.5 Why This Matters

Running three independent checks (list-definition, dataframe-columns, and a fresh re-check in a separate notebook/session) protects against three different failure modes: a developer accidentally adding a leakage feature to the whitelist, a bug in the column-drop logic, and a stale or corrupted saved dataset being loaded downstream. This is a stronger guarantee than a single "drop columns" line, and it is what allows every result in Sections 8–10 to be interpreted as genuine predictive signal from intensity/sleep/heart-rate data, not label reconstruction.

---

## 7. Validation Strategy

### 7.1 Why Leave-One-User-Out (LOUO) Cross-Validation

A standard random row-wise train/test split (or ordinary K-fold) would place some of a given user's days in the training set and other days from the **same user** in the test set. Because daily records from one person share that person's physiology, routine, and device-calibration quirks, this leaks person-specific information across the split and produces an optimistic, non-generalizable performance estimate — the model would partly be recognizing *the person*, not the activity pattern. LOUO removes this leakage entirely by ensuring a user's data is **never** in both partitions.

### 7.2 How It Works

For each unique user *u* among the 33 users:
- **Test fold** = all rows where `Id == u`.
- **Training fold** = all rows where `Id != u`.

This is implemented via a shared generator function, `louo_splits(groups)`, used identically by every model so that no asymmetry in the evaluation protocol could explain differences between models. A sanity check confirms: 33 folds generated, every test fold belongs to exactly one user, train/test indices never overlap, and every one of the 850 rows is tested exactly once across all folds.

```
                     ┌─────────────────────────────┐
                     │   33 users, 850 daily rows   │
                     └──────────────┬──────────────┘
                                    │
                for each user u in {u1, u2, ..., u33}:
                                    │
              ┌─────────────────────┴─────────────────────┐
              │                                             │
     Train fold = all rows                          Test fold = only
     where Id != u  (32 users)                       rows where Id == u
              │                                             │
   ┌──────────┴──────────┐                                  │
   │ Inner 5-fold         │                                  │
   │ GroupKFold grid      │                                  │
   │ search (RF / XGB     │                                  │
   │ only) + in-fold      │                                  │
   │ SMOTE + class weight │                                  │
   └──────────┬──────────┘                                  │
              │                                             │
     Refit best model on                                    │
     full 32-user train set  ─────── predict ───────────────►
                                                              │
                                              Held-out user's macro-F1,
                                              accuracy, confusion matrix,
                                              Gini/SHAP/saliency importance
                                                              │
                     ┌────────────────────────────────────────┘
                     │
        Aggregate across all folds:
        mean-of-folds macro-F1 (headline metric, weights every USER equally)
        pooled macro-F1 (sanity check, weights every ROW equally)
```

### 7.3 Number of Folds

- **Random Forest and XGBoost:** 33 folds (one per user).
- **LSTM:** 30 folds. Three users produce zero usable 7-day sequences: one user has only 3 total records (fewer than the 7-day window itself), and two others have 17 records each whose non-wear/zero-step exclusions leave no run of 7 consecutive days. The notebook explicitly reports this as a **structural constraint**, not an implementation choice, and later builds a matched 30-user comparison so the three-way model comparison is fair (Section 10.4).
- **Regression sub-task (RF/XGB Regressors):** 33 folds.

### 7.4 Which Models Use It

All five trained models (RF classifier, XGBoost classifier, LSTM classifier, RF regressor, XGBoost regressor) use LOUO as their sole evaluation protocol — no separate held-out test set exists anywhere in the pipeline.

### 7.5 Inner Loop (Nested Cross-Validation)

For Random Forest and XGBoost, each outer LOUO training fold (32 users) undergoes a **5-fold `GroupKFold` grid search** (fewer folds if fewer than 5 groups are available) restricted entirely to the 32-user training partition — the held-out user is never touched during hyperparameter selection. In-fold **SMOTE** oversampling (via a guarded `safe_smote` helper that skips oversampling if any class has fewer than 2 samples) is applied only to the inner-training split, and the best hyperparameters are chosen by mean inner macro-F1. The LSTM skips this nested search (fixed architecture, early stopping instead) due to the computational cost of training ~30 folds × many hyperparameter combinations of a neural network.

### 7.6 Advantages Over a Random Train/Test Split

- **No subject leakage:** guarantees the model is never evaluated on a person it has partially learned from.
- **Realistic generalization estimate:** directly answers "how will this perform on a brand-new user," which is the actual deployment scenario for a wearable app.
- **Exposes cross-user variance (RQ4):** a pooled random split hides how much performance differs from person to person; LOUO's 33 (or 30) individual fold scores make this variance visible and reportable (fold-level macro-F1 std ranges 0.15–0.22 across models).
- **Enables paired statistical testing:** because every model is evaluated on the exact same fold structure, paired Wilcoxon signed-rank tests can directly compare models user-by-user (Section 10.5), which is more powerful than an unpaired comparison.

---

## 8. Machine Learning Models

### 8.1 Random Forest (Classification)

- **Purpose:** Predict `ActivityLevel` (4 classes) from leakage-free tabular features.
- **Input features (14):** `VeryActiveMinutes`, `FairlyActiveMinutes`, `LightlyActiveMinutes`, `SedentaryMinutes`, `Calories`, `TotalMinutesAsleep`, `TotalTimeInBed`, `SleepEfficiency`, `ActiveToSedentaryRatio`, `CaloriesPerActiveMins`, `AvgHeartRate`, `MaxHeartRate`, `DailyHeartRateRange`, `BMI`.
- **Target:** `ActivityLevel`.
- **Training procedure:** 33-fold outer LOUO; inner 5-fold `GroupKFold` grid search (8 combinations) on the training partition; in-fold SMOTE **and** `class_weight='balanced'` (both applied together, matching the notebook's stated design); final model refit on the full 32-user training set with the best inner-selected hyperparameters.
- **Important hyperparameters (tuned per fold):** `n_estimators ∈ {200, 400}`, `max_depth ∈ {None, 15}`, `min_samples_leaf ∈ {1, 3}`; fixed: `random_state=42`, `n_jobs=-1`.
- **Advantages:** robust to the severe multicollinearity present in the feature set (Section 4 shows several features with VIF in the hundreds/thousands) since tree splits are unaffected by linear redundancy; handles mixed feature scales natively; produces an interpretable Gini importance per fold.
- **Limitations:** high fold-to-fold variance (macro-F1 std ≈ 0.19) reflecting the small per-user sample; weakest on the Moderately Active class (F1 ≈ 0.37); Gini importance can over-credit one feature within a correlated group rather than cleanly attributing to a single cause.

### 8.2 XGBoost (Classification)

- **Purpose:** Predict `ActivityLevel`, gradient-boosted-tree alternative to Random Forest.
- **Input features:** identical 14-feature set as Random Forest; class labels integer-encoded for XGBoost's API.
- **Target:** `ActivityLevel`.
- **Training procedure:** identical 33-fold outer LOUO / 5-fold inner `GroupKFold` structure; SMOTE in-fold; since XGBoost has no built-in `class_weight='balanced'`, per-sample weights are computed manually using the same class-balancing formula scikit-learn uses internally (`n_samples / (n_classes × class_count)`), preserving the same balancing intent through a different mechanism.
- **Important hyperparameters (tuned per fold):** `n_estimators ∈ {200, 400}`, `max_depth ∈ {3, 6}`, `learning_rate ∈ {0.05, 0.1}`; fixed: `objective='multi:softprob'`, `eval_metric='mlogloss'`, `random_state=42`.
- **Advantages:** captures non-linear feature interactions via boosting; paired with an exact `TreeExplainer` SHAP computation per fold, giving theoretically grounded feature attributions (not an approximation).
- **Limitations:** statistically indistinguishable from Random Forest on this data (Section 10.5); notably weaker than RF on the Lightly Active class (F1 0.507 vs. 0.610); same small-cohort variance issue as RF.

### 8.3 LSTM (Sequence Classification)

- **Purpose:** Test whether modelling the temporal structure of the past 7 days (rather than a single day in isolation) improves activity-level classification.
- **Input features:** the same 14 leakage-free features, arranged as 7-day sliding-window sequences (shape: `n_sequences × 7 × 14`). Built per-user only, with a consecutive-day gap check to prevent splicing non-adjacent days into one artificial "week."
- **Target:** `ActivityLevel` of the final (7th) day in each window.
- **Architecture:** `LSTM(64 units, return_sequences=True, dropout=0.3)` → `LSTM(32 units, dropout=0.2)` → `Dense(64, ReLU)` → `BatchNormalization` → `Dense(4, softmax)`.
- **Training procedure:** 30-fold LOUO (see Section 7.3 for why 3 users are excluded); per-fold `StandardScaler` fit on the training partition only (never on the held-out user, since LSTMs are far more scale-sensitive than tree models); Adam optimizer (`lr = 1e-3`), categorical cross-entropy loss, `class_weight='balanced'`, early stopping on validation loss (`patience=8`, `restore_best_weights=True`), `validation_split=0.15`, up to 60 epochs, `batch_size=16`. **No inner hyperparameter search** (a full nested grid search over 30 neural-network folds was judged computationally prohibitive within scope — the fixed, pre-approved architecture is trained directly under early stopping). **No SMOTE** (flattening a 7×14 sequence to apply SMOTE and reshaping back would generate synthetic "days" with no coherent temporal structure); class weighting alone handles the imbalance.
- **Interpretability:** gradient saliency — the gradient of the model's predicted probability for the *true* class with respect to every input value, averaged over samples and all 7 timesteps — computed per fold, giving a third independent feature-attribution method comparable to Gini and SHAP.
- **Advantages:** the only model that explicitly represents temporal dynamics; provides an architecturally independent interpretability cross-check.
- **Limitations:** significantly underperforms both tree ensembles (Section 10.4); reduced fold count (30 vs. 33) and fewer effective training examples per fold (~550 sequences vs. 850 rows); training is not perfectly reproducible run-to-run due to non-deterministic cuDNN reduction order (the notebook explicitly notes that individual fold scores can shift between runs, though the aggregate conclusion is described as robust to this); highest variance of the three classifiers (macro-F1 std ≈ 0.22).

### 8.4 Regression Sub-Task — Predicting Calories

Two regressors (Random Forest Regressor, XGBoost Regressor) predict daily `Calories` from the remaining **13 features** (the 14-feature classification set minus `Calories` itself), under the same 33-fold LOUO protocol and inner `GroupKFold` tuning, optimizing for RMSE. No class weighting or SMOTE applies to a continuous target.

- **RF Regressor grid:** `n_estimators ∈ {200, 400}`, `max_depth ∈ {None, 15}`, `min_samples_leaf ∈ {1, 3}`.
- **XGBoost Regressor grid:** `n_estimators ∈ {200, 400}`, `max_depth ∈ {3, 6}`, `learning_rate ∈ {0.05, 0.1}`.
- **R² handling:** guarded against degenerate folds (a single test day, or identical target values within a fold), returning `NaN` rather than a nonsensical value in those cases.

A **separate, non-cross-validated** Random Forest Regressor (500 trees, fit once on the full `model_df`, not LOUO-evaluated) is also used earlier in the preprocessing notebook purely to rank feature importance for the regression target (Section 10.3 discusses a numeric inconsistency found in this specific analysis). This in-sample-fit model is distinct from — and not directly comparable to — the properly LOUO-evaluated regressors described above; it produces a feature-importance ranking only, not a generalization estimate.

---

## 9. Evaluation Metrics

### Classification

- **Accuracy** — proportion of correctly classified days. Reported per-fold and averaged; can be misleading under class imbalance, so it is reported alongside macro-F1 rather than in place of it.
- **Precision** — of days predicted as a given class, the proportion that truly belong to it. Reported per class (pooled across all LOUO folds).
- **Recall** — of days that truly belong to a given class, the proportion correctly identified. Reported per class.
- **F1-score (macro)** — the harmonic mean of precision and recall, averaged **unweighted** across the four classes, so that the smaller classes (e.g., Moderately Active, 163 records) count equally with the largest (Very Active, 303 records). This is the notebook's headline metric. Two aggregation variants are computed and both reported: **mean-of-folds** (average the 33/30 individual fold macro-F1 scores — treats every *user* equally, used as the headline number since LOUO's purpose is subject-independent evaluation) and **pooled** (compute one macro-F1 over all predictions concatenated across folds — treats every *row* equally, reported only as a sanity check).
- **ROC-AUC — not computed.** No ROC-AUC or multiclass AUC metric appears anywhere in the notebook for the classification task. This is a genuine gap relative to the standard classification metric suite and is noted as such rather than estimated.

### Regression

- **MAE (Mean Absolute Error)** — average absolute difference between predicted and actual `Calories`, in the same units as the target (calories/day).
- **RMSE (Root Mean Squared Error)** — square-root of the average squared error; penalizes large errors more than MAE. Used as the optimization objective for the inner hyperparameter search.
- **R² (coefficient of determination)** — proportion of variance explained, benchmarked implicitly against the mean of the target **within each test fold**. Under LOUO this benchmark is the held-out user's own true mean — information the model is deliberately denied — which is why R² comes out negative for both regressors here (explained fully in Section 10.6). Guarded to return `NaN` for degenerate folds rather than an undefined value.

---

## 10. Results

All results below are taken directly from the notebook's executed output.

### 10.1 Classification — Full 33-User LOUO (Random Forest vs. XGBoost)

| Model | Mean-of-folds macro-F1 | Std | Pooled macro-F1 | Mean accuracy |
|---|---|---|---|---|
| **Random Forest** | **0.5176** | 0.1920 | 0.6454 | 0.6751 |
| XGBoost | 0.4995 | 0.1774 | 0.6077 | 0.6444 |

### 10.2 Per-Class Metrics (pooled across LOUO folds)

**Random Forest:**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Sedentary | 0.837 | 0.869 | 0.853 | 213 |
| Lightly Active | 0.612 | 0.608 | 0.610 | 171 |
| Moderately Active | 0.381 | 0.362 | 0.371 | 163 |
| Very Active | 0.747 | 0.749 | 0.748 | 303 |

**XGBoost:**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Sedentary | 0.819 | 0.826 | 0.822 | 213 |
| Lightly Active | 0.494 | 0.520 | 0.507 | 171 |
| Moderately Active | 0.372 | 0.331 | 0.351 | 163 |
| Very Active | 0.742 | 0.759 | 0.750 | 303 |

Both models are strongest on Sedentary and Very Active (the two classes furthest apart on the step-count spectrum) and weakest on Moderately Active — the confusion matrices (row-normalised, averaged across folds) show these errors are **ordinal**: Moderately Active is confused with its immediate neighbours (Lightly Active, Very Active), not with the physiologically distant Sedentary class.

### 10.3 Classification — Matched 30-User LOUO (All Three Models)

Because the LSTM's protocol necessarily excludes 3 users present in the tabular models' 33-fold protocol (including one user for whom both tabular models scored a perfect macro-F1 of 1.000), the notebook reports a fair, matched 30-user comparison:

| Model | Folds | Mean macro-F1 | Std | Mean accuracy |
|---|---|---|---|---|
| **Random Forest** | 30 | **0.5103** | 0.1735 | 0.6707 |
| XGBoost | 30 | 0.4903 | 0.1544 | 0.6370 |
| LSTM | 30 | 0.3835 | 0.2206 | 0.5152 |

**Per-class F1, all three models (matched comparison):**

| Class | RF | XGBoost | LSTM |
|---|---|---|---|
| Sedentary | 0.853 | 0.822 | 0.655 |
| Lightly Active | 0.610 | 0.507 | 0.307 |
| Moderately Active | 0.371 | 0.351 | 0.325 |
| Very Active | 0.748 | 0.750 | 0.577 |

The LSTM is weaker across **every** class, most sharply on Lightly Active.

### 10.4 Statistical Significance (Paired Wilcoxon signed-rank tests)

| Comparison | Statistic | p-value | Significant at α = 0.05? |
|---|---|---|---|
| Random Forest vs. XGBoost (33 users) | 179.00 | 0.4051 | No — comparably matched (RF wins 16/33, XGBoost 13/33, tied 4/33) |
| Random Forest vs. LSTM (matched 30 users) | 115.00 | 0.0145 | **Yes** |
| XGBoost vs. LSTM (matched 30 users) | 128.00 | 0.0310 | **Yes** |
| RF with vs. without `Calories` (sensitivity analysis, 33 users) | 174.00 | 0.7186 | No — `Calories` is redundant with intensity features |

### 10.5 Feature Importance — Three Independent Attribution Methods

**Random Forest — Gini importance (mean across 33 folds), top features:**

| Rank | Feature | Mean Gini |
|---|---|---|
| 1 | VeryActiveMinutes | 0.1475 |
| 2 | ActiveToSedentaryRatio | 0.1397 |
| 3 | CaloriesPerActiveMins | 0.1178 |
| 4 | LightlyActiveMinutes | 0.1172 |
| 5 | FairlyActiveMinutes | 0.1028 |
| 6 | Calories | 0.0932 |
| 7 | SedentaryMinutes | 0.0729 |

**XGBoost — mean |SHAP value| (across 33 folds), top features:**

| Rank | Feature | Mean |SHAP| |
|---|---|---|
| 1 | VeryActiveMinutes | 0.881 |
| 2 | Calories | 0.625 |
| 3 | FairlyActiveMinutes | 0.584 |
| 4 | ActiveToSedentaryRatio | 0.574 |
| 5 | CaloriesPerActiveMins | 0.532 |
| 6 | LightlyActiveMinutes | 0.475 |
| 7 | SedentaryMinutes | 0.175 |

**LSTM — mean gradient saliency (across 30 folds), top features:**

| Rank | Feature | Mean saliency |
|---|---|---|
| 1 | VeryActiveMinutes | 0.0210 |
| 2 | FairlyActiveMinutes | 0.0187 |
| 3 | LightlyActiveMinutes | 0.0178 |
| 4 | ActiveToSedentaryRatio | 0.0158 |
| 5 | CaloriesPerActiveMins | 0.0155 |
| 6 | Calories | 0.0122 |

**Cross-method agreement (Spearman rank correlation):**

| Comparison | ρ | p-value |
|---|---|---|
| Gini (RF) vs. SHAP (XGBoost) | 0.859 | 0.0001 |
| Gini (RF) vs. Saliency (LSTM) | 0.736 | 0.0027 |
| SHAP (XGBoost) vs. Saliency (LSTM) | 0.705 | 0.0048 |

All three methods rank `VeryActiveMinutes` **first with no exceptions**. Agreement is strongest between the two tree ensembles, but remains strong and statistically significant even against the architecturally different LSTM.

### 10.6 Regression — Predicting Calories

| Model | Mean RMSE | Std RMSE | Mean MAE | Mean R² |
|---|---|---|---|---|
| Naive baseline (train-fold global mean) | 624.06 | 281.08 | 558.14 | — |
| Random Forest Regressor | 315.45 | 132.65 | 254.40 | −1.03 |
| **XGBoost Regressor** | **223.42** | **92.76** | **176.86** | −0.25 |

Both regressors show a **negative R²** under LOUO — this looks alarming in isolation but is explained by how `r2_score` implicitly benchmarks each fold against the **held-out user's own true mean**, which is information LOUO deliberately withholds from the model. A negative LOUO R² does not mean the model underperforms a naive baseline; it means an oracle that already knows the held-out user's personal baseline would win, which is an unfair comparison by construction. The fair, LOUO-consistent comparison — predicting each fold with only the *training folds'* global mean — is the "Naive baseline" row above, and **both regressors clearly beat it on RMSE**: XGBoost reduces RMSE by ≈64% (624 → 223), Random Forest by ≈49% (624 → 315).

**⚠ Internal inconsistency in the notebook (flagged, not resolved):** a separate, earlier, non-LOUO Random Forest Regressor (500 trees, fit once on the full `model_df`, used only for a feature-importance ranking, not for generalization performance — see Section 8.4) produces two different importance tables for the same analysis at different points in the notebook. The markdown commentary states: VeryActiveMinutes 39.12%, SedentaryMinutes 24.26%, ActiveToSedentaryRatio 11.46%, FairlyActiveMinutes 6.24%, CaloriesPerActiveMins 3.69%, SleepEfficiency 2.70%, LightlyActiveMinutes 2.54% (cumulative 90.03%), TotalMinutesAsleep 2.47%, TotalTimeInBed 2.39%, DailyHeartRateRange 1.67%, AvgHeartRate 1.40%, MaxHeartRate 1.24%, BMI 0.81%. The **actual executed code output** for the same model instead shows: VeryActiveMinutes 42.00%, CaloriesPerActiveMins 21.04%, LightlyActiveMinutes 15.69%, ActiveToSedentaryRatio 7.34%, FairlyActiveMinutes 3.47%, SleepEfficiency 2.86%, SedentaryMinutes 1.81%, AvgHeartRate 1.66%, DailyHeartRateRange 1.58%, BMI 0.98%, TotalTimeInBed 0.56%, TotalMinutesAsleep 0.53%, MaxHeartRate 0.49%. Both tables agree that `VeryActiveMinutes` dominates (39–42%), but disagree substantially on the ranking and magnitude of `SedentaryMinutes` and `CaloriesPerActiveMins` in particular. This documentation reports both rather than silently choosing one; a maintainer of this notebook should re-run the cell and update the markdown commentary to match.

### 10.7 Model Comparison Summary and Best-Performing Model

| Task | Best model | Metric |
|---|---|---|
| Classification (`ActivityLevel`) | **Random Forest** | Mean-of-folds macro-F1 0.518 (statistically tied with XGBoost at 0.499, p = 0.405; significantly ahead of LSTM at 0.384, p = 0.014–0.031) |
| Regression (`Calories`) | **XGBoost** | RMSE 223.4 vs. Random Forest's 315.5 (both beat the naive baseline of 624.1) |

---

## 11. Discussion

### 11.1 Why Tree Ensembles Outperform the LSTM

With only 850 daily rows (566 usable 7-day sequences for the LSTM), the dataset falls squarely into the "small tabular data" regime where tree-based ensembles are widely known to outperform deep sequence models — Random Forest and XGBoost need far fewer examples per parameter to fit reliable decision boundaries, while the LSTM's larger parameter count and reliance on learned temporal representations are handed roughly 30–35% fewer effective training examples per fold once sequences are constructed. The result (RF/XGBoost significantly ahead of the LSTM, p = 0.014–0.031) is consistent with this expectation and is confirmed empirically here rather than assumed.

### 11.2 Why Random Forest and XGBoost Are Statistically Tied

Both models operate on the identical 14-feature set under the identical LOUO protocol; the paired Wilcoxon test (p = 0.405, 16/33 vs. 13/33 wins) shows neither tree-ensemble architecture has a meaningful edge over the other on this problem, and the strong agreement between their feature-importance rankings (Spearman ρ = 0.859) suggests both are converging on the same underlying signal rather than exploiting different aspects of the data.

### 11.3 Strengths

- **Leakage prevention is rigorous and independently triple-verified** (Section 6), which is unusual and directly strengthens confidence that reported performance reflects genuine physiological signal rather than label reconstruction.
- **Subject-independent evaluation (LOUO)** throughout, with a shared splitting function guaranteeing a fair, apples-to-apples comparison across all three model architectures.
- **Three independent interpretability methods** (Gini, SHAP, gradient saliency) converge strongly on the same top feature (`VeryActiveMinutes`), which is a more trustworthy conclusion than any single method alone.
- **Deliberate ablation and sanity checks**: a `Calories`-removal sensitivity analysis, a naive-baseline comparison for the regression task, and a matched 30-user comparison to fairly include the LSTM — all of which strengthen the honesty of the reported conclusions rather than just reporting the headline numbers.

### 11.4 Weaknesses

- **Small cohort (33 users)** produces high per-fold variance (macro-F1 std 0.15–0.22 depending on model); individual folds range from a perfect 1.000 (small test set, easy to get right by chance) to near-zero.
- **Moderately Active is chronically the hardest class** (F1 ≈ 0.35–0.37 across all models) — an ordinal boundary-confusion problem the current feature set does not fully resolve.
- **Class imbalance** — Very Active is the largest class, Moderately Active the smallest — is only partially addressed by SMOTE + class weighting.
- **No ROC-AUC** is reported for the classification task.
- **Two internal numeric inconsistencies** (Sections 4.7 and 10.6) between narrative commentary and actual code output should be reconciled before this notebook is used as a reference or submitted externally.

### 11.5 Practical Implications

A model of this kind could plausibly serve as a **fallback activity-level classifier** for a wearable app when step data is unreliable, missing, or intentionally excluded — using only intensity minutes, sleep, and heart-rate signals. However, a macro-F1 ceiling around 0.50–0.52 (well above the 0.25 four-class chance level, but far from production-grade) and the Moderately Active class's persistent weakness suggest this is better positioned as a **research prototype or a coarse triage signal** (e.g., distinguishing clearly Sedentary from clearly Very Active users) than as a precise clinical or coaching tool in its current form.

---

## 12. Challenges

Documented directly from the notebook's own commentary and structure:

1. **Label-leakage risk** — because the classification target is a deterministic function of `TotalSteps`, avoiding trivial label reconstruction required an explicit two-dataframe architecture and three separate verification gates rather than a single "drop the column" step.
2. **Uneven data availability across signals** — sleep, heart rate, and weight data were only available for a subset of users (398, 326, and 227 of 850 records respectively), requiring per-user imputation with observed/imputed indicator flags rather than simple mean-fill.
3. **Severe multicollinearity** among heart-rate features (VIF up to ≈3,354 for `MaxHeartRate`) and sleep features (VIF up to ≈399 for `SleepEfficiency`), both arising from algebraic relationships between engineered and raw features. Addressed by relying on non-linear models (unaffected by linear redundancy) rather than dropping correlated features.
4. **Class imbalance**, addressed with in-fold SMOTE plus class weighting for the tree models, and class weighting alone for the LSTM.
5. **A structural, physically-undefined feature value** — `CaloriesPerActiveMins` is undefined (division by zero) for 7 records with zero minutes in every active-intensity band, which on inspection also revealed a **genuine Fitbit sensor inconsistency**: those same 7 days are internally split between the step-based `ActivityLevel` label (2 Moderately Active, 2 Very Active) and the intensity-based `SedentaryMinutes = 1440` reading (the device's own algorithm scored the whole day sedentary) — a disagreement between Fitbit's two on-device algorithms, not a pipeline bug.
6. **LSTM sequence construction reduced the usable cohort** — 3 of 33 users could not produce any valid 7-day sequence, forcing a separate matched 30-user comparison to keep the three-model comparison statistically fair.
7. **Small, uneven per-user sample sizes** (3 to 31 records per user, mean 25.8) produced high-variance LOUO folds, including at least one fold with a perfect macro-F1 of 1.000 purely because the held-out user had very few, easily-separable test days.
8. **Negative R² in the LOUO regression task** required an explicit naive-baseline comparison to correctly interpret — without it, a negative R² could be misread as outright model failure rather than an artifact of what information LOUO legitimately withholds.
9. **Non-deterministic LSTM/GPU training** (cuDNN's non-deterministic reduction order) meant individual LSTM fold scores are not bit-for-bit reproducible between runs, even with fixed random seeds — the notebook flags this explicitly as a reproducibility caveat.

---

## 13. Future Improvements

Grounded in gaps and limitations the notebook itself surfaces:

- **Expand the user cohort** beyond 33 to reduce the high fold-to-fold variance observed throughout (std 0.15–0.22), which is currently the largest single source of uncertainty in every headline result.
- **Reconcile the two documented internal inconsistencies** (Section 4.7 heart-rate correlations; Section 10.6 regression feature-importance percentages) by re-running the affected cells and updating the markdown commentary to match the executed output.
- **Add ROC-AUC / multiclass AUC** as a classification metric, since none is currently computed.
- **Target the Moderately Active boundary specifically** — given the notebook's own finding that errors are ordinal (confused with neighbouring classes only), an ordinal-aware loss function or a coarser 3-class collapse (merging Lightly/Moderately Active) could be tested.
- **Give the LSTM a fair tuning budget** — it is currently the only model trained without any inner hyperparameter search; a lighter-weight search (or a smaller architecture such as a GRU or 1D-CNN better suited to ~550 training sequences) might close some of the performance gap with the tree ensembles.
- **Recover the 3 LSTM-excluded users** — e.g., by allowing small day-gaps within a sequence window (with an explicit gap-flag feature) or shortening the window length, so all 33 users can be evaluated identically across all three models.
- **Incorporate additional device signals that were detected but never merged** — the working directory contains minute-level and hourly intensity/MET files (`dailyIntensities_merged.csv`, `minuteMETsNarrow_merged.csv`, `hourlyIntensities_merged.csv`, etc.) that were scanned for datetime columns but never joined into `master_df` or `model_df`; these could add richer, still leakage-free features.
- **External validation** on a different wearable-device cohort or a longer time window, since the current dataset spans only one month (2016-04-12 to 2016-05-12) from 33 Mechanical-Turk-recruited FitBit users.

---

## 14. Project Structure

Directory layout implied by the files the notebook reads and writes:

```
smart-device-usage-analysis/
├── EDA_and_models_revised (2).ipynb      # Source notebook (preprocessing/EDA + ML phases)
├── data/
│   ├── dailyActivity_merged.csv          # Used (base activity table)
│   ├── dailyCalories_merged.csv          # Used (cross-check)
│   ├── dailySteps_merged.csv             # Used (cross-check)
│   ├── sleepDay_merged.csv               # Used (sleep records)
│   ├── heartrate_seconds_merged.csv      # Used (aggregated to daily level)
│   ├── hourlySteps_merged.csv            # Used (temporal EDA only)
│   ├── hourlyCalories_merged.csv         # Used (temporal EDA only)
│   ├── weightLogInfo_merged.csv          # Used (BMI join)
│   ├── dailyIntensities_merged.csv       # Present in working dir; not loaded/used
│   ├── hourlyIntensities_merged.csv      # Present in working dir; not loaded/used
│   ├── minuteStepsWide_merged.csv        # Present in working dir; not loaded/used
│   ├── minuteStepsNarrow_merged.csv      # Present in working dir; not loaded/used
│   ├── minuteCaloriesWide_merged.csv     # Present in working dir; not loaded/used
│   ├── minuteCaloriesNarrow_merged.csv   # Present in working dir; not loaded/used
│   ├── minuteIntensitiesWide_merged.csv  # Present in working dir; not loaded/used
│   ├── minuteIntensitiesNarrow_merged.csv# Present in working dir; not loaded/used
│   ├── minuteMETsNarrow_merged.csv       # Present in working dir; not loaded/used
│   └── minuteSleep_merged.csv            # Present in working dir; not loaded/used
├── outputs/
│   ├── master_preprocessed.parquet       # All columns, EDA-complete (850 × 33)
│   └── model_preprocessed.parquet        # Leakage-free, ML-ready (850 × 25)
├── README.md
├── DOCUMENTATION.md
└── EXECUTIVE_SUMMARY.md
```

> Note: this tree reflects file names and read/write calls found in the notebook. No separate `.py` modules, `requirements.txt`, or CI/deployment configuration are present in or referenced by the notebook.

---

## 15. Conclusion

This project demonstrates a methodologically careful pipeline for classifying daily activity level from FitBit wearable data **without using the step count that defines the label** — a non-trivial constraint enforced through an explicit predictor whitelist, a two-dataframe (EDA vs. modelling) architecture, and three independent, assertion-backed leakage checks spanning both notebook phases. Under a rigorous 33-fold (30-fold for the LSTM) Leave-One-User-Out evaluation protocol, **Random Forest** achieves the best classification performance (mean-of-folds macro-F1 0.518), statistically indistinguishable from **XGBoost** (0.499, p = 0.405) but significantly ahead of an **LSTM** sequence model (0.384, p = 0.014–0.031) — a result consistent with the well-established finding that tree ensembles tend to outperform deep sequence models on small tabular datasets. All three independent feature-attribution methods (Gini importance, SHAP values, and gradient saliency) converge on `VeryActiveMinutes` as the single most predictive feature, with the strongest agreement between the two tree ensembles (Spearman ρ = 0.859). A parallel regression sub-task predicting daily `Calories` shows **XGBoost** (RMSE 223.4) outperforming **Random Forest** (RMSE 315.5), and both models clearly beating a naive baseline despite a negative LOUO R² — a result the notebook correctly diagnoses as an artifact of what information LOUO legitimately withholds, not model failure.

The work is not without gaps: no ROC-AUC is reported, two narrative-vs-code numeric inconsistencies remain unreconciled in the source notebook (documented in Sections 4.7 and 10.6 above), and the Moderately Active class remains persistently the hardest to classify. These are documented transparently in this report rather than smoothed over, consistent with the instruction that this documentation reflect only what the notebook actually contains.
