# ActiPulse — Smart Device Usage Analysis

AI-powered activity intelligence built on FitBit-style wearable data: a
leakage-free machine learning pipeline that predicts **daily calories
burned** and classifies **activity level**, wrapped in a Streamlit app with
two input modes — manual entry and a simulated **Smart Watch Sync**.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Folder Structure](#folder-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Running the Streamlit App](#running-the-streamlit-app)
- [Dataset](#dataset)
- [Models](#models)
- [Screenshots](#screenshots)
- [Project Architecture](#project-architecture)
- [Testing](#testing)
- [Future Improvements](#future-improvements)
- [Contributors](#contributors)

---

## Project Overview

ActiPulse started as a graduate ML project analyzing the public
[FitBit Fitness Tracker dataset](https://www.kaggle.com/datasets/arashnic/fitbit)
(33 users, 6 raw data sources). The core question: **can activity level be
classified from intensity minutes, sleep, and heart-rate signals alone —
without using step count**, which would otherwise leak the answer? The
project builds a two-stage, leakage-checked dataset, trains and compares
Random Forest / XGBoost / LSTM models under Leave-One-User-Out
cross-validation (the correct protocol for generalizing to a *new* user, not
a familiar one), and ships the winning models behind a Streamlit UI.

Full technical writeups live in [`docs/`](docs/):
[`DOCUMENTATION.md`](docs/DOCUMENTATION.md) (complete notebook-by-notebook
methodology) and [`EXECUTIVE_SUMMARY.md`](docs/EXECUTIVE_SUMMARY.md) (results
at a glance). Model comparison numbers are in
[`notebooks/03_ML_Phase/RESULTS.md`](notebooks/03_ML_Phase/RESULTS.md).

## Features

- **Calories prediction** — a Random Forest Regressor trained on 12 activity,
  sleep, and heart-rate features.
- **Activity Level classification** — a Random Forest Classifier
  (`Sedentary` / `Lightly Active` / `Moderately Active` / `Very Active`)
  that deliberately excludes step count to avoid label leakage.
- **Personalized recommendations** — a rule-based layer (`app/recommendations.py`)
  that turns the predictions into friendly, actionable tips.
- **Two input modes:**
  - 🎚️ **Manual Entry** — the original slider-based demo.
  - ⌚ **Smart Watch Sync** — reads the newest row from a continuously
    growing `data/watch_data.csv` log, computes the same engineered
    features a real wearable pipeline would compute off-device
    (`SleepEfficiency`, `ActiveToSedentaryRatio`, `DailyHeartRateRange`),
    and feeds them through the *exact same* prediction pipeline. Optional
    30-second auto-refresh keeps new readings appearing automatically. See
    [`docs/README_smart_watch_sync.md`](docs/README_smart_watch_sync.md)
    for the full design.

## Folder Structure

```
Smart-Device-Usage-Analysis/
│
├── README.md                  ← you are here
├── requirements.txt            Streamlit app dependencies
├── .gitignore
│
├── app/                        Streamlit application (UI-focused)
│   ├── app.py                  Page layout, inputs, prediction display
│   ├── utils.py                 Paths, model/asset loading, feature engineering
│   ├── recommendations.py       Rule-based Activity Level + recommendation engine
│   └── __init__.py
│
├── models/                     Trained artifacts (see models/README.md)
│   ├── calories_rf_model.joblib*
│   ├── calories_rf_features.joblib
│   ├── calories_rf_feature_stats.json
│   ├── activity_rf_model.joblib*
│   ├── activity_rf_features.joblib
│   ├── activity_imputer.joblib
│   └── activity_label_encoder.joblib
│
├── assets/                     Images, logo, README screenshots
│   ├── actipulse_logo.png*
│   └── screenshots/
│
├── data/
│   ├── raw/                     Original FitBit CSVs (dailyActivity, sleep, heart rate, ...)
│   ├── processed/                Cleaned/engineered datasets (populated by notebooks/)
│   ├── external/                 Any third-party reference data
│   └── watch_data.csv            Smart Watch Sync live log (synthetic, 1000+ rows)
│
├── notebooks/
│   ├── 01_Proposal/              Project proposal document
│   ├── 02_Preprocessing_EDA/     EDA, cleaning, leakage-safe feature engineering
│   └── 03_ML_Phase/              Model training, evaluation, results, model export
│
├── scripts/                     Standalone helper scripts (not part of the app import graph)
│   ├── generate_watch_data.py    Regenerates data/watch_data.csv
│   ├── simulate_watch_device.py  Appends live readings for demoing Smart Watch Sync
│   └── __init__.py
│
├── docs/                        Full documentation, reports, architecture notes
│   ├── README_smart_watch_sync.md
│   ├── DOCUMENTATION.md
│   ├── EXECUTIVE_SUMMARY.md
│   ├── readme_detailed_original.md
│   └── readme_submission_original.md
│
├── tests/
│   ├── test_models.py            Validates every model/artifact loads correctly
│   └── __init__.py
│
└── .streamlit/
    └── config.toml               App theme (matches the purple/blue UI palette)
```
\* Not included in this checkout — see [`models/README.md`](models/README.md)
and [`assets/README.md`](assets/README.md) for what to add before deploying.

## Installation

```bash
git clone <https://github.com/digilians-hnh/Smart-Device-Usage-Analysis>
cd Smart-Device-Usage-Analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then add the two trained model binaries (`calories_rf_model.joblib`,
`activity_rf_model.joblib`) to `models/` — see
[`models/README.md`](models/README.md) — since these weren't part of the
project export this repository was reorganized from.

## Usage

1. **Generate the Smart Watch Sync demo data** (one-time, or whenever you
   want to regenerate it):
   ```bash
   python scripts/generate_watch_data.py
   ```
2. **Run the app** (see next section).
3. In the sidebar, choose **🎚️ Manual Entry** to drag sliders yourself, or
   **⌚ Smart Watch Sync** to auto-load the newest reading from
   `data/watch_data.csv`.
4. Click **⚡ Predict My Activity & Calories** to see the Calories
   prediction, Activity Level, and personalized recommendations.
5. *(Optional)* In a second terminal, run
   `python scripts/simulate_watch_device.py` to keep appending new
   synthetic readings every 30 seconds and watch "Last Sync" advance live.

## Running the Streamlit App

From the **repository root**:

```bash
streamlit run app/app.py
```

All paths inside `app/` are resolved with `pathlib`, relative to the repo
root — not the current working directory — so this works identically
whether you launch it from the repo root, a subfolder, a teammate's clone,
or Streamlit Community Cloud. When deploying on **Streamlit Community
Cloud**, set the main file path to `app/app.py`.

## Dataset

- **Raw data** (`data/raw/`): the original
  [FitBit Fitness Tracker dataset](https://www.kaggle.com/datasets/arashnic/fitbit) —
  daily activity, daily calories, daily steps, per-second heart rate, and
  sleep logs across 33 users.
- **Smart Watch Sync log** (`data/watch_data.csv`): synthetic, 1000+
  chronological daily rows simulating one person's smartwatch over ~3
  years, generated by `scripts/generate_watch_data.py`. Contains only raw
  wearable measurements (`VeryActiveMinutes`, `SedentaryMinutes`,
  `TotalMinutesAsleep`, `AvgHeartRate`, `BMI`, …) — every derived feature
  the model needs is computed live in `app/utils.py`, exactly as a real
  wearable pipeline would.

## Models

| Model | Type | Target | Notable design choice |
|---|---|---|---|
| Calories Regressor | Random Forest | Daily calories burned | Trained on a leakage-free feature set (`CaloriesPerActiveMins` excluded — it's derived from the target) |
| Activity Level Classifier | Random Forest | `Sedentary` / `Lightly Active` / `Moderately Active` / `Very Active` | **Step count excluded** to test whether intensity/sleep/heart-rate signals alone predict activity level |

Both were evaluated under **33-fold Leave-One-User-Out cross-validation**
against XGBoost and an LSTM baseline; Random Forest came out ahead on both
tasks. See [`notebooks/03_ML_Phase/RESULTS.md`](notebooks/03_ML_Phase/RESULTS.md)
for the full comparison table and per-class breakdown.

## Screenshots

_Add screenshots to `assets/screenshots/` and reference them here, e.g.:_

```markdown
![Manual Entry mode](assets/screenshots/manual_entry.png)
![Smart Watch Sync mode](assets/screenshots/smart_watch_sync.png)
```

## Project Architecture

**Manual Entry mode:**
```
User → Streamlit sliders → DataFrame → Calories RF Model → Activity RF Model → Recommendations
```

**Smart Watch Sync mode:**
```
Smart Watch → data/watch_data.csv (live log) → app/utils.py reads newest row
            → computes engineered features → same prediction pipeline as above
```

Both modes converge on the identical `X_input` DataFrame → model → activity
classifier → recommendations flow — the input layer is the only thing that
changes. See [`docs/README_smart_watch_sync.md`](docs/README_smart_watch_sync.md)
for the full data-flow diagram and the exact engineered-feature formulas.

## Testing

```bash
pytest tests/test_models.py -v
```

Validates that every artifact in `models/` loads, has the expected shape,
and — where the trained model binaries are present — that the full
prediction pipeline runs end to end. Tests for the (currently absent)
`calories_rf_model.joblib` / `activity_rf_model.joblib` are marked
`SKIPPED` rather than failing until those files are added.

## Future Improvements

- Add the trained `calories_rf_model.joblib` / `activity_rf_model.joblib`
  binaries to `models/` (see [`models/README.md`](models/README.md)).
- Wire a real wearable API (Fitbit Web API, Google Fit, Apple HealthKit)
  behind the Smart Watch Sync input layer instead of a synthetic CSV log.
- Improve **Lightly Active** classification — every model in
  `notebooks/03_ML_Phase/RESULTS.md` struggles most on this class, since it
  sits at the boundary between Sedentary and Moderately Active.
- Add CI (GitHub Actions) running `pytest tests/` on every push.
- Add `assets/actipulse_logo.png` and README screenshots.

## Contributors

| Team Member | Contributions |
|-------------|---------------|
| **Hayam Wahdan** | Exploratory Data Analysis (EDA) & Data Preprocessing, Smart Watch Sync Pipeline Design & Implementation, Synthetic Smartwatch Data Generation, Streamlit Application Development & Deployment, Repository Refactoring & Project Integration |
| **Hoda Elhamahmy** | Machine Learning Model Development & Training |
| **Nada Fahmy** | Model Evaluation, Performance Analysis & Documentation |

## Acknowledgments

This project was developed as part of the **AI Tools & Technologies Graduation Project**.

Dataset:
- **FitBit Fitness Tracker Data (Kaggle – Mobius)**

Reference Materials:
- Course materials and project requirements provided by the AI Tools & Technologies Program.