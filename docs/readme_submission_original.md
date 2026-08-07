# Smart Device Usage Analysis — Project Submission

## Structure

- **01_Proposal/** — the original project proposal.
- **02_Preprocessing_EDA/** — data cleaning, feature engineering, and exploratory analysis
  notebook. Produces `model_preprocessed.parquet`, the leakage-free dataset used by the ML phase.
- **03_ML_Phase/** — classification models (Random Forest, XGBoost, LSTM), all evaluated
  under Leave-One-User-Out cross-validation, per the proposal's methodology.
  - `ml_pipeline.py` — full training/evaluation code.
  - `RESULTS.md` — final results and answers to the project's research questions (RQ1–RQ4).
  - `results/` — raw run logs, model comparison, and feature-importance tables.
- **04_Deployment/** — a Streamlit app that serves the (leakage-free) Random Forest
  Calories regressor for interactive use, plus the notebook cell used to export it.

## How to reproduce

1. Run `02_Preprocessing_EDA/Preprocessing_EDA.ipynb` end-to-end to generate
   `model_preprocessed.parquet`.
2. Run `03_ML_Phase/ml_pipeline.py --data model_preprocessed.parquet` to reproduce the
   classification results (requires `03_ML_Phase/requirements_ml_pipeline.txt`).
3. (Optional) Run `04_Deployment/app.py` with Streamlit to try the Calories prediction app.

## Summary of results

See `03_ML_Phase/RESULTS.md` for full details. Headline: Random Forest was the strongest
classifier (macro-F1 0.635), ahead of XGBoost (0.615) and an LSTM on 7-day windows (0.530).
Activity-intensity features (led by `VeryActiveMinutes`) were the most important predictors
across all three models and all three importance methods (Gini, SHAP, gradient saliency).
