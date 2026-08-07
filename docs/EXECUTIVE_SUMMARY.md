# Executive Summary

**Smart Device Usage Analysis: Leakage-Free Activity Classification from Wearable Data**

I built a machine learning pipeline that classifies a FitBit user's daily activity level (Sedentary → Very Active, per WHO/CDC step thresholds) **without using step count itself** — the goal was to test whether intensity minutes, sleep, and heart-rate signals alone carry the same information, with rigorous safeguards against label leakage.

**What I did:**
- Cleaned and integrated 850 daily records across 33 users from six FitBit data sources (activity, sleep, per-second heart rate, weight), with a wear-time filter and a two-stage, triple-verified leakage-prevention architecture separating exploratory (33-column) and modelling (25-column, leakage-free) datasets.
- Engineered behavioral features (sleep efficiency, active-to-sedentary ratio, calories-per-active-minute, heart-rate range) and evaluated three model families — **Random Forest, XGBoost, and an LSTM** — under an identical **33-fold Leave-One-User-Out cross-validation** protocol, the correct way to test generalization to a brand-new user rather than a familiar one.
- Ran a parallel regression task predicting daily calorie burn, and cross-checked feature importance across three independent methods: Gini importance, SHAP values, and LSTM gradient saliency.

**Key results:**
- Random Forest reached the best classification performance (macro-F1 0.52), statistically tied with XGBoost (0.50) but significantly ahead of the LSTM (0.38) — consistent with tree ensembles outperforming deep learning on small tabular datasets.
- All three interpretability methods independently agreed that **very-active minutes** is the single strongest predictor of activity level, with no step data involved.
- XGBoost's calorie regressor cut prediction error by ~64% versus a naive baseline (RMSE 223 vs. 624).
- Statistical testing (paired Wilcoxon, Spearman correlation) backed every major comparison rather than relying on point estimates alone.

**Skills demonstrated:** end-to-end data pipeline design, label-leakage prevention, subject-independent (grouped) cross-validation, nested hyperparameter tuning, class-imbalance handling (SMOTE + class weighting), multi-method model interpretability (SHAP, gradient saliency), and rigorous statistical model comparison.
