"""
ML Phase — Smart Device Usage Analysis
Implements "Section 17 – Next Steps" from Preprocessing_EDA_Revised.ipynb:

  1. Load model_preprocessed.parquet (leakage-free)
  2. Leave-One-User-Out outer CV (equivalent to GroupKFold(n_splits=n_users, groups=Id))
  3. SMOTE applied to the TRAIN partition only, inside an imblearn Pipeline
  4. Random Forest classifier, hyperparameters tuned via inner grouped CV + grid search
  5. XGBoost classifier, same protocol, + SHAP values
  6. LSTM on 7-day sliding windows per user, also evaluated under LOUO
  7. macro-F1 / per-class precision-recall / confusion matrix, all under LOUO
  8. Feature importance comparison: Gini (RF) vs SHAP (XGBoost) vs gradient saliency (LSTM)

Answers RQ1-RQ4 from the project proposal.

Usage:
    python ml_pipeline.py --data model_preprocessed.parquet
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

import xgboost as xgb
import shap

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
SEQ_LEN = 7  # LSTM sliding window length (days), per proposal Section 4.3

ACTIVITY_LEVELS = ["Sedentary", "Lightly Active", "Moderately Active", "Very Active"]

# Must mirror CLASSIFICATION_PREDICTORS from Preprocessing_EDA_Revised.ipynb (cell defining
# the approved predictor whitelist). Kept in sync manually — if the notebook's list changes,
# update this list to match.
CLASSIFICATION_PREDICTORS = [
    "VeryActiveMinutes", "FairlyActiveMinutes", "LightlyActiveMinutes", "SedentaryMinutes",
    "Calories",
    "TotalMinutesAsleep", "TotalTimeInBed", "HasSleepData", "SleepEfficiency",
    "ActiveToSedentaryRatio", "CaloriesPerActiveMins",
    "AvgHeartRate", "MaxHeartRate", "HasHRData", "DailyHeartRateRange",
    "BMI", "HasWeightData",
]
BINARY_FLAGS = ("HasSleepData", "HasHRData", "HasWeightData")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(path):
    """Load model_preprocessed.parquet and derive the classification feature set
    exactly as notebook cell 174 (features_clf) does."""
    df = pd.read_parquet(path)

    features_clf = [
        f for f in CLASSIFICATION_PREDICTORS
        if f in df.columns and f not in BINARY_FLAGS and f != "SleepCategory"
    ]

    required = features_clf + ["ActivityLevel", "Id", "ActivityDate"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns in {path}: {missing}")

    df = df.copy()
    df["ActivityDate"] = pd.to_datetime(df["ActivityDate"])
    df = df.sort_values(["Id", "ActivityDate"]).reset_index(drop=True)

    le = LabelEncoder()
    le.fit(ACTIVITY_LEVELS)
    # Coerce to the canonical order even if the parquet stores different category order
    df["ActivityLevel_enc"] = le.transform(df["ActivityLevel"].astype(str))

    print(f"Loaded {path}: {df.shape[0]} rows, {df['Id'].nunique()} users")
    print(f"Feature set ({len(features_clf)} features): {features_clf}")
    print("Class distribution:")
    print(df["ActivityLevel"].value_counts().reindex(ACTIVITY_LEVELS).to_string())

    return df, features_clf, le


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
class SafeSMOTE(SMOTE):
    """SMOTE needs k_neighbors < smallest class count. Grid search calls fit_resample
    on many different inner-CV subsets of varying size, so a k fixed up front can break
    on a smaller split even if it was safe for the full training set. This subclass
    re-checks the smallest class count at fit_resample time and shrinks k accordingly
    (or skips resampling entirely if a class has only 1 sample)."""

    def fit_resample(self, X, y, **kwargs):
        min_count = pd.Series(np.asarray(y)).value_counts().min()
        if min_count <= 1:
            return X, y
        requested_k = self.k_neighbors if isinstance(self.k_neighbors, int) else 5
        self.k_neighbors = max(1, min(requested_k, min_count - 1))
        return super().fit_resample(X, y, **kwargs)


def _inner_cv_splits(groups_train, requested=5):
    n_groups = groups_train.nunique()
    return max(2, min(requested, n_groups))


def aggregate_report(y_true, y_pred, label_encoder, model_name):
    print(f"\n{'=' * 70}\n{model_name} — Aggregated LOUO performance (all folds pooled)\n{'=' * 70}")
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Macro-F1: {macro_f1:.4f}\n")
    print(classification_report(
        y_true, y_pred,
        labels=list(range(len(ACTIVITY_LEVELS))),
        target_names=ACTIVITY_LEVELS,
        zero_division=0,
    ))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(ACTIVITY_LEVELS))))
    cm_df = pd.DataFrame(cm, index=ACTIVITY_LEVELS, columns=ACTIVITY_LEVELS)
    print("Confusion matrix (rows=true, cols=predicted):")
    print(cm_df.to_string())
    return {"macro_f1": macro_f1, "confusion_matrix": cm_df}


# ---------------------------------------------------------------------------
# Random Forest — LOUO + inner grid search
# ---------------------------------------------------------------------------
RF_PARAM_GRID = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [None, 10, 20],
    "clf__min_samples_split": [2, 5],
}


def build_rf_pipeline():
    return ImbPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("smote", SafeSMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def run_rf_louo(X, y, groups, features, inner_splits=5, param_grid=None):
    param_grid = param_grid or RF_PARAM_GRID
    logo = LeaveOneGroupOut()
    all_true, all_pred, fold_log, importances = [], [], [], []

    for fold_i, (tr_idx, te_idx) in enumerate(logo.split(X, y, groups)):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        g_tr = groups.iloc[tr_idx]

        pipe = build_rf_pipeline()

        cv = GroupKFold(n_splits=_inner_cv_splits(g_tr, inner_splits))
        gs = GridSearchCV(pipe, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(X_tr, y_tr, groups=g_tr)

        best = gs.best_estimator_
        y_pred = best.predict(X_te)
        all_true.extend(y_te)
        all_pred.extend(y_pred)
        importances.append(best.named_steps["clf"].feature_importances_)
        fold_log.append({
            "fold": fold_i, "left_out_user": str(groups.iloc[te_idx].iloc[0]),
            "best_params": gs.best_params_, "n_test": len(te_idx),
        })
        print(f"  [RF]  fold {fold_i + 1:>2}/{groups.nunique()} "
              f"(user {groups.iloc[te_idx].iloc[0]})  best={gs.best_params_}")

    mean_importance = pd.Series(np.mean(importances, axis=0), index=features).sort_values(ascending=False)
    return {"y_true": all_true, "y_pred": all_pred, "fold_log": fold_log, "importance": mean_importance}


# ---------------------------------------------------------------------------
# XGBoost — LOUO + inner grid search + SHAP
# ---------------------------------------------------------------------------
XGB_PARAM_GRID = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [3, 6],
    "clf__learning_rate": [0.05, 0.1],
}


def build_xgb_pipeline(num_class):
    return ImbPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("smote", SafeSMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
        ("clf", xgb.XGBClassifier(
            objective="multi:softprob", num_class=num_class,
            eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])


def run_xgb_louo(X, y, groups, features, num_class, inner_splits=5, param_grid=None):
    param_grid = param_grid or XGB_PARAM_GRID
    logo = LeaveOneGroupOut()
    all_true, all_pred, fold_log = [], [], []
    shap_rows = []

    for fold_i, (tr_idx, te_idx) in enumerate(logo.split(X, y, groups)):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        g_tr = groups.iloc[tr_idx]

        pipe = build_xgb_pipeline(num_class)

        cv = GroupKFold(n_splits=_inner_cv_splits(g_tr, inner_splits))
        gs = GridSearchCV(pipe, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(X_tr, y_tr, groups=g_tr)

        best = gs.best_estimator_
        y_pred = best.predict(X_te)
        all_true.extend(y_te)
        all_pred.extend(y_pred)
        fold_log.append({
            "fold": fold_i, "left_out_user": str(groups.iloc[te_idx].iloc[0]),
            "best_params": gs.best_params_, "n_test": len(te_idx),
        })
        print(f"  [XGB] fold {fold_i + 1:>2}/{groups.nunique()} "
              f"(user {groups.iloc[te_idx].iloc[0]})  best={gs.best_params_}")

        # SHAP on the held-out user's rows, using the fold's fitted booster
        imputed_te = best.named_steps["impute"].transform(X_te)
        explainer = shap.TreeExplainer(best.named_steps["clf"])
        sv = explainer.shap_values(imputed_te)
        # shap_values shape can be (n_classes, n_samples, n_features) or (n_samples, n_features, n_classes)
        sv = np.array(sv)
        if sv.ndim == 3 and sv.shape[0] == num_class:
            mean_abs = np.mean(np.abs(sv), axis=(0, 1))
        elif sv.ndim == 3:
            mean_abs = np.mean(np.abs(sv), axis=(0, 2))
        else:
            mean_abs = np.mean(np.abs(sv), axis=0)
        shap_rows.append(mean_abs)

    mean_shap = pd.Series(np.mean(shap_rows, axis=0), index=features).sort_values(ascending=False)
    return {"y_true": all_true, "y_pred": all_pred, "fold_log": fold_log, "importance": mean_shap}


# ---------------------------------------------------------------------------
# LSTM — 7-day sliding windows, LOUO, gradient saliency
# ---------------------------------------------------------------------------
def build_sequences(df, features, seq_len=SEQ_LEN):
    """Slide a seq_len-day window per user; label = ActivityLevel of the window's last day."""
    seqs, labels, seq_user = [], [], []
    for uid, g in df.groupby("Id"):
        g = g.sort_values("ActivityDate")
        feats = g[features].to_numpy(dtype=float)
        labs = g["ActivityLevel_enc"].to_numpy()
        for i in range(len(g) - seq_len + 1):
            seqs.append(feats[i:i + seq_len])
            labels.append(labs[i + seq_len - 1])
            seq_user.append(uid)
    return np.array(seqs), np.array(labels), np.array(seq_user)


def build_lstm(n_timesteps, n_features, n_classes):
    from tensorflow.keras import layers, models
    model = models.Sequential([
        layers.Input(shape=(n_timesteps, n_features)),
        layers.LSTM(64, dropout=0.3, return_sequences=True),
        layers.LSTM(32, dropout=0.2),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf_optimizer(), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def tf_optimizer():
    from tensorflow.keras.optimizers import Adam
    return Adam(learning_rate=1e-3)


def gradient_saliency(model, X):
    """Mean |dP(pred_class)/dX| over all samples and timesteps -> one score per feature."""
    import tensorflow as tf
    X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(X_tensor)
        preds = model(X_tensor, training=False)
        top_class = tf.argmax(preds, axis=1)
        gathered = tf.gather(preds, top_class, batch_dims=1)
    grads = tape.gradient(gathered, X_tensor).numpy()
    return np.mean(np.abs(grads), axis=(0, 1))  # average over samples & timesteps -> per-feature


def run_lstm_louo(df, features, epochs=60, patience=6, seq_len=SEQ_LEN, batch_size=32):
    from tensorflow.keras.callbacks import EarlyStopping

    X_seq, y_seq, seq_user = build_sequences(df, features, seq_len)
    n_classes = len(ACTIVITY_LEVELS)
    logo = LeaveOneGroupOut()

    all_true, all_pred, fold_log, saliency_rows = [], [], [], []
    users = pd.unique(seq_user)

    for fold_i, (tr_idx, te_idx) in enumerate(logo.split(X_seq, y_seq, seq_user)):
        X_tr, X_te = X_seq[tr_idx], X_seq[te_idx]
        y_tr, y_te = y_seq[tr_idx], y_seq[te_idx]
        if len(X_te) == 0:
            continue

        # Impute (train-fold medians) + scale (train-fold stats), applied per-timestep
        n_feat = X_tr.shape[2]
        flat_tr = X_tr.reshape(-1, n_feat)
        medians = np.nanmedian(flat_tr, axis=0)
        for arr in (X_tr, X_te):
            for j in range(n_feat):
                col = arr[:, :, j]
                col[np.isnan(col)] = medians[j]

        scaler = StandardScaler()
        flat_tr = X_tr.reshape(-1, n_feat)
        scaler.fit(flat_tr)
        X_tr = scaler.transform(X_tr.reshape(-1, n_feat)).reshape(X_tr.shape)
        X_te = scaler.transform(X_te.reshape(-1, n_feat)).reshape(X_te.shape)

        class_weight = None
        classes_present = np.unique(y_tr)
        if len(classes_present) > 1:
            weights = compute_class_weight("balanced", classes=classes_present, y=y_tr)
            class_weight = {int(c): float(w) for c, w in zip(classes_present, weights)}

        model = build_lstm(seq_len, n_feat, n_classes)
        model.fit(
            X_tr, y_tr,
            validation_split=0.15 if len(X_tr) > 20 else 0.0,
            epochs=epochs, batch_size=batch_size, class_weight=class_weight,
            callbacks=[EarlyStopping(monitor="loss", patience=patience, restore_best_weights=True)],
            verbose=0,
        )

        y_pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
        all_true.extend(y_te)
        all_pred.extend(y_pred)
        fold_log.append({"fold": fold_i, "left_out_user": str(users[fold_i] if fold_i < len(users) else te_idx),
                          "n_test": len(te_idx)})
        saliency_rows.append(gradient_saliency(model, X_te))
        print(f"  [LSTM] fold {fold_i + 1:>2}/{len(users)}  n_test_windows={len(te_idx)}")

    mean_saliency = pd.Series(np.mean(saliency_rows, axis=0), index=features).sort_values(ascending=False)
    return {"y_true": all_true, "y_pred": all_pred, "fold_log": fold_log, "importance": mean_saliency,
            "n_sequences": len(X_seq)}


# ---------------------------------------------------------------------------
# Comparison / research-question summary
# ---------------------------------------------------------------------------
def compare_models(results, out_path="model_comparison.json"):
    summary = {name: {"macro_f1": f1_score(r["y_true"], r["y_pred"], average="macro")}
               for name, r in results.items()}
    comp_df = pd.DataFrame(summary).T.sort_values("macro_f1", ascending=False)
    print(f"\n{'=' * 70}\nMODEL COMPARISON (macro-F1, all under Leave-One-User-Out)\n{'=' * 70}")
    print(comp_df.to_string())

    importance_table = pd.DataFrame({name: r["importance"] for name, r in results.items()})
    print(f"\n{'=' * 70}\nFEATURE IMPORTANCE COMPARISON (Gini vs SHAP vs Gradient Saliency)\n{'=' * 70}")
    print(importance_table.round(4).to_string())

    with open(out_path, "w") as f:
        json.dump({"macro_f1": summary}, f, indent=2)
    importance_table.to_csv("feature_importance_comparison.csv")

    return comp_df, importance_table


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="model_preprocessed.parquet")
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--lstm-epochs", type=int, default=60)
    parser.add_argument("--skip-lstm", action="store_true", help="skip the LSTM stage (slow on CPU)")
    args = parser.parse_args()

    df, features, le = load_data(args.data)
    X = df[features]
    y = df["ActivityLevel_enc"].to_numpy()
    groups = df["Id"]
    n_classes = len(ACTIVITY_LEVELS)

    results = {}

    print("\n" + "#" * 70 + "\n# STEP 4 — Random Forest (LOUO + grid search)\n" + "#" * 70)
    rf_res = run_rf_louo(X, y, groups, features, inner_splits=args.inner_splits)
    aggregate_report(rf_res["y_true"], rf_res["y_pred"], le, "Random Forest")
    results["RandomForest"] = rf_res

    print("\n" + "#" * 70 + "\n# STEP 5 — XGBoost (LOUO + grid search + SHAP)\n" + "#" * 70)
    xgb_res = run_xgb_louo(X, y, groups, features, n_classes, inner_splits=args.inner_splits)
    aggregate_report(xgb_res["y_true"], xgb_res["y_pred"], le, "XGBoost")
    results["XGBoost"] = xgb_res

    if not args.skip_lstm:
        print("\n" + "#" * 70 + "\n# STEP 6 — LSTM on 7-day windows (LOUO + gradient saliency)\n" + "#" * 70)
        lstm_res = run_lstm_louo(df, features, epochs=args.lstm_epochs)
        aggregate_report(lstm_res["y_true"], lstm_res["y_pred"], le, "LSTM")
        results["LSTM"] = lstm_res

    print("\n" + "#" * 70 + "\n# STEP 7-8 — Comparison + Feature Importance (RQ1-RQ4)\n" + "#" * 70)
    compare_models(results)

    print("\nDone. Saved: model_comparison.json, feature_importance_comparison.csv")


if __name__ == "__main__":
    main()
