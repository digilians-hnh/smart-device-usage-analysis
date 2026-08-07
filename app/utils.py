"""
utils.py
--------
Non-UI helper layer for the ActiPulse Streamlit app: path configuration,
model/asset loading, feature-category grouping, the Smart Watch Sync data
pipeline, and the small prediction-input builder used after the Calories
model runs.

Everything here is functionally IDENTICAL to what used to live inline in
app.py — this file only exists so app.py can stay focused on the Streamlit
UI. No model is trained, retrained, or altered here; this is the input /
plumbing layer only.

All paths are built with pathlib relative to the repository root, so the
app works the same regardless of the current working directory it's
launched from -- required for it to run correctly both locally and on
Streamlit Community Cloud.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import streamlit as st

# ============================================================================
# PATH CONFIGURATION (pathlib everywhere -- no hardcoded/relative paths)
# ============================================================================

# This file lives at <repo_root>/app/utils.py, so the repo root is one
# level up from this file's own directory.
BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"

LOGO_PATH = ASSETS_DIR / "actipulse_logo.png"

######## SMART WATCH SYNC ########

# Path to the "live" wearable log. New rows appended here (by a real device,
# or by scripts/simulate_watch_device.py) automatically become the newest
# reading -- the user never has to re-upload anything.
WATCH_CSV_PATH = DATA_DIR / "watch_data.csv"

######## END SMART WATCH SYNC ########


# ============================================================================
# MODEL / ASSET LOADING -- UNCHANGED LOGIC (just relocated + pathlib'd)
# ============================================================================

@st.cache_resource
def load_model():
    """
    Load the trained Calories Random Forest Regressor together with its
    feature list and feature statistics used to configure Manual Entry mode.
    """
    model = joblib.load(MODELS_DIR / "calories_rf_model.joblib")
    features = joblib.load(MODELS_DIR / "calories_rf_features.joblib")

    with open(MODELS_DIR / "calories_rf_feature_stats.json") as f:
        stats = json.load(f)

    return model, features, stats


@st.cache_resource
def load_activity_model():
    """
    Load the trained Activity Level Random Forest Classifier together with
    its feature list, imputer, and label encoder.
    """
    model = joblib.load(MODELS_DIR / "activity_rf_model.joblib")
    features = joblib.load(MODELS_DIR / "activity_rf_features.joblib")
    imputer = joblib.load(MODELS_DIR / "activity_imputer.joblib")
    label_encoder = joblib.load(MODELS_DIR / "activity_label_encoder.joblib")

    return model, features, imputer, label_encoder


# ============================================================================
# FEATURE -> CATEGORY MAPPING (presentation only)
# ============================================================================

def categorize_feature(name: str) -> str:
    """
    Group features into UI categories.
    """
    n = name.lower()

    if "heart" in n:
        return "Heart Rate"

    if "sleep" in n or "bed" in n:
        return "Sleep Metrics"

    if (
        "bmi" in n
        or "age" in n
        or "weight" in n
        or "height" in n
        or "gender" in n
    ):
        return "Personal Information"

    if any(
        keyword in n
        for keyword in [
            "active",
            "sedentary",
            "steps",
            "distance",
            "minutes",
        ]
    ):
        return "Activity Metrics"

    return "Additional Features"


def group_features_by_category(
    features: list[str],
    preferred_order: list[str],
) -> tuple[dict, list[str]]:
    """
    Group trained features by presentation category while preserving the
    original feature ordering inside each category.
    """
    grouped: dict[str, list[str]] = {}

    for feature in features:
        category = categorize_feature(feature)
        grouped.setdefault(category, []).append(feature)

    ordered_categories = [
        category
        for category in preferred_order
        if category in grouped
    ]

    ordered_categories += [
        category
        for category in grouped
        if category not in ordered_categories
    ]

    return grouped, ordered_categories


# ============================================================================
######## SMART WATCH SYNC ########
# ============================================================================

def load_latest_watch_reading() -> tuple[Optional[dict], Optional[str]]:
    """
    Read the latest wearable record from watch_data.csv.

    Only RAW smartwatch measurements are stored in the CSV.

    The engineered features required by the ML models are computed here:

    - SleepEfficiency
    - ActiveToSedentaryRatio
    - DailyHeartRateRange

    Returns
    -------
    tuple
        (user_input_dict, timestamp)

        Returns (None, None) if the CSV does not exist or is empty.
    """

    if not WATCH_CSV_PATH.exists():
        return None, None

    columns = [
        "Timestamp",
        "VeryActiveMinutes",
        "FairlyActiveMinutes",
        "LightlyActiveMinutes",
        "SedentaryMinutes",
        "TotalMinutesAsleep",
        "TotalTimeInBed",
        "AvgHeartRate",
        "MaxHeartRate",
        "BMI",
    ]

    watch_df = pd.read_csv(
        WATCH_CSV_PATH,
        usecols=columns,
    )

    if watch_df.empty:
        return None, None

    # Chronological log → newest row
    latest = watch_df.iloc[-1]

    very_active = float(latest["VeryActiveMinutes"])
    fairly_active = float(latest["FairlyActiveMinutes"])
    lightly_active = float(latest["LightlyActiveMinutes"])
    sedentary = float(latest["SedentaryMinutes"])

    total_asleep = float(latest["TotalMinutesAsleep"])
    time_in_bed = float(latest["TotalTimeInBed"])

    avg_hr = float(latest["AvgHeartRate"])
    max_hr = float(latest["MaxHeartRate"])

    bmi = float(latest["BMI"])

    # ------------------------------------------------------------------
    # Engineered features
    # ------------------------------------------------------------------

    sleep_efficiency = (
        total_asleep / time_in_bed
        if time_in_bed
        else 0.0
    )

    active_to_sedentary_ratio = (
        (
            very_active
            + fairly_active
            + lightly_active
        )
        / sedentary
        if sedentary
        else 0.0
    )

    daily_hr_range = max_hr - avg_hr

    reading = {
        "VeryActiveMinutes": very_active,
        "FairlyActiveMinutes": fairly_active,
        "LightlyActiveMinutes": lightly_active,
        "SedentaryMinutes": sedentary,
        "TotalMinutesAsleep": total_asleep,
        "TotalTimeInBed": time_in_bed,
        "SleepEfficiency": sleep_efficiency,
        "ActiveToSedentaryRatio": active_to_sedentary_ratio,
        "AvgHeartRate": avg_hr,
        "MaxHeartRate": max_hr,
        "DailyHeartRateRange": daily_hr_range,
        "BMI": bmi,
    }

    return reading, str(latest["Timestamp"])


######## END SMART WATCH SYNC ########


# ============================================================================
# PREDICTION HELPERS -- UNCHANGED LOGIC
# ============================================================================

def build_activity_input(
    user_input: dict,
    calories_pred: float,
    activity_features: list[str],
) -> dict:
    """
    Build the feature vector for the Activity Level classifier.

    Logic is identical to the original implementation that previously lived
    inside app.py.
    """
    activity_input: dict = {}

    active_minutes = (
        user_input.get("VeryActiveMinutes", 0)
        + user_input.get("FairlyActiveMinutes", 0)
        + user_input.get("LightlyActiveMinutes", 0)
    )

    sedentary_minutes = max(
        user_input.get("SedentaryMinutes", 0),
        1,
    )

    for feature in activity_features:

        if feature == "Calories":
            activity_input[feature] = calories_pred

        elif feature == "CaloriesPerActiveMins":
            activity_input[feature] = calories_pred / max(active_minutes, 1)

        elif feature == "ActiveToSedentaryRatio":
            activity_input[feature] = (
                active_minutes / sedentary_minutes
            )

        else:
            activity_input[feature] = user_input.get(feature, 0)

    return activity_input