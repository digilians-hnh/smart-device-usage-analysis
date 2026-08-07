"""
tests/test_models.py
---------------------
Lightweight smoke tests for the trained artifacts in `models/` and the
Smart Watch Sync data pipeline. These are integration-style checks, not
unit tests of ML quality -- they verify that every file the app depends on
is present, loads, and has the shape the app expects, so a broken/missing
artifact is caught in CI before it becomes a runtime error in Streamlit.

Run from the repository root:
    pytest tests/test_models.py -v
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
DATA_DIR = REPO_ROOT / "data"
APP_DIR = REPO_ROOT / "app"

# Make `app/` importable so we can reuse its real feature-engineering logic
# (utils.py) instead of re-implementing it here and risking drift.
sys.path.insert(0, str(APP_DIR))


CALORIES_MODEL_PATH = MODELS_DIR / "calories_rf_model.joblib"
CALORIES_FEATURES_PATH = MODELS_DIR / "calories_rf_features.joblib"
CALORIES_STATS_PATH = MODELS_DIR / "calories_rf_feature_stats.json"
ACTIVITY_MODEL_PATH = MODELS_DIR / "activity_rf_model.joblib"
ACTIVITY_FEATURES_PATH = MODELS_DIR / "activity_rf_features.joblib"
ACTIVITY_IMPUTER_PATH = MODELS_DIR / "activity_imputer.joblib"
ACTIVITY_ENCODER_PATH = MODELS_DIR / "activity_label_encoder.joblib"

# The trained *_model.joblib files are large binary artifacts that may not
# always be present in every checkout (e.g. kept out of version control, or
# pulled via Git LFS / a release asset). Skip -- rather than fail -- when
# they're genuinely absent, but still hard-fail on anything that IS present
# and broken.
requires_calories_model = pytest.mark.skipif(
    not CALORIES_MODEL_PATH.exists(),
    reason=f"{CALORIES_MODEL_PATH.name} not present in models/ -- add your trained model to run this test.",
)
requires_activity_model = pytest.mark.skipif(
    not ACTIVITY_MODEL_PATH.exists(),
    reason=f"{ACTIVITY_MODEL_PATH.name} not present in models/ -- add your trained model to run this test.",
)


# ============================================================================
# Feature list / stats artifacts (always expected to be present)
# ============================================================================
def test_calories_features_file_exists_and_loads():
    assert CALORIES_FEATURES_PATH.exists(), f"Missing {CALORIES_FEATURES_PATH}"
    features = joblib.load(CALORIES_FEATURES_PATH)
    assert isinstance(features, list) and len(features) > 0


def test_calories_feature_stats_file_is_valid_json():
    assert CALORIES_STATS_PATH.exists(), f"Missing {CALORIES_STATS_PATH}"
    with open(CALORIES_STATS_PATH) as f:
        stats = json.load(f)
    assert isinstance(stats, dict) and len(stats) > 0
    for feat, s in stats.items():
        assert {"min", "max", "mean"}.issubset(s.keys()), f"{feat} stats missing min/max/mean"
        assert s["min"] <= s["mean"] <= s["max"], f"{feat} has an inconsistent min/mean/max"


def test_activity_features_file_exists_and_loads():
    assert ACTIVITY_FEATURES_PATH.exists(), f"Missing {ACTIVITY_FEATURES_PATH}"
    features = joblib.load(ACTIVITY_FEATURES_PATH)
    assert isinstance(features, list) and len(features) > 0


def test_activity_imputer_exists_and_loads():
    assert ACTIVITY_IMPUTER_PATH.exists(), f"Missing {ACTIVITY_IMPUTER_PATH}"
    imputer = joblib.load(ACTIVITY_IMPUTER_PATH)
    assert hasattr(imputer, "transform")


def test_activity_label_encoder_exists_and_has_expected_classes():
    assert ACTIVITY_ENCODER_PATH.exists(), f"Missing {ACTIVITY_ENCODER_PATH}"
    encoder = joblib.load(ACTIVITY_ENCODER_PATH)
    classes = set(encoder.classes_)
    expected = {"Sedentary", "Lightly Active", "Moderately Active", "Very Active"}
    assert classes == expected, f"Unexpected activity classes: {classes}"


def test_calories_features_and_activity_features_are_consistent():
    """The features every calories input needs should all also be
    recognized (directly or via engineered fields) by the activity model's
    feature list, since utils.build_activity_input() reuses them."""
    calories_features = joblib.load(CALORIES_FEATURES_PATH)
    activity_features = joblib.load(ACTIVITY_FEATURES_PATH)
    # Every raw calories feature EXCEPT the ones the activity model derives
    # fresh (Calories, CaloriesPerActiveMins) should appear in both lists.
    derived_by_activity_model = {"Calories", "CaloriesPerActiveMins"}
    shared = set(calories_features) - derived_by_activity_model
    missing = shared - set(activity_features)
    assert not missing, f"Features used by build_activity_input are missing from activity model: {missing}"


# ============================================================================
# Trained model binaries (skipped gracefully if not present in the checkout)
# ============================================================================
@requires_calories_model
def test_calories_model_loads_and_predicts():
    model = joblib.load(CALORIES_MODEL_PATH)
    features = joblib.load(CALORIES_FEATURES_PATH)
    with open(CALORIES_STATS_PATH) as f:
        stats = json.load(f)

    row = {feat: stats[feat]["mean"] for feat in features}
    X = pd.DataFrame([row])[features]

    prediction = model.predict(X)
    assert len(prediction) == 1
    assert prediction[0] > 0, "Predicted calories should be a positive number"


@requires_activity_model
def test_activity_model_loads_and_predicts():
    model = joblib.load(ACTIVITY_MODEL_PATH)
    features = joblib.load(ACTIVITY_FEATURES_PATH)
    imputer = joblib.load(ACTIVITY_IMPUTER_PATH)
    encoder = joblib.load(ACTIVITY_ENCODER_PATH)

    # Reasonable placeholder values; this test checks the pipeline runs end
    # to end, not that the placeholder input is realistic.
    row = {feat: 0.0 for feat in features}
    X = pd.DataFrame([row])[features]
    X = imputer.transform(X)

    prediction = model.predict(X)
    label = encoder.inverse_transform(prediction)[0]
    assert label in set(encoder.classes_)


@requires_calories_model
@requires_activity_model
def test_full_prediction_pipeline_via_utils():
    """End-to-end check using the exact same utils.build_activity_input()
    helper app.py calls, so a regression in that shared plumbing is caught
    here too. Models are loaded directly with joblib (not through utils'
    st.cache_resource-wrapped loaders, which assume a live Streamlit
    runtime) to keep this test runnable under plain pytest."""
    import utils  # noqa: E402  (import here so sys.path patch above applies)

    model, features, stats = _load_calories_direct()
    activity_model, activity_features, activity_imputer, activity_encoder = _load_activity_direct()

    user_input = {feat: stats[feat]["mean"] for feat in features}
    X_input = pd.DataFrame([user_input])[features]
    calories_pred = model.predict(X_input)[0]

    activity_input = utils.build_activity_input(user_input, calories_pred, activity_features)
    activity_df = pd.DataFrame([activity_input])[activity_features]
    activity_df = activity_imputer.transform(activity_df)
    activity_pred = activity_model.predict(activity_df)
    activity_level = activity_encoder.inverse_transform(activity_pred)[0]

    assert calories_pred > 0
    assert activity_level in set(activity_encoder.classes_)

@requires_activity_model
def test_build_activity_input_preserves_feature_order():
    """
    Regression test to ensure build_activity_input()
    preserves the exact feature order expected by the
    trained Activity Level model.
    """

    import utils  # noqa: E402

    activity_features = joblib.load(ACTIVITY_FEATURES_PATH)

    user_input = {
        "VeryActiveMinutes": 30,
        "FairlyActiveMinutes": 20,
        "LightlyActiveMinutes": 200,
        "SedentaryMinutes": 900,
        "SleepEfficiency": 0.90,
        "TotalMinutesAsleep": 420,
        "TotalTimeInBed": 450,
        "AvgHeartRate": 72,
        "MaxHeartRate": 155,
        "DailyHeartRateRange": 83,
        "BMI": 25.5,
    }

    calories_prediction = 2450.0

    activity_input = utils.build_activity_input(
        user_input,
        calories_prediction,
        activity_features,
    )

    assert list(activity_input.keys()) == activity_features

    
def _load_calories_direct():
    model = joblib.load(CALORIES_MODEL_PATH)
    features = joblib.load(CALORIES_FEATURES_PATH)
    with open(CALORIES_STATS_PATH) as f:
        stats = json.load(f)
    return model, features, stats


def _load_activity_direct():
    model = joblib.load(ACTIVITY_MODEL_PATH)
    features = joblib.load(ACTIVITY_FEATURES_PATH)
    imputer = joblib.load(ACTIVITY_IMPUTER_PATH)
    encoder = joblib.load(ACTIVITY_ENCODER_PATH)
    return model, features, imputer, encoder


# ============================================================================
# Smart Watch Sync data pipeline
# ============================================================================
def test_watch_data_csv_exists_and_has_expected_columns():
    watch_csv = DATA_DIR / "watch_data.csv"
    assert watch_csv.exists(), f"Missing {watch_csv}. Run scripts/generate_watch_data.py first."
    df = pd.read_csv(watch_csv)
    expected_columns = {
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
    }
    assert expected_columns.issubset(df.columns)
    assert len(df) >= 1000, "Expected 1000+ synthetic rows in watch_data.csv"


def test_watch_data_is_chronological():
    watch_csv = DATA_DIR / "watch_data.csv"
    assert watch_csv.exists()
    df = pd.read_csv(watch_csv, parse_dates=["Timestamp"])
    assert df["Timestamp"].is_monotonic_increasing


def test_load_latest_watch_reading_computes_engineered_features():
    import utils  # noqa: E402

    reading, timestamp = utils.load_latest_watch_reading()
    assert reading is not None, "watch_data.csv should be present -- run scripts/generate_watch_data.py"
    assert timestamp is not None

    for key in ("SleepEfficiency", "ActiveToSedentaryRatio", "DailyHeartRateRange"):
        assert key in reading

    assert 0 <= reading["SleepEfficiency"] <= 1.5
    assert reading["DailyHeartRateRange"] == pytest.approx(
        reading["MaxHeartRate"] - reading["AvgHeartRate"]
    )


# ============================================================================
# Recommendation engine (pure rule-based, no ML model involved)
# ============================================================================
def test_recommendations_module_importable_and_functional():
    import recommendations  # noqa: E402

    assert recommendations.derive_activity_level(0) == "Sedentary"
    assert recommendations.derive_activity_level(20000) == "Very Active"
    assert recommendations.derive_activity_level(None) == "Unknown"

    tips = recommendations.generate_recommendations(
        "Sedentary", 1200, {"Steps": 1000, "SedentaryMinutes": 1100, "TotalMinutesAsleep": 300, "TotalDistance": 0.1}
    )
    assert isinstance(tips, list) and len(tips) > 0
    assert all(isinstance(t, str) for t in tips)
