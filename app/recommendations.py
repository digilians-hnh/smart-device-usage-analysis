"""
recommendations.py
-------------------
Deployment-only enhancement. NOT part of the ML pipeline.

Contains two rule-based (non-ML) helpers used by app.py after a prediction
has already been made by the trained Random Forest Calories regressor:

1. derive_activity_level(steps)
   Rule-based ActivityLevel bucketing from TotalSteps, using the exact same
   WHO/CDC thresholds originally used in Preprocessing_EDA.ipynb (Section 9)
   to LABEL ActivityLevel from TotalSteps. TotalSteps is a leakage feature
   for the trained models (excluded from model_df), so it is never passed
   to the Calories regressor -- it is only used here, in the UI layer, to
   classify activity level for display + recommendation purposes.

2. generate_recommendations(activity_prediction, calories_prediction, user_inputs)
   A pure rule-based recommendation system. Takes the (rule-derived) activity
   level, the (model-predicted) calories value, and the raw user inputs, and
   returns a list of friendly, personalized recommendation strings.

Nothing in this file trains, loads, or calls a machine learning model.
All thresholds are named constants up top so the rules are easy to tune or
extend later without touching the logic below.
"""

from __future__ import annotations

STEPS_SEDENTARY_MAX = 4999
STEPS_LIGHTLY_ACTIVE_MAX = 7499
STEPS_MODERATELY_ACTIVE_MAX = 9999

STEPS_LOW_MAX = 4999
STEPS_MID_MAX = 9999

SEDENTARY_MINUTES_HIGH = 1000

SLEEP_MINUTES_LOW = 420
SLEEP_MINUTES_HIGH = 540

DISTANCE_VERY_LOW_KM = 0.2

CALORIES_VERY_LOW = 1580
CALORIES_HIGH = 3300

ACTIVITY_LEVELS = ["Sedentary", "Lightly Active", "Moderately Active", "Very Active"]
ACTIVITY_LEVEL_ICONS = {
    "Sedentary": "🔴",
    "Lightly Active": "🟡",
    "Moderately Active": "🟢",
    "Very Active": "🔵",
}


def derive_activity_level(steps):
    """Rule-based ActivityLevel classification from daily step count.

    Not a machine learning model -- a direct port of the WHO/CDC threshold
    rule used to generate the original ActivityLevel labels during
    preprocessing, so the displayed category stays consistent with how the
    project defines these four classes.
    """
    if steps is None:
        return "Unknown"
    if steps < 0:
        steps = 0
    if steps <= STEPS_SEDENTARY_MAX:
        return "Sedentary"
    if steps <= STEPS_LIGHTLY_ACTIVE_MAX:
        return "Lightly Active"
    if steps <= STEPS_MODERATELY_ACTIVE_MAX:
        return "Moderately Active"
    return "Very Active"


def _activity_level_rules(activity_prediction):
    msgs = []
    if activity_prediction == "Sedentary":
        msgs += [
            "🚶 Try to fit in a daily walk, even a short one.",
            "⏰ Stand up and move for a minute or two every hour.",
            "📈 Start small and gradually increase your activity level.",
        ]
    elif activity_prediction == "Lightly Active":
        msgs += [
            "🚶 Try adding 15–20 minutes of active movement to your day.",
            "🎯 Aim to work your way up to Moderately Active.",
            "🔄 Consistency matters more than intensity — keep it up daily.",
        ]
    elif activity_prediction == "Moderately Active":
        msgs += [
            "✅ Great job maintaining a healthy activity level.",
            "💪 Keep up your current routine — it's working.",
            "🔧 Look for small ways to push a little further.",
        ]
    elif activity_prediction == "Very Active":
        msgs += [
            "🎉 Excellent work staying very active!",
            "💧 Stay hydrated throughout the day.",
            "🛌 Prioritize proper recovery between active days.",
            "😴 Keep maintaining a healthy sleep schedule.",
        ]
    return msgs


def _steps_rules(steps):
    if steps is None:
        return []
    if steps < STEPS_LOW_MAX + 1:
        return ["📉 Increase your daily steps — every bit of extra walking helps."]
    if steps <= STEPS_MID_MAX:
        return ["🚶 Try reaching 8,000–10,000 daily steps."]
    return ["🏆 Great job — you're hitting a strong daily step count!"]


def _sedentary_rules(sedentary_minutes):
    if sedentary_minutes is None:
        return []
    if sedentary_minutes > SEDENTARY_MINUTES_HIGH:
        return ["⏰ Take a short walking break every hour if sitting for long periods."]
    return []


def _sleep_rules(sleep_minutes):
    if sleep_minutes is None:
        return []
    if sleep_minutes < SLEEP_MINUTES_LOW:
        return ["😴 Aim for at least 7 hours of sleep."]
    if sleep_minutes > SLEEP_MINUTES_HIGH:
        return ["🌙 Great job maintaining a healthy sleep duration!"]
    return []


def _distance_rules(distance_km):
    if distance_km is None:
        return []
    if distance_km < DISTANCE_VERY_LOW_KM:
        return ["🌳 Consider fitting in a short outdoor walk today."]
    return []


def _calories_rules(calories_prediction, activity_prediction):
    if calories_prediction is None:
        return []
    msgs = []
    if calories_prediction < CALORIES_VERY_LOW:
        msgs.append("🔥 Suggest increasing physical activity to boost calorie burn.")
    if calories_prediction > CALORIES_HIGH and activity_prediction == "Very Active":
        msgs.append("🎉 Fantastic! Your high activity level is really paying off in calories burned.")
    return msgs


def generate_recommendations(activity_prediction, calories_prediction, user_inputs):
    """Build a list of personalized, friendly recommendation strings.

    Parameters
    ----------
    activity_prediction : str
        One of ACTIVITY_LEVELS, e.g. from derive_activity_level(steps).
    calories_prediction : float
        The model-predicted calories burned value. Not modified here.
    user_inputs : dict
        Raw user-provided values. Recognized (optional) keys:
            "Steps", "SedentaryMinutes", "TotalMinutesAsleep",
            "TotalDistance" (km)
        Missing keys are simply skipped -- no rule errors out on absent data.

    Returns
    -------
    list[str]
        Ordered, deduplicated recommendation strings ready to render.
    """
    steps = user_inputs.get("Steps")
    sedentary_minutes = user_inputs.get("SedentaryMinutes")
    sleep_minutes = user_inputs.get("TotalMinutesAsleep")
    distance_km = user_inputs.get("TotalDistance")

    recommendations = []
    recommendations += _activity_level_rules(activity_prediction)
    recommendations += _steps_rules(steps)
    recommendations += _sedentary_rules(sedentary_minutes)
    recommendations += _sleep_rules(sleep_minutes)
    recommendations += _distance_rules(distance_km)
    recommendations += _calories_rules(calories_prediction, activity_prediction)

    seen = set()
    deduped = []
    for msg in recommendations:
        if msg in seen:
            continue
        seen.add(msg)
        deduped.append(msg)

    if not deduped:
        deduped.append("👍 Keep up your current habits and check back after your next sync.")

    return deduped
