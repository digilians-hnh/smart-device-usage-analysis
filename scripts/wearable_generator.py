from datetime import datetime
import numpy as np


def clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


def generate_daily_reading(
    rng: np.random.Generator,
    timestamp: datetime,
    day_type: str = "auto",
    bmi: float = 26.5,
) -> dict:
    """
    Generate one realistic smartwatch reading.

    Parameters
    ----------
    rng
        NumPy random generator.

    timestamp
        Timestamp assigned to this reading.

    day_type
        One of:

        - auto
        - sedentary_workday
        - normal_workday
        - exercise_day
        - weekend_lazy
        - weekend_active

    bmi
        Current BMI for the simulated person.

    Returns
    -------
    dict
        Raw smartwatch measurements only.
    """

    if day_type == "auto":
        roll = rng.random()

        if roll < 0.30:
            day_type = "sedentary_workday"

        elif roll < 0.60:
            day_type = "normal_workday"

        elif roll < 0.80:
            day_type = "exercise_day"

        elif roll < 0.90:
            day_type = "weekend_lazy"

        else:
            day_type = "weekend_active"

    # Activity generation

    if day_type == "sedentary_workday":

        very_active = clip(rng.normal(6, 4), 0, 210)
        fairly_active = clip(rng.normal(8, 5), 0, 143)
        lightly_active = clip(rng.normal(140, 35), 0, 518)
        sedentary = clip(rng.normal(1050, 60), 330, 1440)

    elif day_type == "exercise_day":

        very_active = clip(rng.normal(55, 15), 0, 210)
        fairly_active = clip(rng.normal(30, 10), 0, 143)
        lightly_active = clip(rng.normal(230, 45), 0, 518)
        sedentary = clip(rng.normal(830, 60), 330, 1440)

    # ...remaining day types...

    total_minutes_asleep = clip(rng.normal(400, 50), 58, 796)
    time_in_bed = clip(
        total_minutes_asleep + rng.normal(35, 15),
        total_minutes_asleep,
        961,
    )

    activity_load = (
        very_active * 1.5
        + fairly_active
        + lightly_active * 0.2
    )

    avg_hr = clip(
        rng.normal(70 + activity_load * 0.06, 4),
        59.38,
        109.79,
    )

    max_hr = clip(
        avg_hr + rng.normal(45 + activity_load * 0.15, 10),
        avg_hr + 5,
        203,
    )

    return {
        "Timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "VeryActiveMinutes": round(very_active, 1),
        "FairlyActiveMinutes": round(fairly_active, 1),
        "LightlyActiveMinutes": round(lightly_active, 1),
        "SedentaryMinutes": round(sedentary, 1),
        "TotalMinutesAsleep": round(total_minutes_asleep, 1),
        "TotalTimeInBed": round(time_in_bed, 1),
        "AvgHeartRate": round(avg_hr, 1),
        "MaxHeartRate": round(max_hr, 1),
        "BMI": round(bmi, 2),
    }