"""
######## SMART WATCH SYNC ########
generate_watch_data.py

Generates a realistic synthetic `watch_data.csv` that simulates ONE person
wearing a smartwatch every day over ~3 years.

This script writes ONLY the raw wearable measurements the CSV is allowed to
contain. All derived / engineered features (SleepEfficiency,
ActiveToSedentaryRatio, DailyHeartRateRange) are intentionally NOT written
here -- they are computed live inside app/utils.py, exactly like a real
wearable pipeline would compute them on-device or in the cloud before
scoring a model.

Run (from anywhere, e.g. the repo root):
    python scripts/generate_watch_data.py

Output:
    data/watch_data.csv  (repo-root-relative, via pathlib -- not CWD-dependent)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

# This file lives at <repo_root>/scripts/generate_watch_data.py, so the repo
# root is one level up. Resolved via pathlib -- never depends on the
# current working directory the script happens to be launched from.
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = DATA_DIR / "watch_data.csv"

N_DAYS = 1100          # ~3 years of daily readings -> comfortably 1000+ rows
SEED = 42

# End the log on "today" so the newest row always looks like a fresh sync,
# and walk backwards N_DAYS from there for the start date.
TODAY = datetime.now().replace(hour=7, minute=30, second=0, microsecond=0)
START_DATE = TODAY - timedelta(days=N_DAYS - 1)

rng = np.random.default_rng(SEED)


def clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


rows = []

# ---- "Person" baseline traits (kept mostly stable, with slow drift) ----
base_bmi = 26.5           # starting BMI for the simulated wearer
bmi_drift = 0.0           # slow random-walk drift term

for day_idx in range(N_DAYS):
    ts = START_DATE + timedelta(days=day_idx)
    weekday = ts.weekday()          # 0=Mon ... 6=Sun
    is_weekend = weekday >= 5

    # ---- Day "archetype" (sedentary workday / exercise day / weekend / rest day) ----
    roll = rng.random()
    if is_weekend:
        # Weekends: either a lazy recovery day or an active outdoor day
        if roll < 0.45:
            day_type = "weekend_lazy"
        else:
            day_type = "weekend_active"
    else:
        if roll < 0.55:
            day_type = "sedentary_workday"
        elif roll < 0.85:
            day_type = "normal_workday"
        else:
            day_type = "exercise_day"

    # ---- Activity minutes (realistic ranges, mirrors Fitbit-style data) ----
    if day_type == "sedentary_workday":
        very_active = rng.normal(6, 4)
        fairly_active = rng.normal(8, 5)
        lightly_active = rng.normal(140, 35)
        sedentary = rng.normal(1050, 60)
    elif day_type == "normal_workday":
        very_active = rng.normal(18, 8)
        fairly_active = rng.normal(15, 7)
        lightly_active = rng.normal(210, 40)
        sedentary = rng.normal(940, 55)
    elif day_type == "exercise_day":
        very_active = rng.normal(55, 15)
        fairly_active = rng.normal(30, 10)
        lightly_active = rng.normal(230, 45)
        sedentary = rng.normal(830, 60)
    elif day_type == "weekend_lazy":
        very_active = rng.normal(4, 3)
        fairly_active = rng.normal(6, 4)
        lightly_active = rng.normal(120, 30)
        sedentary = rng.normal(1150, 70)
    else:  # weekend_active
        very_active = rng.normal(40, 14)
        fairly_active = rng.normal(25, 10)
        lightly_active = rng.normal(260, 50)
        sedentary = rng.normal(780, 65)

    very_active = clip(very_active, 0, 210)
    fairly_active = clip(fairly_active, 0, 143)
    lightly_active = clip(lightly_active, 0, 518)
    sedentary = clip(sedentary, 330, 1440)

    # Keep the 24h daily budget roughly sane (not enforced strictly, as with
    # real noisy wearable data, but nudged back if it drifts too far off).
    total_minutes = very_active + fairly_active + lightly_active + sedentary
    if total_minutes > 1440:
        overshoot = total_minutes - 1440
        sedentary = clip(sedentary - overshoot, 330, 1440)

    # ---- Sleep (poor sleep nights vs. excellent sleep nights) ----
    sleep_roll = rng.random()
    if sleep_roll < 0.15:
        # poor sleep night
        total_minutes_asleep = rng.normal(280, 45)
        time_in_bed_extra = rng.normal(70, 25)
    elif sleep_roll > 0.85:
        # excellent sleep night
        total_minutes_asleep = rng.normal(470, 25)
        time_in_bed_extra = rng.normal(20, 10)
    else:
        # typical night
        total_minutes_asleep = rng.normal(400, 35)
        time_in_bed_extra = rng.normal(35, 15)

    total_minutes_asleep = clip(total_minutes_asleep, 58, 796)
    time_in_bed = clip(total_minutes_asleep + max(time_in_bed_extra, 0), total_minutes_asleep, 961)

    # ---- Heart rate (active days push resting/avg & max HR up a bit) ----
    activity_load = very_active * 1.5 + fairly_active * 1.0 + lightly_active * 0.2
    avg_hr = clip(rng.normal(70 + activity_load * 0.06, 4), 59.38, 109.79)
    max_hr = clip(avg_hr + rng.normal(45 + activity_load * 0.15, 10), avg_hr + 5, 203)

    # ---- BMI: slow random-walk drift to simulate real long-term change ----
    bmi_drift += rng.normal(0, 0.01)
    bmi_drift = clip(bmi_drift, -1.5, 1.5)
    bmi = clip(base_bmi + bmi_drift + rng.normal(0, 0.05), 21.69, 33.0)

    rows.append(
        {
            "Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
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
    )

df = pd.DataFrame(rows)
df.to_csv(OUT_PATH, index=False)
print(f"Wrote {len(df)} rows to {OUT_PATH}")
