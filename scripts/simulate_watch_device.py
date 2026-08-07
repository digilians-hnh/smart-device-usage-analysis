"""
######## SMART WATCH SYNC ########
simulate_watch_device.py

OPTIONAL helper that pretends to be a real smartwatch pushing a brand-new
reading into `data/watch_data.csv` every N seconds, so you can watch
"Smart Watch Sync" mode in app/app.py pick up a fresh "Last Sync" row live.

This is a standalone script -- run it in a SEPARATE terminal while the
Streamlit app is already running (from the repo root):

    streamlit run app/app.py
    python scripts/simulate_watch_device.py

Press Ctrl+C to stop. It only APPENDS rows; it never touches app.py,
the ML models, or any prediction logic.
"""

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# This file lives at <repo_root>/scripts/simulate_watch_device.py.
REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "data" / "watch_data.csv"

APPEND_EVERY_SECONDS = 30  # matches the app's 30-second auto-refresh


def clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


def make_reading(rng: np.random.Generator) -> dict:
    """Generate one plausible new raw wearable reading."""
    very_active = clip(rng.normal(20, 15), 0, 210)
    fairly_active = clip(rng.normal(15, 10), 0, 143)
    lightly_active = clip(rng.normal(200, 50), 0, 518)
    sedentary = clip(rng.normal(950, 90), 330, 1440)

    total_minutes_asleep = clip(rng.normal(400, 50), 58, 796)
    time_in_bed = clip(total_minutes_asleep + rng.normal(35, 15), total_minutes_asleep, 961)

    activity_load = very_active * 1.5 + fairly_active + lightly_active * 0.2
    avg_hr = clip(rng.normal(70 + activity_load * 0.06, 4), 59.38, 109.79)
    max_hr = clip(avg_hr + rng.normal(45 + activity_load * 0.15, 10), avg_hr + 5, 203)

    bmi = clip(rng.normal(25.6, 0.3), 21.69, 33.0)

    return {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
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


def main():
    rng = np.random.default_rng()
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"{CSV_PATH} not found. Run generate_watch_data.py first."
        )

    print(f"Simulating a live smartwatch. Appending to {CSV_PATH} every "
          f"{APPEND_EVERY_SECONDS}s. Press Ctrl+C to stop.")
    try:
        while True:
            reading = make_reading(rng)
            row_df = pd.DataFrame([reading])
            row_df.to_csv(CSV_PATH, mode="a", header=False, index=False)
            print(f"Appended new reading @ {reading['Timestamp']}")
            time.sleep(APPEND_EVERY_SECONDS)
    except KeyboardInterrupt:
        print("\nStopped watch simulation.")


if __name__ == "__main__":
    main()
