# ActiPulse — Smart Watch Sync

This adds a second input mode to ActiPulse, **Smart Watch Sync**, alongside
the original manual-slider **Demo Mode**. It only changes the *input layer*.
The ML models, prediction logic, recommendation engine, feature order, and
existing UI styling are all untouched — search `app/app.py` and
`app/utils.py` for `######## SMART WATCH SYNC ########` to see every new
block.

## What changed

```
BEFORE                              AFTER
------                               -----
User                                 Smart Watch
 |                                     |
 v                                     v
Streamlit sliders                    data/watch_data.csv (live log)
 |                                     |
 v                                     v
DataFrame  <───────────────────  app/utils.py reads newest row +
 |                                computes engineered features
 v                                     |
Calories RF Model  <───────────────────┘
 |
 v
Activity RF Model
 |
 v
Recommendations
```

Both paths converge on the exact same `user_input` dict → `X_input`
DataFrame → `model.predict(...)` pipeline. Nothing after the input layer
knows or cares which mode produced the data.

## New files

| File | Purpose |
|---|---|
| `data/watch_data.csv` | Synthetic "live" wearable log, 1000+ chronological rows for one simulated person. |
| `scripts/generate_watch_data.py` | Regenerates `data/watch_data.csv` from scratch with realistic day-to-day variation (sedentary workdays, exercise days, weekends, good/bad sleep nights). |
| `scripts/simulate_watch_device.py` | Optional: run it in a second terminal to keep appending brand-new rows every 30s, so you can watch the app pick up live syncs. |
| `app/utils.py` | Houses `load_latest_watch_reading()` — the function that reads the CSV and computes engineered features. |

## CSV schema (raw wearable measurements only)

```
Timestamp, VeryActiveMinutes, FairlyActiveMinutes, LightlyActiveMinutes,
SedentaryMinutes, TotalMinutesAsleep, TotalTimeInBed, AvgHeartRate,
MaxHeartRate, BMI
```

The model actually needs 12 features, but 3 of them
(`SleepEfficiency`, `ActiveToSedentaryRatio`, `DailyHeartRateRange`) are
**derived**, not raw sensor output — so, like a real wearable pipeline, the
CSV never stores them. `app/utils.py::load_latest_watch_reading()` computes
them at read time:

```python
SleepEfficiency         = TotalMinutesAsleep / TotalTimeInBed
ActiveToSedentaryRatio  = (VeryActiveMinutes + FairlyActiveMinutes + LightlyActiveMinutes) / SedentaryMinutes
DailyHeartRateRange     = MaxHeartRate - AvgHeartRate
```

## How "live" works

- The app never caches the CSV — every rerun, `load_latest_watch_reading()`
  does a fresh `pd.read_csv()` and takes `.iloc[-1]` (the last row).
- Because the log is chronological, "last row" always means "most recent
  reading." Append a new row (manually, or via `scripts/simulate_watch_device.py`)
  and the very next rerun picks it up automatically — no re-upload needed.
- An optional 30-second auto-refresh (via `streamlit-autorefresh`, if
  installed) keeps the app rerunning on its own so new readings appear
  without any manual interaction. If the package isn't installed, a
  **🔄 Refresh Now** button does the same thing on demand.

## Using it

1. From the repository root: `pip install -r requirements.txt`
2. `python scripts/generate_watch_data.py` (only needed once, or to regenerate the log)
3. `streamlit run app/app.py`
4. In the app, switch **Input Source** to **⌚ Smart Watch Sync**.
   - Sliders disappear.
   - You'll see a **🟢 Smart Watch Connected** card with the **Last Sync**
     timestamp of the newest row.
   - Click **⚡ Predict My Activity & Calories** as usual — same models,
     same recommendation engine.
5. (Optional) In a second terminal: `python scripts/simulate_watch_device.py` — it
   appends a new synthetic reading every 30 seconds so you can watch
   "Last Sync" advance live.

**Demo Mode** (manual sliders) is still fully available — just leave
**Input Source** on **🎚️ Manual Entry**; that code path is byte-for-byte
the original slider logic.
