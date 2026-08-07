"""
Streamlit app: ActiPulse — AI-Powered Activity Intelligence
Predicts daily Calories burned from FitBit-style activity features using the
Random Forest Regressor trained in Preprocessing_EDA_Revised, then derives an
Activity Level and personalized recommendations via a rule-based layer.

Run locally (from the repository root):
    streamlit run app/app.py

Model/asset/data files are resolved via pathlib in utils.py, relative to the
repository root -- NOT the current working directory -- so this works the
same locally, on a teammate's machine, and on Streamlit Community Cloud:
    models/calories_rf_model.joblib
    models/calories_rf_features.joblib
    models/calories_rf_feature_stats.json
    models/activity_rf_model.joblib
    models/activity_rf_features.joblib
    models/activity_imputer.joblib
    models/activity_label_encoder.joblib
    assets/actipulse_logo.png   (brand logo, header/sidebar visual identity)
    data/watch_data.csv         (Smart Watch Sync live log)

NOTE ON THIS FILE
-----------------
The ML model loading, the feature list / DataFrame construction, the
prediction call, the rule-based Activity Level derivation, and the
recommendation generation are functionally IDENTICAL to the original app --
only relocated/restyled. Search "UNCHANGED LOGIC" for untouched business
logic, "######## SMART WATCH SYNC ########" for the wearable-sync input
mode, and "######## ACTIPULSE BRANDING ########" / "######## LIGHT/DARK
THEME ########" for this revision's presentation-layer changes.

All CSS lives in theme.py and is injected exactly once via apply_theme().
This file never defines its own <style> block or hardcodes a color -- every
color used below comes from theme.get_theme(...)'s token dict.
"""

import pandas as pd
import streamlit as st

from recommendations import (
    ACTIVITY_LEVEL_ICONS,
    generate_recommendations,
)
from utils import (
    LOGO_PATH,
    WATCH_CSV_PATH,
    build_activity_input,
    group_features_by_category,
    load_activity_model,
    load_latest_watch_reading,
    load_model,
)

######## LIGHT/DARK THEME ########
# Centralized theme architecture: color tokens + CSS generation both live in
# theme.py. app.py only ever reads the active theme's token dict -- it never
# hardcodes a hex color or builds its own <style> block.
import theme as theme_module
######## END LIGHT/DARK THEME ########

######## SMART WATCH SYNC ########
# Optional dependency: enables the 30-second auto-refresh in Smart Watch
# mode. If it isn't installed, the app still works -- it just falls back to
# a manual "Refresh Now" button instead of auto-refreshing.
try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None
######## END SMART WATCH SYNC ########

# ============================================================================
# PAGE CONFIG
# ============================================================================
######## ACTIPULSE BRANDING ########
# Reuses the existing pathlib-based LOGO_PATH from utils.py -- no new path
# logic is introduced here.
st.set_page_config(
    page_title="ActiPulse | AI Activity Intelligence",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)
######## END ACTIPULSE BRANDING ########

######## LIGHT/DARK THEME ########
# 1) Ensure st.session_state["theme"] exists (persists across reruns).
# 2) Inject CSS for the active theme exactly once, as early as possible so
#    every widget rendered below picks it up.
active_theme_name = theme_module.init_theme_state()
theme_module.apply_theme(active_theme_name)
t = theme_module.get_theme(active_theme_name)
######## END LIGHT/DARK THEME ########

# Activity Level -> brand color, derived entirely from the active theme's
# tokens (never a hardcoded hex). Cycles through the four brand roles so
# each level reads as visually distinct while staying on-palette.
ACTIVITY_COLORS = {
    "Sedentary": t["accent"],
    "Lightly Active": t["secondary"],
    "Moderately Active": t["primary"],
    "Very Active": t["success"],
    "Unknown": t["muted"],
}

# Left-border accent cycle for recommendation cards -- same brand roles,
# reused so no new colors are introduced beyond the theme's four tokens.
REC_BORDER_CYCLE = [t["secondary"], t["primary"], t["success"], t["accent"]]

# ============================================================================
# FEATURE -> CATEGORY DISPLAY MAPPING (presentation-only: icon per category).
# The actual categorization logic lives in utils.categorize_feature so it
# can be reused/tested independently of the UI theme.
# ============================================================================
CATEGORY_DEFS = [
    ("Personal Information", "👤"),
    ("Activity Metrics", "🏃"),
    ("Heart Rate", "❤️"),
    ("Sleep Metrics", "😴"),
]
PREFERRED_CATEGORY_ORDER = [c[0] for c in CATEGORY_DEFS]


# ============================================================================
# SIDEBAR — logo, theme toggle, nav, and the recommendation-only inputs
# ============================================================================
with st.sidebar:
    ######## ACTIPULSE BRANDING ########
    # Smaller version of the logo replaces the old text-only project title.
    # Reuses the existing LOGO_PATH (pathlib) from utils.py. Centered via
    # the CSS rule in theme.py (targets [data-testid="stSidebar"] stImage).
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=145)
    else:
        st.markdown("### 🔥 ActiPulse")
    st.markdown(
        "<div style='text-align:center; color:var(--text-2); font-size:0.78rem; "
        "text-transform:uppercase; letter-spacing:0.08em; margin-top:0.3rem; margin-bottom:1rem;'>"
        "Activity Intelligence</div>",
        unsafe_allow_html=True,
    )
    ######## END ACTIPULSE BRANDING ########

    st.markdown('<hr class="grad-divider" style="margin:0.4rem 0 1rem 0;">', unsafe_allow_html=True)

    ######## LIGHT/DARK THEME ########
    # Sidebar control to switch instantly between Dark and Light mode. The
    # widget's key IS st.session_state["theme"], so the choice persists
    # across reruns for the rest of the session with no extra plumbing.
    active_theme_name = theme_module.render_theme_toggle()
    ######## END LIGHT/DARK THEME ########

    st.markdown('<hr class="grad-divider">', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="sidebar-nav">
            <a href="#inputs">📥 &nbsp; Inputs</a>
            <a href="#results">📊 &nbsp; Results</a>
            <a href="#recommendations">💡 &nbsp; Recommendations</a>
            <a href="#about">ℹ️ &nbsp; About the Model</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="grad-divider">', unsafe_allow_html=True)
    st.markdown("**⚙ Additional Features**")
    st.caption("Used only by the recommendation engine — not the ML model.")

    # ---- UNCHANGED LOGIC: rec_steps / rec_distance_km inputs ----
    rec_steps = st.number_input(
        "🚶 Daily Steps", min_value=0, max_value=40000, value=6000, step=100
    )
    rec_distance_km = st.number_input(
        "📍 Distance covered (km)", min_value=0.0, max_value=40.0, value=4.0, step=0.1
    )

    st.markdown('<hr class="grad-divider">', unsafe_allow_html=True)
    st.caption(
        "🌙 Dark mode · AI SaaS interface" if active_theme_name == "dark"
        else "☀️ Light mode · AI SaaS interface"
    )


# ============================================================================
# HERO SECTION
# ============================================================================
######## ACTIPULSE BRANDING ########
# Centered logo (~225px on desktop, auto-shrinks on narrow screens via the
# #hero-logo-marker rule in theme.py), the ActiPulse wordmark, tagline,
# description, and the three feature badges -- recolored to the active
# theme's brand tokens (same palette the logo uses: purple/blue -> cyan ->
# green -> orange). A single level of centering columns (rather than the
# previous nested columns-within-a-column) keeps this from stacking extra
# empty space on mobile, where Streamlit columns collapse vertically.
if LOGO_PATH.exists():
    _, logo_col, _ = st.columns([1, 1.1, 1])
    with logo_col:
        st.markdown('<div id="hero-logo-marker"></div>', unsafe_allow_html=True)
        st.image(str(LOGO_PATH), width=225)

st.markdown(
    f"""
    <div class="hero-wrap">
        <div class="hero-title">ActiPulse</div>
        <div class="hero-subtitle">AI-Powered Activity Intelligence</div>
        <div class="hero-desc">
            Predict daily calories burned, classify activity level, and receive
            personalized health recommendations using Machine Learning and
            simulated wearable device data.
        </div>
        <div class="hero-pills">
            <div class="hero-pill"><span class="dot" style="background:{t['secondary']};"></span>Classify</div>
            <div class="hero-pill"><span class="dot" style="background:{t['primary']};"></span>Predict</div>
            <div class="hero-pill"><span class="dot" style="background:{t['accent']};"></span>Recommend</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
######## END ACTIPULSE BRANDING ########
st.markdown('<hr class="grad-divider">', unsafe_allow_html=True)

# ---- UNCHANGED LOGIC: model loading with the original error handling ----
try:
    model, features, stats = load_model()
    activity_model, activity_features, activity_imputer, activity_encoder = load_activity_model()
except FileNotFoundError:
    st.error(
        "Model files not found. Make sure `calories_rf_model.joblib`, "
        "`calories_rf_features.joblib`, `calories_rf_feature_stats.json`, "
        "`activity_rf_model.joblib`, `activity_rf_features.joblib`, "
        "`activity_imputer.joblib`, and `activity_label_encoder.joblib` are "
        "all present in the `models/` folder at the repository root."
    )
    st.stop()

# ============================================================================
# INPUT SECTION — grouped category cards, two-column layout
# ============================================================================
st.markdown('<div id="inputs"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">📥 Your Metrics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Sliders default to the training-set mean for each feature — adjust to match your own data.</div>',
    unsafe_allow_html=True,
)

######## SMART WATCH SYNC ########
# Input Source switch. "Manual Entry" reproduces the original slider flow
# exactly. "Smart Watch Sync" hides the sliders and instead pulls the newest
# row out of watch_data.csv, computing the same engineered features a real
# wearable pipeline would compute before handing data to the model.
input_source = st.radio(
    "Input Source",
    options=["🎚️ Manual Entry", "⌚ Smart Watch Sync"],
    horizontal=True,
    key="input_source",
)
st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
######## END SMART WATCH SYNC ########

# Group the trained feature list into display categories, preserving the
# original feature order within each group (logic lives in utils.py).
grouped, ordered_categories = group_features_by_category(features, PREFERRED_CATEGORY_ORDER)

CATEGORY_ICON = {c[0]: c[1] for c in CATEGORY_DEFS}
CATEGORY_ICON.setdefault("Additional Features", "⚙")

user_input = {}

if input_source == "🎚️ Manual Entry":
    # ---- UNCHANGED LOGIC: user_input dict is built exactly as before, just
    # rendered through st.slider calls grouped into expanders instead of one
    # flat sidebar loop. Values, ranges, and step sizes are untouched. ----
    for cat_name in ordered_categories:
        feats_in_cat = grouped[cat_name]
        with st.expander(f"{CATEGORY_ICON.get(cat_name, '⚙')}  {cat_name}", expanded=True):
            cols = st.columns(2)
            for i, feat in enumerate(feats_in_cat):
                fstats = stats.get(feat, {"min": 0.0, "max": 100.0, "mean": 50.0})
                lo, hi, mean = float(fstats["min"]), float(fstats["max"]), float(fstats["mean"])
                if lo == hi:
                    hi = lo + 1.0
                step = max((hi - lo) / 100, 0.01)
                with cols[i % 2]:
                    user_input[feat] = st.slider(
                        feat, min_value=lo, max_value=hi, value=mean, step=step, key=f"feat_{feat}"
                    )

else:
    ######## SMART WATCH SYNC ########
    # Sliders are hidden entirely. Instead, read the newest row from the
    # live CSV log and compute the engineered features the model expects.
    # The rest of the pipeline below (X_input, prediction, activity model,
    # recommendations) is completely unaware of where user_input came from.
    watch_reading, sync_ts = load_latest_watch_reading()

    if watch_reading is None:
        st.error(
            f"No watch data found at `data/{WATCH_CSV_PATH.name}`. Run "
            "`python scripts/generate_watch_data.py` from the repository "
            "root to create a synthetic log, then reload this page."
        )
        st.stop()

    user_input = watch_reading

    # ---- ACTIPULSE BRANDING / theme-aware Smart Watch status card ----
    st.markdown(
        f"""
        <div class="watch-status-card">
            <div style="font-size:1.8rem;">⌚</div>
            <div>
                <div class="watch-status-badge">🟢 Smart Watch Connected</div>
                <div class="watch-sync-time">Last Sync: {sync_ts}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    refresh_col1, refresh_col2 = st.columns([1, 3])
    with refresh_col1:
        if st.button("🔄 Refresh Now"):
            st.rerun()
    with refresh_col2:
        if st_autorefresh is not None:
            st_autorefresh(interval=30_000, key="watch_autorefresh")
            st.caption("Auto-refreshing every 30 seconds for new readings.")
        else:
            st.caption(
                "Auto-refresh package not installed — click Refresh Now, or "
                "`pip install streamlit-autorefresh` for automatic 30s updates."
            )

    with st.expander("⌚ Latest raw watch reading + engineered features", expanded=False):
        st.dataframe(pd.DataFrame([watch_reading]), width="stretch")
    ######## END SMART WATCH SYNC ########

# ---- UNCHANGED LOGIC ----
X_input = pd.DataFrame([user_input])[features]

with st.expander("🧾 View raw input row"):
    st.dataframe(X_input, width="stretch")

st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
predict_clicked = st.button("⚡ Predict My Activity & Calories", type="primary")

# ============================================================================
# PREDICTION + RESULTS
# ============================================================================
if predict_clicked:
    # ---- Prediction ----
    pred = model.predict(X_input)[0]

    # ---- UNCHANGED LOGIC, shared helper in utils.py ----
    activity_input = build_activity_input(user_input, pred, activity_features)
    activity_df = pd.DataFrame([activity_input])[activity_features]
    activity_df = activity_imputer.transform(activity_df)
    activity_pred = activity_model.predict(activity_df)

    activity_level = activity_encoder.inverse_transform(activity_pred)[0]

    rec_user_inputs = {
        "Steps": rec_steps,
        "TotalDistance": rec_distance_km,
        "SedentaryMinutes": user_input.get("SedentaryMinutes"),
        "TotalMinutesAsleep": user_input.get("TotalMinutesAsleep"),
    }

    recommendations = generate_recommendations(
        activity_level,
        pred,
        rec_user_inputs,
    )

    # ---- END PREDICTION ----

    st.markdown('<hr class="grad-divider">', unsafe_allow_html=True)
    st.markdown('<div id="results"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Prediction Results</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        icon = ACTIVITY_LEVEL_ICONS.get(activity_level, "⚪")
        color = ACTIVITY_COLORS.get(activity_level, ACTIVITY_COLORS["Unknown"])

        st.markdown(
            f"""
            <div class="activity-card" style="box-shadow: 0 0 0 1px {color}38 inset, var(--card-shadow);">
                <div class="activity-icon">{icon}</div>
                <div class="activity-label" style="color:{color};">{activity_level}</div>
                <div class="activity-caption">Predicted Activity Level</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.metric("🔥 Predicted Calories Burned", f"{pred:,.0f} kcal")

    # ---- Visualization: progress bars, built only from real inputs/results ----
    st.markdown("<div style='height:1.3rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-title" style="font-size:1.15rem;">📈 Daily Progress</div>', unsafe_allow_html=True)

    steps_pct = max(0.0, min(rec_steps / 10000, 1.0)) * 100
    sleep_minutes_val = user_input.get("TotalMinutesAsleep")
    sleep_pct = None
    if sleep_minutes_val is not None:
        sleep_pct = max(0.0, min(sleep_minutes_val / 480, 1.0)) * 100
    activity_score_map = {"Sedentary": 25, "Lightly Active": 50, "Moderately Active": 75, "Very Active": 100}
    activity_score = activity_score_map.get(activity_level, 0)

    def render_progress(label, value_label, pct, grad_from, grad_to):
        st.markdown(
            f"""
            <div class="progress-block">
                <div class="progress-label-row">
                    <span>{label}</span>
                    <span class="val">{value_label}</span>
                </div>
                <div class="progress-track">
                    <div class="progress-fill" style="width:{pct:.1f}%; background: linear-gradient(90deg, {grad_from}, {grad_to});"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_progress("Steps toward 10,000", f"{rec_steps:,.0f} steps", steps_pct, t["primary"], t["success"])
    if sleep_pct is not None:
        render_progress("Sleep vs. 8h goal", f"{sleep_minutes_val:,.0f} min", sleep_pct, t["secondary"], t["primary"])
    render_progress("Activity Score", f"{activity_score}%", activity_score, t["success"], t["accent"])

    # ---- Recommendations ----
    st.markdown('<hr class="grad-divider">', unsafe_allow_html=True)
    st.markdown('<div id="recommendations"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">💡 Personalized Recommendations</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Generated by a rule-based engine from your predicted activity level and calories.</div>',
        unsafe_allow_html=True,
    )

    for i, tip in enumerate(recommendations):
        # Presentation-only parsing: split the leading emoji (icon) from the
        # rest of the message string. Does not alter recommendations.py.
        parts = tip.split(" ", 1)
        tip_icon = parts[0] if len(parts) > 1 else "✅"
        tip_text = parts[1] if len(parts) > 1 else tip
        accent = REC_BORDER_CYCLE[i % len(REC_BORDER_CYCLE)]
        st.markdown(
            f"""
            <div class="rec-card" style="--accent: {accent};">
                <div class="rec-icon">{tip_icon}</div>
                <div class="rec-text">{tip_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- Feature importance (unchanged data source) ----
    with st.expander("🔍 What's driving the calorie prediction"):
        importances = pd.Series(
            model.feature_importances_, index=features
        ).sort_values(ascending=False)
        st.bar_chart(importances, color=t["primary"])

# ============================================================================
# ABOUT MODEL
# ============================================================================
st.markdown('<div id="about"></div>', unsafe_allow_html=True)
st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
with st.expander("ℹ️  About ActiPulse AI"):
    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
            **Dataset**
            Fitbit Fitness Tracker Dataset

            **Calories Model**
            Random Forest Regressor (n_estimators=500), trained on a
            leakage-free feature set.
            """
        )
    with a2:
        st.markdown(
            """
            **Activity Level**
            Rule-based classification from daily steps (WHO/CDC thresholds) —
            not a machine learning model.

            **Purpose**
            Activity Intelligence · Calories Prediction · Health Recommendations
            """
        )
    st.caption(
        "'CaloriesPerActiveMins' was excluded from training since it's derived "
        "from the target itself. Activity Level and recommendations come from "
        "a separate rule-based system (see recommendations.py)."
    )

# ============================================================================
# FOOTER
# ============================================================================
######## ACTIPULSE BRANDING ########
# Added a copyright line between the team credit and the tech badges.
# Existing footer CSS classes/styling are unchanged (see theme.py).
st.markdown(
    """
    <div class="footer-wrap">
        <div class="footer-label">Developed by</div>
        <div class="footer-team">
            Hayam Wahdan <span class="sep">&bull;</span>
            Hoda Elhamahmy <span class="sep">&bull;</span>
            Nada Fahmy
        </div>
        <div class="footer-brand">&copy; 2026 ActiPulse</div>
        <div class="footer-badges">
            <div class="footer-badge">Machine Learning</div>
            <div class="footer-badge">Streamlit</div>
            <div class="footer-badge">Fitbit Dataset</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
######## END ACTIPULSE BRANDING ########
