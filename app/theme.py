"""
theme.py
--------
######## LIGHT/DARK THEME ########
Centralized theme architecture for the ActiPulse UI.

This is the ONLY place color tokens and CSS are defined. app.py never
hardcodes a hex color or injects its own <style> block -- it imports the
active theme's token dict from here (for inline-styled dynamic elements
like prediction result cards) and calls apply_theme() exactly once to
inject all static CSS.

Public API
----------
DARK_THEME, LIGHT_THEME : dict
    Named color tokens for each theme. Every UI color in the app should
    trace back to one of these two dicts -- nothing else.
init_theme_state() -> str
    Ensures st.session_state["theme"] exists (defaults to "dark") and
    returns the active theme name. Call once, early, before any widgets.
get_theme(name) -> dict
    Look up a theme's token dict by name ("dark" / "light").
get_theme_css(name) -> str
    Build the complete <style>...</style> block for a theme. Pure function
    -- does not touch Streamlit or session_state.
apply_theme(name) -> None
    The single st.markdown(..., unsafe_allow_html=True) call that injects
    CSS into the page. Call exactly once per rerun.
render_theme_toggle() -> str
    Renders the sidebar Dark/Light control, updates
    st.session_state["theme"] on change, and returns the (possibly new)
    active theme name.
"""

from __future__ import annotations

import streamlit as st

# ============================================================================
######## LIGHT/DARK THEME ########
# CENTRALIZED COLOR TOKENS -- every UI color in the app derives from one of
# these two dicts. Nothing else in the codebase should hardcode a hex value.
# ============================================================================
DARK_THEME: dict = {
    "name": "dark",
    # Surfaces
    "bg_0": "#0B1020",
    "bg_1": "#0F172A",
    "sidebar_bg_top": "#0B1020",
    "sidebar_bg_bottom": "#0F172A",
    "card_bg": "rgba(17, 24, 39, 0.72)",
    "card_bg_solid": "#111827",
    "card_bg_hover": "rgba(30, 41, 59, 0.85)",
    "card_border": "rgba(255, 255, 255, 0.09)",
    "card_shadow": "0 10px 30px rgba(0, 0, 0, 0.35)",
    # Text
    "text_1": "#F1F5F9",
    "text_2": "#94A3B8",
    "text_3": "#64748B",
    # Brand
    "primary": "#25D0FF",
    "secondary": "#7C5CFC",
    "accent": "#FF9F43",
    "success": "#34D399",
    "danger": "#F87171",
    "muted": "#475569",
    # Inputs
    "input_bg": "#EEF2F7",
    "input_text": "#0B0D14",
    "input_border": "rgba(255, 255, 255, 0.14)",
    "input_placeholder": "#4B5563",
    # Buttons
    "button_text": "#05060A",
}

LIGHT_THEME: dict = {
    "name": "light",
    # Surfaces
    "bg_0": "#F8FAFC",
    "bg_1": "#EEF2F7",
    "sidebar_bg_top": "#FFFFFF",
    "sidebar_bg_bottom": "#FFFFFF",
    "card_bg": "#FFFFFF",
    "card_bg_solid": "#FFFFFF",
    "card_bg_hover": "#F8FAFC",
    "card_border": "#E5E7EB",
    "card_shadow": "0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.06)",
    # Text
    "text_1": "#1F2937",
    "text_2": "#374151",
    "text_3": "#4B5563",
    # Brand
    "primary": "#0096FF",
    "secondary": "#6C63FF",
    "accent": "#FF9F43",
    "success": "#34D399",
    "danger": "#EF4444",
    "muted": "#CBD5E1",
    # Inputs
    "input_bg": "#F3F4F6",
    "input_text": "#111827",
    "input_border": "#E5E7EB",
    "input_placeholder": "#6B7280",
    # Buttons
    "button_text": "#05060A",
}

THEMES: dict = {"dark": DARK_THEME, "light": LIGHT_THEME}
DEFAULT_THEME = "dark"


def init_theme_state() -> str:
    """Ensure st.session_state["theme"] exists so it persists across
    reruns during the session. Call once, before rendering any widgets."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = DEFAULT_THEME
    return st.session_state["theme"]


def get_theme(name: str) -> dict:
    """Look up a theme's token dict by name, falling back to dark."""
    return THEMES.get(name, DARK_THEME)


def brand_gradient(t: dict, angle: str = "90deg") -> str:
    """The one shared brand gradient (secondary -> primary -> success ->
    accent), matching the purple -> blue/cyan -> green -> orange sweep in
    the ActiPulse logo. Built from theme tokens so it updates automatically
    if the palette ever changes."""
    return (
        f"linear-gradient({angle}, {t['secondary']} 0%, {t['primary']} 38%, "
        f"{t['success']} 70%, {t['accent']} 100%)"
    )


def get_theme_css(name: str) -> str:
    """Build the complete, self-contained CSS block for the given theme.
    Pure function: no Streamlit calls, no side effects -- safe to call
    repeatedly (e.g. for previewing) without injecting anything."""
    t = get_theme(name)
    grad = brand_gradient(t)
    is_dark = t["name"] == "dark"

    # Dark mode leans on glassy, blurred cards over a moody gradient bg.
    # Light mode leans on solid white cards with soft shadows instead of
    # blur/borders doing all the work -- closer to a real healthcare SaaS.
    app_background = (
        f"radial-gradient(circle at 12% 8%, {t['secondary']}29 0%, transparent 38%), "
        f"radial-gradient(circle at 88% 6%, {t['primary']}20 0%, transparent 40%), "
        f"radial-gradient(circle at 50% 100%, {t['accent']}14 0%, transparent 45%), "
        f"linear-gradient(180deg, {t['bg_0']} 0%, {t['bg_1']} 45%, {t['bg_0']} 100%)"
        if is_dark
        else
        f"radial-gradient(circle at 12% 8%, {t['secondary']}12 0%, transparent 40%), "
        f"radial-gradient(circle at 88% 6%, {t['primary']}10 0%, transparent 42%), "
        f"radial-gradient(circle at 50% 100%, {t['accent']}0d 0%, transparent 45%), "
        f"linear-gradient(180deg, {t['bg_0']} 0%, {t['bg_1']} 100%)"
    )

    card_backdrop_filter = "blur(10px)" if is_dark else "none"
    card_border_style = f"1px solid {t['card_border']}"

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {{
    --primary: {t['primary']};
    --secondary: {t['secondary']};
    --accent: {t['accent']};
    --success: {t['success']};
    --danger: {t['danger']};
    --muted: {t['muted']};
    --bg-0: {t['bg_0']};
    --bg-1: {t['bg_1']};
    --card-bg: {t['card_bg']};
    --card-bg-solid: {t['card_bg_solid']};
    --card-bg-hover: {t['card_bg_hover']};
    --card-border: {t['card_border']};
    --card-shadow: {t['card_shadow']};
    --text-1: {t['text_1']};
    --text-2: {t['text_2']};
    --text-3: {t['text_3']};
    /* Streamlit's built-in accent (sliders, radios, checkboxes, focus rings)
       reads from --primary-color internally. Overriding it here replaces the
       default red with an ActiPulse brand color everywhere it's used,
       without relying on fragile widget-internal selectors. */
    --primary-color: {t['primary']};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

/* ---------- App background ---------- */
.stApp {{
    background: {app_background};
    color: var(--text-1);
}}

[data-testid="stHeader"] {{
    background: rgba(0,0,0,0);
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}}

/* ---------- Typography ---------- */
h1, h2, h3, .brand-font {{
    font-family: 'Sora', sans-serif !important;
}}
p, span, label, div {{
    color: var(--text-1);
}}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {t['sidebar_bg_top']} 0%, {t['sidebar_bg_bottom']} 100%);
    border-right: 1px solid var(--card-border);
}}
[data-testid="stSidebar"] * {{
    color: var(--text-1);
}}
[data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small {{
    color: var(--text-2) !important;
}}
/* ######## ACTIPULSE BRANDING ######## */
/* Centers the sidebar logo regardless of its rendered width. */
[data-testid="stSidebar"] [data-testid="stImage"] {{
    display: flex;
    justify-content: center;
}}
[data-testid="stSidebar"] [data-testid="stImage"] img {{
    border-radius: 10px;
}}
/* ######## END ACTIPULSE BRANDING ######## */
.sidebar-nav a {{
    display: block;
    padding: 7px 12px;
    margin-bottom: 4px;
    border-radius: 8px;
    color: var(--text-2) !important;
    text-decoration: none !important;
    font-size: 0.86rem;
    font-weight: 500;
    border: 1px solid transparent;
    transition: all 0.2s ease;
}}
.sidebar-nav a:hover {{
    background: {t['card_bg_hover']};
    border-color: var(--card-border);
    color: var(--text-1) !important;
}}

/* ---------- Theme toggle: segmented-control look over st.radio ----------
   Still the exact same st.radio(key="theme") widget underneath -- this only
   hides the native circle indicator and fills the selected label with the
   brand gradient, so it reads as a modern Dark/Light switch instead of a
   plain radio group. No JavaScript, no custom components. */
.theme-toggle-label {{
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-2);
    margin-bottom: 0.4rem;
    font-weight: 600;
}}
[data-testid="stSidebar"] div[role="radiogroup"] {{
    display: flex;
    background: var(--card-bg-solid);
    border: {card_border_style};
    border-radius: 999px;
    padding: 4px;
    gap: 2px !important;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 !important;
    padding: 7px 10px !important;
    border-radius: 999px;
    cursor: pointer;
    transition: background 0.2s ease, color 0.2s ease, box-shadow 0.2s ease;
}}
/* Hide BaseWeb's native radio circle -- the filled pill communicates the
   selected state instead. */
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
    display: none;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-2);
    white-space: nowrap;
    transition: color 0.2s ease;
}}
/* Selected segment: filled with the brand gradient, matching the button
   style used elsewhere in the app. */
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: {grad};
    box-shadow: 0 2px 10px {t['secondary']}45;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) div[data-testid="stMarkdownContainer"] p {{
    color: {t['button_text']};
}}
[data-testid="stSidebar"] div[role="radiogroup"] label:not(:has(input:checked)):hover div[data-testid="stMarkdownContainer"] p {{
    color: var(--text-1);
}}

/* ---------- Gradient dividers ---------- */
.grad-divider {{
    height: 2px;
    border: none;
    border-radius: 2px;
    margin: 1.6rem 0;
    background: {grad};
    opacity: {"0.55" if is_dark else "0.7"};
}}

/* ---------- Hero ---------- */
.hero-wrap {{
    text-align: center;
    padding: 1.8rem 0 0.8rem 0;
}}
/* ######## ACTIPULSE BRANDING ######## */
/* Scoped hook placed immediately before the hero logo's st.image() call in
   app.py. Used with :has() below to target only that column's image for
   responsive resizing (not the sidebar logo) -- without a custom
   component or JS. */
#hero-logo-marker {{
    line-height: 0;
}}
/* ######## END ACTIPULSE BRANDING ######## */
.hero-title {{
    font-family: 'Sora', sans-serif;
    font-weight: 800;
    font-size: 3.2rem;
    line-height: 1.05;
    letter-spacing: -0.02em;
    background: {grad};
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 1.5rem 0 0.6rem 0;
}}
.hero-subtitle {{
    font-family: 'Sora', sans-serif;
    font-weight: 600;
    font-size: 1.1rem;
    color: var(--primary);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1.4rem;
}}
.hero-desc {{
    color: var(--text-2);
    font-size: 1.02rem;
    max-width: 640px;
    margin: 0 auto 2.1rem auto;
    line-height: 1.68;
}}
.hero-pills {{
    display: flex;
    justify-content: center;
    gap: 14px;
    flex-wrap: wrap;
    margin-top: 0.2rem;
}}
.hero-pill {{
    display: flex;
    align-items: center;
    gap: 8px;
    background: var(--card-bg);
    border: {card_border_style};
    box-shadow: var(--card-shadow);
    padding: 9px 18px;
    border-radius: 999px;
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--text-1);
    backdrop-filter: {card_backdrop_filter};
}}
.hero-pill .dot {{
    width: 8px; height: 8px; border-radius: 50%;
}}

/* ######## ACTIPULSE BRANDING ######## */
/* ---------- Responsive hero (mobile/narrow viewports only; desktop
   layout above is unchanged) ---------- */
@media (max-width: 640px) {{
    .hero-wrap {{
        padding: 0.8rem 0 0.4rem 0;
    }}
    div[data-testid="stColumn"]:has(#hero-logo-marker) [data-testid="stImage"] img {{
        width: 150px !important;
        height: auto !important;
    }}
    .hero-title {{
        font-size: 2.1rem;
        margin: 1rem 0 0.4rem 0;
    }}
    .hero-subtitle {{
        font-size: 0.92rem;
        margin-bottom: 1rem;
    }}
    .hero-desc {{
        font-size: 0.92rem;
        padding: 0 0.75rem;
        margin: 0 auto 1.5rem auto;
    }}
    .hero-pills {{
        gap: 8px;
    }}
    .hero-pill {{
        padding: 7px 14px;
        font-size: 0.8rem;
    }}
}}
/* ######## END ACTIPULSE BRANDING ######## */

/* ---------- Section headers ---------- */
.section-title {{
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 1.5rem;
    background: {grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    display: inline-block;
    margin-bottom: 0.15rem;
}}
.section-sub {{
    color: var(--text-2);
    font-size: 0.92rem;
    margin-bottom: 1.1rem;
}}

/* ---------- Glass / premium cards ---------- */
.glass-card {{
    background: var(--card-bg);
    border: {card_border_style};
    box-shadow: var(--card-shadow);
    border-radius: 18px;
    padding: 1.4rem 1.5rem;
    backdrop-filter: {card_backdrop_filter};
    transition: all 0.25s ease;
}}
.glass-card:hover {{
    background: var(--card-bg-hover);
    transform: translateY(-2px);
}}

/* ---------- Expanders as category cards ---------- */
[data-testid="stExpander"] {{
    background: var(--card-bg);
    border: {card_border_style} !important;
    box-shadow: var(--card-shadow);
    border-radius: 16px !important;
    margin-bottom: 0.9rem;
    overflow: hidden;
}}
[data-testid="stExpander"] summary {{
    font-family: 'Sora', sans-serif;
    font-weight: 600;
    font-size: 1.02rem;
    padding: 0.3rem 0.1rem;
}}
[data-testid="stExpander"]:hover {{
    border-color: {t['primary'] if is_dark else t['card_border']} !important;
}}

/* ---------- Buttons ---------- */
.stButton > button {{
    width: 100%;
    background: {grad};
    background-size: 200% auto;
    color: {t['button_text']};
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 1.08rem;
    border: none;
    border-radius: 14px;
    padding: 0.85rem 1.2rem;
    box-shadow: 0 8px 28px {t['secondary']}48, 0 4px 14px {t['primary']}30;
    transition: all 0.28s ease;
}}
.stButton > button:hover {{
    background-position: right center;
    transform: translateY(-2px) scale(1.008);
    box-shadow: 0 12px 34px {t['secondary']}5c, 0 6px 18px {t['primary']}40;
    color: {t['button_text']};
}}
.stButton > button:active {{
    transform: translateY(0px) scale(0.995);
}}

/* ---------- Sliders ---------- */
[data-testid="stSlider"] label {{
    color: var(--text-1) !important;
    font-weight: 500;
    font-size: 0.9rem;
}}
/* Filled track: brand gradient instead of Streamlit's default red */
div[data-baseweb="slider"] > div > div:nth-child(2) {{
    background: {grad} !important;
}}
/* Unfilled track */
div[data-baseweb="slider"] > div > div:first-child {{
    background: {"rgba(255,255,255,0.10)" if is_dark else "#E5E7EB"} !important;
}}
/* Thumb (handle) */
div[data-baseweb="slider"] div[role="slider"] {{
    background-color: {"#ffffff" if is_dark else t['card_bg_solid']} !important;
    border: 3px solid {t['primary']} !important;
    box-shadow: 0 0 0 4px {t['primary']}2e !important;
}}
/* Current-value tooltip / tick labels */
div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
div[data-testid="stSlider"] div[data-testid="stTickBarMax"] {{
    color: var(--text-2) !important;
}}
div[data-baseweb="slider"] [data-testid="stThumbValue"] {{
    color: {t['primary']} !important;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
}}

/* ---------- Number / text inputs (sidebar step + distance) ---------- */
.stNumberInput input, .stTextInput input, input[type="number"], input[type="text"] {{
    background-color: {t['input_bg']} !important;
    color: {t['input_text']} !important;
    caret-color: {t['input_text']} !important;
    border: 1px solid {t['input_border']} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}}
.stNumberInput input::placeholder, .stTextInput input::placeholder {{
    color: {t['input_placeholder']} !important;
    font-weight: 500 !important;
}}
.stNumberInput input:focus, .stTextInput input:focus {{
    border-color: {t['primary']} !important;
    box-shadow: 0 0 0 2px {t['primary']}40 !important;
}}
/* Step +/- buttons */
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {{
    background-color: {t['input_bg']} !important;
    border-color: {t['input_border']} !important;
}}
[data-testid="stNumberInputStepUp"] svg, [data-testid="stNumberInputStepDown"] svg {{
    fill: {t['input_text']} !important;
}}

/* ---------- Metric (Calories KPI) ---------- */
[data-testid="stMetric"] {{
    background: linear-gradient(145deg, {t['accent']}1a, {t['secondary']}0f);
    border: {card_border_style};
    box-shadow: var(--card-shadow);
    border-radius: 18px;
    padding: 1.1rem 1.3rem 1.3rem 1.3rem;
}}
[data-testid="stMetricValue"] {{
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    background: linear-gradient(90deg, {t['accent']}, {t['secondary']});
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}}
[data-testid="stMetricLabel"] {{
    color: var(--text-2) !important;
}}

/* ---------- Activity level card ---------- */
.activity-card {{
    text-align: center;
    padding: 1.6rem 1rem;
    border-radius: 18px;
    border: {card_border_style};
    box-shadow: var(--card-shadow);
    background: var(--card-bg);
}}
.activity-icon {{
    font-size: 2.6rem;
    line-height: 1;
    margin-bottom: 0.4rem;
}}
.activity-label {{
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 1.5rem;
}}
.activity-caption {{
    color: var(--text-2);
    font-size: 0.85rem;
    margin-top: 0.3rem;
}}

/* ---------- Progress bars ---------- */
.progress-block {{
    margin-bottom: 1.1rem;
}}
.progress-label-row {{
    display: flex;
    justify-content: space-between;
    font-size: 0.86rem;
    color: var(--text-2);
    margin-bottom: 5px;
    font-weight: 500;
}}
.progress-label-row span.val {{
    color: var(--text-1);
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
}}
.progress-track {{
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: {"rgba(255,255,255,0.06)" if is_dark else "#E5E7EB"};
    overflow: hidden;
}}
.progress-fill {{
    height: 100%;
    border-radius: 999px;
}}

/* ---------- Recommendation cards ---------- */
.rec-card {{
    display: flex;
    align-items: flex-start;
    gap: 14px;
    background: var(--card-bg);
    border: {card_border_style};
    border-left: 4px solid var(--accent, {t['primary']});
    box-shadow: var(--card-shadow);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.7rem;
    transition: all 0.2s ease;
}}
.rec-card:hover {{
    background: var(--card-bg-hover);
    transform: translateX(3px);
}}
.rec-icon {{
    font-size: 1.5rem;
    line-height: 1.3;
}}
.rec-text {{
    color: var(--text-1);
    font-size: 0.95rem;
    line-height: 1.45;
    padding-top: 0.1rem;
}}

/* ---------- Smart Watch Sync ---------- */
.watch-status-card {{
    display: flex;
    align-items: center;
    gap: 14px;
    background: var(--card-bg);
    border: {card_border_style};
    box-shadow: var(--card-shadow);
    border-radius: 16px;
    padding: 1rem 1.3rem;
    margin-bottom: 1rem;
}}
.watch-status-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: {t['success']}1f;
    color: {t['success']};
    border: 1px solid {t['success']}55;
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 0.98rem;
    padding: 5px 14px;
    border-radius: 999px;
    margin-bottom: 6px;
}}
.watch-sync-time {{
    color: var(--text-2);
    font-size: 0.86rem;
}}

/* ---------- Footer ---------- */
.footer-wrap {{
    text-align: center;
    color: var(--text-3);
    font-size: 0.82rem;
    padding-top: 1.4rem;
    line-height: 1.8;
}}
.footer-label {{
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-size: 0.72rem;
    color: var(--text-3);
    margin-bottom: 0.3rem;
}}
.footer-team {{
    font-family: 'Sora', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    color: {t['text_1'] if not is_dark else "#CBD5E1"};
    margin-bottom: 0.9rem;
    letter-spacing: 0.01em;
}}
.footer-team span.sep {{
    color: var(--text-3);
    margin: 0 10px;
}}
.footer-brand {{
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    background: {grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.35rem;
}}
.footer-badges {{
    display: flex;
    justify-content: center;
    gap: 10px;
    flex-wrap: wrap;
    margin: 0.4rem 0 0.7rem 0;
}}
.footer-badge {{
    background: {"rgba(255,255,255,0.04)" if is_dark else "#F3F4F6"};
    border: {card_border_style};
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.76rem;
    color: var(--text-2);
}}

/* misc */
.stDataFrame {{
    border-radius: 12px;
    overflow: hidden;
}}
hr {{
    border-color: var(--card-border) !important;
}}
</style>
"""


def apply_theme(name: str) -> None:
    """The single CSS-injection point for the whole app. Call exactly once
    per rerun, after init_theme_state()."""
    st.markdown(get_theme_css(name), unsafe_allow_html=True)


def render_theme_toggle() -> str:
    """Sidebar Dark/Light control. Reads and writes
    st.session_state["theme"] directly via the widget's key, so the choice
    persists across reruns without any extra plumbing in app.py. Returns
    the active theme name after rendering."""
    st.markdown('<div class="theme-toggle-label">Appearance</div>', unsafe_allow_html=True)
    st.radio(
        "Appearance",
        options=["dark", "light"],
        format_func=lambda v: "🌙 Dark Mode" if v == "dark" else "☀️ Light Mode",
        key="theme",
        label_visibility="collapsed",
        horizontal=True,
    )
    return st.session_state["theme"]
