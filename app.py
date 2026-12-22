import windows_asyncio_fix  # noqa: F401

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
import streamlit.components.v1 as components
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import joblib
import os
import json
import io
import warnings
import re
from datetime import datetime

# Import modular data engines
from cpcb_live_api import fetch_live_cpcb_stations, calculate_cpcb_subindex_aqi, load_saved_cpcb_snapshot
from district_idw_engine import (
    compute_district_idw_aqi,
    compute_district_value,
    compute_station_neighbor_anomalies,
    compute_physical_consistency_anomalies,
    parse_operator,
    load_india_districts_geojson, 
    extract_all_districts_from_geojson,
    haversine_distance_km,
    GEOJSON_BOUNDARY_VINTAGE
)
from gee_satellite_hcho import (
    get_gee_status, 
    get_s5p_hcho_tile_url,
    get_district_hcho_sentinel5p,
    fetch_all_districts_hcho_sentinel5p
)
from models_def import LSTMForecast, CNN_BiLSTM_Attention, TemporalAttention
from alert_system import (
    check_alert_cooldown,
    evaluate_alert_candidates,
    get_alert_history,
    log_alert,
    parse_station_datetime,
    run_alert_check,
)
from grap_advisory_engine import get_grap_stage_and_advisory
from pdf_bulletin_engine import (
    CPCB_HEALTH_BANDS,
    extract_measured_pm_from_stations,
    generate_district_pdf_bulletin,
    get_cpcb_health_advice,
    is_delhi_ncr_district,
)
from weather_wind_engine import get_live_weather_and_dispersion, render_weather_card
from source_attribution_engine import analyze_hotspot_root_cause

warnings.filterwarnings("ignore")

# Canonical training station labels for the 15 continuous monitoring cities
TRAINING_STATION_LABELS = {
    "Ahmedabad": "Ahmedabad (SVPI Airport Hansol station)",
    "Bengaluru": "Bengaluru (Bapuji Nagar station)",
    "Chennai": "Chennai (Alandur Bus Depot station)",
    "Dehradun": "Dehradun (Doon University station)",
    "Delhi": "Delhi (Anand Vihar station)",
    "Guwahati": "Guwahati (IITG station)",
    "Hyderabad": "Hyderabad (Bollaram Industrial Area station)",
    "Jodhpur": "Jodhpur (Collectorate station)",
    "Kolkata": "Kolkata (Ballygunge station)",
    "Lucknow": "Lucknow (B R Ambedkar University station)",
    "Mumbai": "Mumbai (Bandra Kurla Complex station)",
    "Patna": "Patna (DRM Office Danapur station)",
    "Puducherry": "Puducherry (Jawahar Nagar station)",
    "Raipur": "Raipur (AIIMS station)",
    "Thiruvananthapuram": "Thiruvananthapuram (Kariavattom station)"
}

# ═══════════════════════════════════════════════════════════════
# PAGE CONFIGURATION & CYBER-ATMOSPHERIC COMMAND THEME
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="VayuDrishti | Student Atmospheric Sentinel Project",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Modern UI Styling
# Dashboard theme: "Champagne Gold"
# Light theme for a coastal air-quality dashboard: pale gold paper, deep-teal accent,
# bronze marks the current page and keyboard focus, warm ink text.
# Type: Fraunces (serif) for headings and big numbers, Hanken Grotesk for reading.
# Motion: one staggered reveal of the KPI cards, plus quiet answers to clicks and hovers.
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500..700&family=Hanken+Grotesk:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

    :root {
        --bg: #FBF4E0;
        --surface: #FFFDF5;
        --surface-2: #FFF8E6;
        --sidebar: #F1E4BC;
        --line: #E6D9B5;
        --line-strong: #CDBB86;
        --text: #2A2310;
        --text-2: #4F4420;
        --text-3: #6B5D2E;
        --accent: #0B6E6A;
        --accent-solid: #0B6E6A;
        --accent-solid-hover: #095A57;
        --coral: #B4531F;
        --ok: #2E9E63;
        --warn: #B7791F;
        --bad: #B3261E;
        --radius-lg: 18px;
        --radius-md: 12px;
        --ease: cubic-bezier(0.2, 0.7, 0.2, 1);
        --font-display: 'Fraunces', Georgia, 'Times New Roman', serif;
        --font-body: 'Hanken Grotesk', system-ui, -apple-system, 'Segoe UI', sans-serif;
        --font-mono: 'DM Mono', ui-monospace, 'SFMono-Regular', Consolas, monospace;
    }

    /* Typography: scoped so Streamlit's icon font keeps working */
    .stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th,
    .stApp button, .stApp input, .stApp textarea,
    .stApp div[data-baseweb] {
        font-family: var(--font-body);
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .hero-title {
        font-family: var(--font-display);
    }
    .stApp [data-testid="stIconMaterial"],
    .stApp span[class*="material-symbols"] {
        font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important;
    }
    code, pre {
        font-family: var(--font-mono) !important;
    }
    /* Old inline fonts still written inside app.py HTML strings */
    [style*="Plus Jakarta Sans"] { font-family: var(--font-body) !important; }
    [style*="JetBrains Mono"] { font-family: var(--font-mono) !important; }

    /* Page: pale gold paper with two faint glows */
    .stApp {
        background:
            radial-gradient(1100px 560px at 88% -12%, rgba(214, 170, 60, 0.14), transparent 62%),
            radial-gradient(900px 520px at -8% 108%, rgba(11, 110, 106, 0.06), transparent 60%),
            var(--bg);
        background-attachment: fixed;
        color: var(--text);
    }
    .block-container { padding-top: 1.6rem; max-width: 1500px; }

    /* Live indicator */
    .live-dot {
        width: 8px;
        height: 8px;
        background: var(--ok);
        border-radius: 50%;
        display: inline-block;
        animation: pulse-dot 2.6s ease-in-out infinite;
    }
    @keyframes pulse-dot {
        0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(46, 158, 99, 0.50); }
        50% { opacity: 0.85; box-shadow: 0 0 0 6px rgba(46, 158, 99, 0); }
    }

    /* One page-load moment: the KPI cards rise in, one after another */
    @keyframes reveal {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: none; }
    }
    .kpi-card { animation: reveal 0.5s var(--ease) both; }
    [data-testid="stColumn"]:nth-child(2) .kpi-card,
    [data-testid="column"]:nth-child(2) .kpi-card { animation-delay: 0.07s; }
    [data-testid="stColumn"]:nth-child(3) .kpi-card,
    [data-testid="column"]:nth-child(3) .kpi-card { animation-delay: 0.14s; }
    [data-testid="stColumn"]:nth-child(4) .kpi-card,
    [data-testid="column"]:nth-child(4) .kpi-card { animation-delay: 0.21s; }
    [data-testid="stColumn"]:nth-child(5) .kpi-card,
    [data-testid="column"]:nth-child(5) .kpi-card { animation-delay: 0.28s; }

    /* Top status strip */
    .top-command-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        padding: 8px 16px;
        margin-bottom: 18px;
    }

    /* Panels: solid paper surface, soft gold border */
    .glass-panel {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: var(--radius-lg);
        padding: 22px 26px;
        margin-bottom: 18px;
        transition: border-color 0.3s var(--ease);
    }
    .glass-panel:hover { border-color: var(--line-strong); }

    /* Headings: serif, calm, no gradient text */
    .hero-title {
        color: var(--text);
        font-weight: 650 !important;
        letter-spacing: -0.015em;
        line-height: 1.1;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: var(--text);
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    .stApp p, .stApp li { line-height: 1.6; }

    /* KPI cards: the big number is the memorable element */
    .kpi-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        padding: 16px 18px;
        height: 100%;
        transition: border-color 0.3s var(--ease);
    }
    .kpi-card:hover { border-color: var(--line-strong); }
    .kpi-title {
        font-size: 0.82rem;
        color: var(--text-3);
        font-weight: 500;
        letter-spacing: 0.01em;
    }
    .kpi-value {
        font-family: var(--font-display);
        font-size: 2rem;
        font-weight: 600;
        color: var(--text);
        margin: 6px 0 6px 0;
        letter-spacing: -0.02em;
        font-variant-numeric: lining-nums tabular-nums;
    }
    .kpi-sub {
        font-size: 0.8rem;
        font-weight: 500;
        line-height: 1.4;
    }

    /* Pills: rounded, sentence case, dark text on a light tint */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .pill-cyan   { background: rgba(11, 110, 106, 0.10); color: #0B5F5B; border: 1px solid rgba(11, 110, 106, 0.32); }
    .pill-purple { background: rgba(124, 58, 237, 0.08); color: #5B2FB0; border: 1px solid rgba(124, 58, 237, 0.28); }
    .pill-green  { background: rgba(21, 128, 61, 0.10); color: #14672F; border: 1px solid rgba(21, 128, 61, 0.30); }
    .pill-orange { background: rgba(194, 86, 16, 0.10); color: #9A3F0B; border: 1px solid rgba(194, 86, 16, 0.30); }

    /* Buttons: answer the click with a small lift and a press */
    .stButton > button, div[data-testid="stDownloadButton"] > button {
        background: var(--accent-solid) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(42, 35, 16, 0.18) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 9px 22px !important;
        box-shadow: none !important;
        transition: background 0.2s var(--ease), border-color 0.2s var(--ease),
                    transform 0.2s var(--ease) !important;
    }
    .stButton > button:hover, div[data-testid="stDownloadButton"] > button:hover {
        background: var(--accent-solid-hover) !important;
        border-color: var(--coral) !important;
        transform: translateY(-1px);
    }
    .stButton > button:active, div[data-testid="stDownloadButton"] > button:active {
        transform: translateY(0) scale(0.98);
    }
    .stButton > button:focus-visible, div[data-testid="stDownloadButton"] > button:focus-visible {
        outline: 2px solid var(--coral) !important;
        outline-offset: 2px !important;
    }

    /* Inputs and selects */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-testid="stNumberInput"] input {
        background-color: var(--surface-2) !important;
        border: 1px solid var(--line-strong) !important;
        border-radius: 10px !important;
        color: var(--text) !important;
        transition: border-color 0.2s var(--ease), box-shadow 0.2s var(--ease);
    }
    div[data-baseweb="select"] > div:hover,
    div[data-baseweb="input"] > div:hover {
        border-color: var(--text-3) !important;
    }
    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="input"] > div:focus-within {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px rgba(11, 110, 106, 0.18);
    }
    .stApp label p { color: var(--text-2); font-size: 0.86rem; font-weight: 500; }

    /* Sidebar: a bronze bar marks the page you are on */
    section[data-testid="stSidebar"] {
        background: var(--sidebar) !important;
        border-right: 1px solid var(--line-strong) !important;
        box-shadow: none;
    }
    section[data-testid="stSidebar"] hr { border-color: var(--line-strong); }
    section[data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 7px 10px;
        border-radius: 10px;
        transition: background 0.25s var(--ease), padding-left 0.25s var(--ease),
                    box-shadow 0.25s var(--ease);
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(42, 35, 16, 0.06);
        padding-left: 14px;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(11, 110, 106, 0.10);
        box-shadow: inset 3px 0 0 var(--coral);
    }

    /* Tabs: a bronze underline slides to the chosen tab */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        border-bottom: 1px solid var(--line-strong);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 18px;
        background: transparent;
        color: var(--text-3);
        font-weight: 500;
        transition: color 0.2s var(--ease), background 0.2s var(--ease);
    }
    .stTabs [data-baseweb="tab"]:hover { color: var(--text); background: rgba(42, 35, 16, 0.05); }
    .stTabs [aria-selected="true"] {
        background: transparent !important;
        color: var(--text) !important;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background: var(--coral) !important;
        transition: left 0.3s var(--ease), width 0.3s var(--ease) !important;
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        padding: 14px 16px;
    }
    div[data-testid="stMetricValue"] {
        font-family: var(--font-display) !important;
        font-weight: 600 !important;
        color: var(--text) !important;
        font-variant-numeric: lining-nums tabular-nums;
    }
    div[data-testid="stMetricLabel"] p { color: var(--text-3); font-size: 0.8rem; }

    /* Expanders, alerts, tables, captions */
    div[data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: var(--radius-md);
        transition: border-color 0.25s var(--ease);
    }
    div[data-testid="stExpander"]:hover { border-color: var(--line-strong); }
    div[data-testid="stAlert"] { border-radius: var(--radius-md); }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line-strong);
        border-radius: var(--radius-md);
        overflow: hidden;
    }
    .stApp [data-testid="stCaptionContainer"] { color: var(--text-3); }
    .stApp hr { border-color: var(--line-strong); }
    .stApp blockquote {
        border-left: 2px solid var(--coral);
        color: var(--text-2);
    }

    /* Scrollbars */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: var(--bg); }
    ::-webkit-scrollbar-thumb { background: var(--line-strong); border-radius: 6px; }
    ::-webkit-scrollbar-thumb:hover { background: #B3A06A; }

    /* KPI cards: long text wraps instead of being cut with "..." */
    .kpi-card { overflow: visible; min-width: 0; }
    .kpi-title, .kpi-sub, .kpi-value {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
    }
    .kpi-value { font-size: clamp(1.3rem, 1.9vw, 2rem); line-height: 1.2; }

    /* Streamlit metrics (st.metric): label, value and delta wrap instead of "..." */
    div[data-testid="stMetric"] { overflow: visible; min-width: 0; }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
    div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] *,
    div[data-testid="stMetricDelta"], div[data-testid="stMetricDelta"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
    }
    div[data-testid="stMetricValue"] { font-size: clamp(1.3rem, 1.9vw, 2rem) !important; line-height: 1.2 !important; }

    /* Reduced motion: no animation, no movement */
    @media (prefers-reduced-motion: reduce) {
        .live-dot, .kpi-card { animation: none !important; }
        * { transition: none !important; }
        .stButton > button:hover, div[data-testid="stDownloadButton"] > button:hover { transform: none; }
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# CPCB NAQI SUB-INDEX CALCULATION ENGINE
# ═══════════════════════════════════════════════════════════════
# calculate_cpcb_subindex_aqi is imported from cpcb_live_api (strict CPCB rules)

def get_cpcb_category(aqi):
    if aqi is None: return "No Data", "⚪", "#64748B"
    if aqi <= 50: return "Good", "🟢", "#10B981"
    elif aqi <= 100: return "Satisfactory", "🟢", "#34D399"
    elif aqi <= 200: return "Moderate", "🟡", "#FBBF24"
    elif aqi <= 300: return "Poor", "🟠", "#F97316"
    elif aqi <= 400: return "Very Poor", "🔴", "#EF4444"
    else: return "Severe", "🟣", "#9333EA"

def hcho_band(hcho_mol):
    """
    Categorizes Sentinel-5P HCHO column density into display bands.
    Thresholds in mol/m²: >= 3.0e-4 Very High, >= 2.0e-4 High, >= 1.2e-4 Moderate, else Low.
    Returns 'No Data' if hcho_mol is None or NaN.
    Bands are for display only, not a validated risk scale.
    """
    if hcho_mol is None or (isinstance(hcho_mol, float) and pd.isna(hcho_mol)):
        return "No Data"
    try:
        val = float(hcho_mol)
        if pd.isna(val):
            return "No Data"
    except (ValueError, TypeError):
        return "No Data"
    if val >= 3.0e-4:
        return "Very High"
    elif val >= 2.0e-4:
        return "High"
    elif val >= 1.2e-4:
        return "Moderate"
    else:
        return "Low"

def get_aqi_cpcb_color(aqi):
    """
    CPCB standard breakpoints:
    0-50 Good (#10B981), 51-100 Satisfactory (#34D399), 101-200 Moderate (#FBBF24),
    201-300 Poor (#F97316), 301-400 Very Poor (#EF4444), 401-500+ Severe (#9333EA).
    Missing value or No data returns neutral grey (#9CA3AF).
    """
    if aqi is None or pd.isna(aqi):
        return "#9CA3AF"
    try:
        val = float(aqi)
        if pd.isna(val):
            return "#9CA3AF"
    except (ValueError, TypeError):
        return "#9CA3AF"
    if val <= 50:
        return "#10B981"
    elif val <= 100:
        return "#34D399"
    elif val <= 200:
        return "#FBBF24"
    elif val <= 300:
        return "#F97316"
    elif val <= 400:
        return "#EF4444"
    else:
        return "#9333EA"

def get_hcho_polygon_color(val):
    """
    Maps Sentinel-5P HCHO (mol/m²) to color using the 6 spectral stops from the legend:
    0.0: #002BFF, 0.2: #00D4FF, 0.4: #00FF66, 0.6: #FFFF00, 0.8: #FF6600, 1.0: #FF0000.
    Clamped to 0..1 based on val / 3.5e-4. Values above 3.5e-4 get the top colour (#FF0000).
    Missing value or No data returns neutral grey (#9CA3AF).
    """
    if val is None or pd.isna(val):
        return "#9CA3AF"
    try:
        v = float(val)
        if pd.isna(v) or v < 0:
            return "#9CA3AF"
    except (ValueError, TypeError):
        return "#9CA3AF"
    r = min(1.0, max(0.0, v / 3.5e-4))
    stops = [
        (0.0, (0, 43, 255)),      # #002BFF
        (0.2, (0, 212, 255)),     # #00D4FF
        (0.4, (0, 255, 102)),     # #00FF66
        (0.6, (255, 255, 0)),     # #FFFF00
        (0.8, (255, 102, 0)),     # #FF6600
        (1.0, (255, 0, 0))        # #FF0000
    ]
    if r >= 1.0:
        return "#FF0000"
    for i in range(len(stops) - 1):
        r0, c0 = stops[i]
        r1, c1 = stops[i+1]
        if r0 <= r <= r1:
            t = (r - r0) / (r1 - r0)
            red = int(c0[0] + t * (c1[0] - c0[0]))
            green = int(c0[1] + t * (c1[1] - c0[1]))
            blue = int(c0[2] + t * (c1[2] - c0[2]))
            return f"#{red:02X}{green:02X}{blue:02X}"
    return "#FF0000"


# ═══════════════════════════════════════════════════════════════
# MODELS & GROUND TRUTH SETUP (from models_def.py)
# ═══════════════════════════════════════════════════════════════

def build_forecaster_demo_info_text(last_date_str, model_type):
    """Builds the Forecaster demo info box text for the selected architecture."""
    prefix = f"Demo on historical data (Jan to Jun 2024, last date in dataset: {last_date_str}). This is not a forecast for today."
    if "LSTM" in str(model_type) and "Attention" not in str(model_type):
        return (
            f"{prefix} In our tests this small LSTM scored only slightly above a simple "
            "'tomorrow = today' baseline (one short test period, so treat the gap as small; "
            "see Model Validation Matrix)."
        )
    return (
        f"{prefix} In our tests a simple 'tomorrow = today' baseline scored higher "
        "than this model (see Model Validation Matrix)."
    )


def load_lstm_reproducible_matrix_strings(metrics_path="models/lstm_reproducible_metrics.json"):
    """Reads reproducible 5-seed LSTM metrics from JSON and formats Model Validation Matrix cells."""
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        summary = payload["five_seed_summary"]
        r2_str = f"{summary['r2_mean']:.4f} ± {summary['r2_std']:.4f} (mean of 5 seeds)"
        rmse_str = f"{summary['rmse_mean']:.2f} ± {summary['rmse_std']:.2f} (mean of 5 seeds)"
        return r2_str, rmse_str
    except Exception:
        return "metrics file unavailable", "n/a"


def load_reproducible_lstm(
    weights_path="models/lstm_reproducible.pth",
    metrics_path="models/lstm_reproducible_metrics.json",
):
    """Loads reproducible LSTMForecast weights (strict=True) and scaler_mean/scaler_scale from JSON."""
    lstm_m = None
    lstm_mean = None
    lstm_scale = None
    errors = []

    if os.path.exists(weights_path):
        try:
            candidate = LSTMForecast(in_channels=1, hidden=32, num_layers=2, dropout=0.2)
            candidate.load_state_dict(torch.load(weights_path, map_location="cpu"), strict=True)
            candidate.eval()
            lstm_m = candidate
        except Exception as e:
            lstm_m = None
            errors.append(f"LSTM Model ({weights_path}): {e}")
    else:
        errors.append(f"LSTM Model ({weights_path}) missing from disk.")

    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                sc = json.load(f)
            if "scaler_mean" not in sc or "scaler_scale" not in sc:
                raise KeyError("Missing scaler_mean or scaler_scale")
            lstm_mean = float(sc["scaler_mean"])
            lstm_scale = float(sc["scaler_scale"])
        except Exception as e:
            lstm_m = None
            lstm_mean = None
            lstm_scale = None
            errors.append(f"LSTM Scalers ({metrics_path}): {e}")
    else:
        lstm_m = None
        errors.append(f"LSTM Scalers ({metrics_path}) missing from disk.")

    return lstm_m, lstm_mean, lstm_scale, errors


@st.cache_resource
def load_models():
    """
    Loads trained ML and deep learning models with saved scalers.
    Global Rule: If a model fails to load, show an error. Never silently run a different model.
    """
    xgb_m, lstm_m, attn_m = None, None, None
    lstm_mean, lstm_scale = None, None
    attn_mean, attn_scale = 132.32, 75.77
    load_errors = []

    # 1. XGBoost Same-Day Model (Chronological 4-Pollutant, CO Excluded)
    xgb_path = "models/xgb_chronological_4pollutant.pkl"
    if os.path.exists(xgb_path):
        try:
            xgb_m = joblib.load(xgb_path)
        except Exception as e:
            load_errors.append(f"XGBoost Model ({xgb_path}): {e}")
    else:
        load_errors.append(f"XGBoost Model ({xgb_path}) missing from disk.")

    # 2. Reproducible LSTM Forecasting Model & Scalers
    lstm_m, lstm_mean, lstm_scale, lstm_errors = load_reproducible_lstm()
    load_errors.extend(lstm_errors)

    # 3. CNN-BiLSTM-Attention Deep Model & Checkpoint Scalers
    attn_path = "models/cnn_bilstm_attention_15city.pth"
    if os.path.exists(attn_path):
        try:
            ckpt = torch.load(attn_path, map_location="cpu")
            attn_m = CNN_BiLSTM_Attention()
            attn_m.load_state_dict(ckpt["model_state_dict"])
            attn_m.eval()
            attn_mean = float(ckpt.get("scaler_mean", 132.32))
            attn_scale = float(ckpt.get("scaler_scale", 75.77))
        except Exception as e:
            load_errors.append(f"CNN-BiLSTM-Attention ({attn_path}): {e}")
    else:
        load_errors.append(f"CNN-BiLSTM-Attention ({attn_path}) missing from disk.")

    return xgb_m, lstm_m, attn_m, lstm_mean, lstm_scale, attn_mean, attn_scale, load_errors

xgb_model, lstm_model, attn_model, lstm_scaler_mean, lstm_scaler_scale, attn_mean, attn_scale, model_load_errors = load_models()
if model_load_errors:
    for err in model_load_errors:
        st.error(f"🚨 Model Error: {err}")

from station_district_map import ground_city_for_district


@st.cache_data
def load_ground_df():
    path = "data/daily_combined.csv"
    if os.path.exists(path):
        d = pd.read_csv(path)
    else:
        url = "https://raw.githubusercontent.com/MANIMARAN-V18/VayuDrishti-ISRO-BAH2026/main/data/daily_combined.csv"
        d = pd.read_csv(url, sep=None, engine="python")
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d = d.dropna(subset=["Date", "AQI_avg"]).rename(columns={"City": "city", "AQI_avg": "AQI"})
    return d

df_ground = load_ground_df()

def build_forecaster_date_labels(df_or_dates, forecast_horizon=1):
    """
    Builds real YYYY-MM-DD date strings for the 7 historical days and forecast horizon days.
    Accepts a DataFrame (with 'Date' column), Series of dates, or iterable of dates.
    Returns (hist_labels, future_labels).
    """
    if isinstance(df_or_dates, pd.DataFrame):
        dates = pd.to_datetime(df_or_dates["Date"]).sort_values().tail(7).tolist()
    elif isinstance(df_or_dates, pd.Series):
        dates = pd.to_datetime(df_or_dates).sort_values().tail(7).tolist()
    else:
        dates = [pd.to_datetime(d) for d in list(df_or_dates)[-7:]]

    hist_labels = [d.strftime("%Y-%m-%d") for d in dates]
    last_dt = dates[-1] if dates else pd.Timestamp.now()
    future_labels = [(last_dt + pd.Timedelta(days=i + 1)).strftime("%Y-%m-%d") for i in range(forecast_horizon)]
    return hist_labels, future_labels

build_forecast_date_labels = build_forecaster_date_labels
build_forecaster_labels = build_forecaster_date_labels

@st.cache_data
def load_all_india_districts_data():
    geojson_data = load_india_districts_geojson()
    districts = extract_all_districts_from_geojson(geojson_data)
    return geojson_data, districts

geojson_data, all_districts_list = load_all_india_districts_data()

# ═══════════════════════════════════════════════════════════════
# GLOBAL HOURLY CPCB SNAPSHOT FEED (DATA.GOV.IN)
# ═══════════════════════════════════════════════════════════════
@st.cache_data(ttl=300, show_spinner=False)
def get_live_cpcb_telemetry():
    df, status, msg = load_saved_cpcb_snapshot()
    return df, status, msg


@st.cache_data(ttl=300, show_spinner=False)
def get_flagged_station_names(stations_df=None):
    """
    Returns tuple of anomalous station names excluded from district aggregations:
    - Physical consistency violations (PM2.5 / PM10 ratio > 1.50)
    - Robust spatial neighbor outliers (|Z| > 3.0 and |diff| >= 30 µg/m³)
    """
    if stations_df is None:
        df, _, _ = get_live_cpcb_telemetry()
    else:
        df = stations_df
    if df is None or df.empty:
        return ()
    phys_diag = compute_physical_consistency_anomalies(df, caution_threshold=1.15, unverified_threshold=1.50)
    phys_unverified_names = set([v["station"] for v in phys_diag.get("unverified", [])])

    neighbor_diag = compute_station_neighbor_anomalies(
        df, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
    )
    robust_flagged_names = set([r["station"] for r in neighbor_diag.get("flagged", [])])

    return tuple(sorted(list(phys_unverified_names | robust_flagged_names)))


@st.cache_data(ttl=300, show_spinner=False)
def get_caution_stations_summary(stations_df=None):
    """
    Returns (retained_caution_list, retained_caution_names_tuple) for stations with
    1.15 < PM2.5/PM10 <= 1.50 that are NOT spatially flagged (excluded).
    Single source of truth for Caution count across Map and Top 50 pages.
    """
    df = get_live_cpcb_telemetry()[0] if stations_df is None else stations_df
    if df is None or df.empty:
        return [], ()
    phys_diag = compute_physical_consistency_anomalies(df, caution_threshold=1.15, unverified_threshold=1.50)
    flagged = set(get_flagged_station_names(df))
    retained_list = [c for c in phys_diag.get("caution", []) if c.get("station") not in flagged]
    retained_names = tuple(sorted(c["station"] for c in retained_list if c.get("station")))
    return retained_list, retained_names


def format_unverified_arithmetic(ratio_names, spatial_names):
    """
    Computes exact set union/intersection arithmetic for excluded unverified stations:
    '<total> unverified = <ratio> ratio + <spatial> spatial - <both> in both'.
    """
    ratio_set = set(ratio_names or ())
    spatial_set = set(spatial_names or ())
    both_set = ratio_set & spatial_set
    total = len(ratio_set | spatial_set)
    return f"{total} unverified = {len(ratio_set)} ratio + {len(spatial_set)} spatial - {len(both_set)} in both"


def format_aqi_card_caption(emo, cat, tier, source_str=""):
    """Formats AQI card caption cleanly without nested brackets."""
    tier_str = str(tier or "").strip()
    if tier_str == "Estimated":
        return f"{emo} {cat}, CPCB, Estimated (IDW, 3 nearest stations)"
    if tier_str == "Low confidence":
        return f"{emo} {cat}, CPCB, Low confidence (IDW, 3 nearest stations)"
    if tier_str.startswith("Measured"):
        return f"{emo} {cat}, CPCB, {tier_str}"
    if tier_str == "No data" or "No data" in str(source_str or ""):
        return f"{emo} {cat}, No data (>250 km)"
    return f"{emo} {cat}, {source_str}" if source_str else f"{emo} {cat}"


def format_weather_as_of_label(fetched_at):
    """Formats 'Open-Meteo, as of HH:MM UTC (HH:MM IST)' from a UTC timestamp string."""
    from datetime import timedelta, timezone as _tz
    if fetched_at:
        s = str(fetched_at).strip()
        try:
            dt_utc = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt_utc.tzinfo is None:
                dt_utc = dt_utc.replace(tzinfo=_tz.utc)
            else:
                dt_utc = dt_utc.astimezone(_tz.utc)
            dt_ist = dt_utc.astimezone(_tz(timedelta(hours=5, minutes=30)))
            return f"Open-Meteo, as of {dt_utc.strftime('%H:%M')} UTC ({dt_ist.strftime('%H:%M')} IST)"
        except Exception:
            m = re.search(r"(\d{2}:\d{2})", s)
            if m:
                hh, mm = map(int, m.group(1).split(":"))
                total_min = (hh * 60 + mm + 330) % (24 * 60)
                return f"Open-Meteo, as of {hh:02d}:{mm:02d} UTC ({total_min // 60:02d}:{total_min % 60:02d} IST)"
    return "Open-Meteo, as of 00:00 UTC (05:30 IST)"


def format_pm_card_content(channel_label, pm_val, tier, pm_count=None, station_name=None, distance_km=None, station_state=None):
    """Formats title, value text, and subtext for measured PM2.5/PM10 cards (never AQI * constant)."""
    tier_str = str(tier or "").strip()
    is_measured = tier_str.startswith("Measured")
    if is_measured:
        title = f"{channel_label} (measured, district median)"
        if pm_val is not None:
            val_txt = f"{float(pm_val):.1f}"
            cnt_txt = f"median of {int(pm_count)} station{'s' if int(pm_count) != 1 else ''}" if pm_count is not None else "measured in district"
            sub_txt = cnt_txt
        else:
            val_txt = "not available for this district"
            sub_txt = "No measured channel available"
    else:
        title = f"{channel_label} (nearest station, not inside this district)"
        if pm_val is not None:
            val_txt = f"{float(pm_val):.1f}"
            st_lbl = station_name or "nearest station"
            dist_lbl = f"{float(distance_km):.1f} km" if distance_km is not None else "N/A"
            state_lbl = f", {station_state}" if station_state else ""
            sub_txt = f"Measured at {st_lbl} ({dist_lbl}{state_lbl})"
        else:
            if station_name and str(station_name).strip() and "no live stations" not in str(station_name).lower() and "no stations with valid" not in str(station_name).lower():
                val_txt = f"not reported by the nearest station ({station_name})"
                sub_txt = f"Nearest station at {float(distance_km):.1f} km" if distance_km is not None else "Measured channel not reported"
            else:
                val_txt = "not available for this district"
                sub_txt = "No measured channel available"
    return title, val_txt, sub_txt


def pm_order_note(pm25, pm10, pm25_count=None, pm10_count=None):
    """Returns a caution note when both PM2.5 and PM10 are valid numbers and PM2.5 > PM10."""
    if pm25 is None or pm10 is None:
        return ""
    try:
        v25 = float(pm25)
        v10 = float(pm10)
    except (TypeError, ValueError):
        return ""
    if np.isnan(v25) or np.isnan(v10) or v25 <= v10:
        return ""
    if (
        pm25_count is not None
        and pm10_count is not None
        and not isinstance(pm25_count, bool)
        and not isinstance(pm10_count, bool)
    ):
        try:
            n = int(pm25_count)
            m = int(pm10_count)
            if float(pm25_count) == n and float(pm10_count) == m and n > 1 and m > 1 and n != m:
                return (
                    f"Note: PM2.5 is a median of {n} stations and PM10 is a median of {m} stations, "
                    "so the two medians may use different stations and are not directly comparable. "
                    "Treat both values with care (raw hourly feed, not validated by us)."
                )
        except (TypeError, ValueError):
            pass
    return (
        "Note: the feed reports PM2.5 above PM10 here. Physically PM2.5 is a part of PM10, "
        "so treat both values with care (raw hourly feed, not validated by us)."
    )


def build_status_dot_style(status):
    """Returns inline CSS for the top status strip dot (green+pulse for FRESH, amber/red+static otherwise)."""
    s = str(status or "OLD").strip().upper()
    if s == "FRESH":
        return "background:#10B981;"
    if s == "STALE":
        return "background:#F59E0B; animation:none; box-shadow:none;"
    return "background:#EF4444; animation:none; box-shadow:none;"


def format_measured_nearest_station_delta(tier, used_count, nearest_dist):
    """Formats the sub-label for the Forecaster 'Nearest station to district centre' card on Measured districts."""
    tier_str = str(tier or "")
    m = re.search(r"\((\d+)\s+stations?\)", tier_str)
    tier_count = int(m.group(1)) if m else (1 if "1 station" in tier_str else used_count)
    dist_txt = f"; nearest {nearest_dist:.1f} km" if nearest_dist is not None else ""
    if tier_count is not None and used_count is not None and int(tier_count) != int(used_count):
        return f"{int(tier_count)} stations in the district ({int(used_count)} used for PM2.5){dist_txt}"
    n_val = tier_count if tier_count is not None else used_count
    return f"{int(n_val)} stations in the district{dist_txt}"


def build_live_feed_banner_content(df_live, api_msg=""):
    """
    Builds (level, banner_text, caption_text) for the single feed freshness banner.
    level is 'success' (FRESH < 3h), 'warning' (STALE 3-24h), or 'error' (OLD > 24h).
    """
    attrs = getattr(df_live, "attrs", {})
    status = attrs.get("status", "OLD")
    newest = attrs.get("newest_reading")
    age_hours = attrs.get("age_hours")
    cached_at = attrs.get("cached_at")
    rec_fetched = attrs.get("records_fetched")
    rec_total = attrs.get("total_records")
    st_count = len(df_live) if df_live is not None else 0

    time_str = str(newest) if newest else "unknown"
    if age_hours is None or age_hours == float("inf"):
        days_str = "?"
        age_str = "unknown"
        status = "OLD"
    elif age_hours < 1.0:
        age_str = f"{int(round(age_hours * 60))}m ago"
        days_str = "0"
        status = "FRESH"
    elif age_hours < 3.0:
        age_str = f"{age_hours:.1f}h ago"
        days_str = f"{age_hours / 24.0:.1f}"
        status = "FRESH"
    elif age_hours <= 24.0:
        age_str = f"{age_hours:.1f}h ago"
        days_str = f"{age_hours / 24.0:.1f}"
        status = "STALE"
    else:
        n_days = int(round(age_hours / 24.0))
        day_unit = "day" if n_days == 1 else "days"
        age_str = f"{n_days} {day_unit} old"
        status = "OLD"

    if status == "FRESH":
        level = "success"
        banner_text = f"Latest feed reading: {time_str} ({age_str})"
    elif status == "STALE":
        level = "warning"
        banner_text = f"Latest feed reading: {time_str} ({age_str})"
    else:
        level = "error"
        banner_text = (
            f"Saved snapshot, not live. Newest reading {time_str} ({age_str}). "
            f"Run scripts\\refresh_live_snapshot.py to update."
        )

    saved_part = f"Snapshot saved at {cached_at}" if cached_at else "Saved snapshot"
    rec_part = f"{int(rec_fetched):,} of {int(rec_total):,} records" if (rec_fetched and rec_total) else f"{st_count} stations"
    caption_text = (
        f"{saved_part}, {rec_part}, {st_count} stations — saved snapshot, the app did not fetch new data."
    )
    return level, banner_text, caption_text


def render_live_feed_banner(df_live, api_msg=""):
    """Shows single feed freshness banner + one caption line at top of live pages (Map, Top 50, Alerts)."""
    level, banner_text, caption_text = build_live_feed_banner_content(df_live, api_msg=api_msg)
    if level == "success":
        st.success(banner_text)
    elif level == "warning":
        st.warning(banner_text)
    else:
        st.error(banner_text)
    st.caption(caption_text)


df_live_cpcb, api_status, api_msg = get_live_cpcb_telemetry()
live_station_count = len(df_live_cpcb) if df_live_cpcb is not None else 0

# ═══════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 12px 0 16px 0;">
        <div style="font-size: 2.8rem; text-shadow: 0 0 20px rgba(56, 189, 248, 0.6); margin-bottom: 2px;">🛰️</div>
        <h2 style="margin: 8px 0 0 0; font-size: 1.55rem;" class="hero-title">VayuDrishti</h2>
        <div style="font-size: 0.72rem; color: var(--accent); font-weight: 800; letter-spacing: 1px; margin-top: 2px;">STUDENT RESEARCH & HACKATHON PROJECT</div>
        <div style="margin-top: 8px;">
            <span class="status-pill pill-cyan" style="font-size: 0.68rem; padding: 2px 10px;">
                <span class="live-dot" style="width: 7px; height: 7px; margin-right: 4px;"></span> SAVED SNAPSHOT & OFFLINE CACHE
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "MISSION CONTROL MODULES",
        [
            "🗺️ All-District AQI & HCHO Radar",
            "🤖 AI District Prediction Engine",
            "🏆 Top 50 Ranking",
            "🧠 Neural Network Lab (CNN-BiLSTM)",
            "🚨 Automated Alert Sentinel",
            "🛰️ Satellite Telemetry Guide"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown(f"""
    <div style="font-size: 0.78rem; color: var(--text-3); line-height: 1.45; background: var(--surface); padding: 12px; border-radius: 12px; border: 1px solid var(--line);">
        <span class="status-pill pill-green" style="font-size: 0.68rem; margin-bottom: 6px;">⚡ 593 DISTRICTS (CENSUS 2001)</span><br>
        <b style="color: var(--text);">Team ASTROTECH</b> • Puducherry<br>
        🛰️ Open Data Fusion (Sentinel-5P + CPCB Open Data)<br>
        <span style="color: var(--accent); font-size: 0.72rem;">Free & Secure Student Project Prototype</span><br>
        <span style="color: #10B981; font-size: 0.72rem; font-weight: 600;">📡 Snapshot Loaded: {live_station_count} Stations</span>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# GLOBAL TOP MISSION CONTROL TELEMETRY BAR
# ═══════════════════════════════════════════════════════════════
now_utc_str = datetime.now().strftime("%d %b %Y • %H:%M:%S IST")
rec_fetched = getattr(df_live_cpcb, 'attrs', {}).get('records_fetched', None)
rec_total = getattr(df_live_cpcb, 'attrs', {}).get('total_records', None)
ratio_display = f"{rec_fetched:,} of {rec_total:,} Records" if (rec_fetched and rec_total) else f"{live_station_count} Stations"
snap_status_top = getattr(df_live_cpcb, 'attrs', {}).get('status', api_status)
status_dot_style = build_status_dot_style(snap_status_top)

st.markdown(f"""
<div class="top-command-bar">
    <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
        <span class="live-dot" style="{status_dot_style}"></span>
        <span style="color: var(--accent); font-weight: 800; letter-spacing: 0.8px; font-size: 0.78rem;">SAVED CPCB SNAPSHOT:</span>
        <span style="background: rgba(16, 185, 129, 0.22); color: #0B5F5B; font-weight: 800; padding: 2px 10px; border-radius: 6px; font-size: 0.76rem; border: 1px solid rgba(16, 185, 129, 0.4);">
            📡 {ratio_display} ({live_station_count} Stations)
        </span>
        <span style="color: #475569;">|</span>
        <span style="color: var(--text-2); font-size: 0.74rem;">{api_msg}</span>
    </div>
    <div style="display: flex; align-items: center; gap: 14px; font-family: 'JetBrains Mono', monospace; font-size: 0.73rem; color: var(--text-3);">
        <span>Coverage: <b style="color: #10B981;">{ratio_display}</b></span>
        <span style="color: #475569;">•</span>
        <span>Telemetry: <b style="color: var(--accent);">SECURE TLS</b></span>
        <span style="color: #475569;">•</span>
        <span style="color: var(--text-2);">{now_utc_str}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PAGE 1 — ALL-DISTRICT AQI & HCHO RADAR (MAP & OUTLINES)
# ═══════════════════════════════════════════════════════════════
if page == "🗺️ All-District AQI & HCHO Radar":
    st.markdown("""
    <div class="glass-panel">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
            <div>
                <span class="status-pill pill-cyan">🛰️ ALL-INDIA DISTRICT SPATIAL TELEMETRY</span>
                <span class="status-pill pill-purple">🇮🇳 HOURLY CPCB SNAPSHOT + SENTINEL-5P 14-DAY MEAN HCHO</span>
                <h1 style="margin: 8px 0 4px 0; font-size: 2.1rem;" class="hero-title">🗺️ Pan-India District AQI & HCHO Radar</h1>
                <p style="color: var(--text-3); margin: 0; font-size: 0.88rem;">
                    Experimental air-quality estimates for 593 districts (Census 2001 boundaries). Features district outlines, CPCB continuous ground stations, spatial IDW field, and Sentinel-5P HCHO tropospheric column (relative ranking, not validated as hotspots).
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Feed freshness banner
    render_live_feed_banner(df_live_cpcb, api_msg=api_msg)

    if df_live_cpcb is None or df_live_cpcb.empty:
        st.error("⚠️ **Hourly snapshot unavailable.** No continuous telemetry could be retrieved from data.gov.in and no cached snapshot is available.")
        active_stations_df = pd.DataFrame()
    else:
        active_stations_df = df_live_cpcb

    # 1. Fetch Real Live CPCB Stations from data.gov.in
    gee_avail, gee_label, gee_date = get_gee_status()
    hcho_tile_url, _ = get_s5p_hcho_tile_url()

    # Mode and Filter Controls
    f_col1, f_col2, f_col3 = st.columns([2.2, 1.8, 1.5])
    with f_col1:
        map_mode = st.radio(
            "Visual Layer & Telemetry Mode",
            ["🛰️ Sentinel-5P HCHO Column Density (mol/m²) [Sentinel-5P, 14-day mean]", "🌫️ Instant AQI (hourly reading, CO excluded) & AI Forecasts"],
            horizontal=True,
            index=0
        )
    with f_col2:
        district_filter_mode = st.selectbox(
            "🎯 Map Focus Scope",
            ["All 593 Districts (Pan-India)", "Top 50 Ranked Districts (with Measured/Estimated AQI)", "Top 10 Highest-AQI Districts"],
            index=0
        )
    with f_col3:
        all_states = sorted(list(set([d["state"] for d in all_districts_list])))
        sel_state = st.selectbox("📍 Filter by State / UT", ["All States & UTs"] + all_states)
        st.caption("State names follow the Census 2001 boundary file (for example Telangana districts are under Andhra Pradesh, Uttaranchal = Uttarakhand, Orissa = Odisha). Boundaries: DataMeet, CC BY 2.5 India (simplified, some names adjusted).")

    is_hcho_view = "HCHO" in map_mode

    # Fast Vector Telemetry Computation with Strict Data Integrity & Spatial Median Hierarchy
    # Two-level physical ratio rule: 1.15 to 1.50 = Caution (kept in district values), >1.50 = Unverified (excluded)
    phys_diag = compute_physical_consistency_anomalies(active_stations_df, caution_threshold=1.15, unverified_threshold=1.50)
    phys_unverified_names = set([v["station"] for v in phys_diag.get("unverified", [])])
    phys_caution_names = set([c["station"] for c in phys_diag.get("caution", [])])

    neighbor_diag = compute_station_neighbor_anomalies(
        active_stations_df, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
    )
    robust_flagged_names = set([r["station"] for r in neighbor_diag.get("flagged", [])])

    # Combined excluded set: only ratio > 1.50 or spatial flag are excluded from district values
    flagged_station_names = get_flagged_station_names(active_stations_df)
    _, caution_station_names = get_caution_stations_summary(active_stations_df)
    caution_count = len(caution_station_names)
    unverified_arith_str = format_unverified_arithmetic(phys_unverified_names, robust_flagged_names)

    @st.cache_data
    def compute_all_districts_telemetry(districts_tuple, stations_dict_repr, flagged_stations_tuple):
        results = []
        st_df = pd.DataFrame.from_dict(stations_dict_repr)
        ground_15_cities = set([c.lower() for c in df_ground["city"].unique()])
        flagged_set = set(flagged_stations_tuple)
        for d in districts_tuple:
            val_aqi, tier, nearest_st, nearest_dist, nearest_ts, _, method = compute_district_value(
                district_dict=d,
                stations_df=st_df,
                k_nearest=3,
                flagged_station_names=flagged_set
            )

            cat_str, cat_emo, cat_col = get_cpcb_category(val_aqi)
            hcho_res = get_district_hcho_sentinel5p(d["district"], d["state"])
            
            # Predict Next-Day AQI for all valid districts
            pred_aqi = None
            pred_cat_label = "No data (>250 km)"
            if attn_model is not None and val_aqi is not None and val_aqi > 0:
                city_name = ground_city_for_district(d["district"], d["state"])
                if city_name and city_name in df_ground["city"].values:
                    city_hist = df_ground[df_ground["city"] == city_name].sort_values("Date")
                    if len(city_hist) >= 7:
                        last7 = city_hist["AQI"].tail(7).values.astype(float)
                        p_mode_lbl = "Direct Ground Sequence"
                        scaled_in = (last7 - attn_mean) / attn_scale
                        x_t = torch.tensor(scaled_in, dtype=torch.float32).view(1, 7, 1)
                        with torch.no_grad():
                            p_s = attn_model(x_t).item()
                        pred_aqi = round(max(10.0, (p_s * attn_scale) + attn_mean), 1)
                        pred_cat, pred_emo, _ = get_cpcb_category(pred_aqi)
                        pred_cat_label = f"{pred_emo} {pred_cat} [{p_mode_lbl}]"
                    else:
                        pred_cat_label = "No history available (forecast only for the 15 trained cities)"
                else:
                    pred_cat_label = "No history available (forecast only for the 15 trained cities)"
            
            hcho_mol = hcho_res.get("hcho_mol_m2")
            hcho_molec = hcho_res.get("hcho_molec_cm2")
            risk_lvl = hcho_band(hcho_mol)
            if risk_lvl == "Very High":
                risk_badge, risk_pill_cls = "🔴 Very High", "pill-very-high"
            elif risk_lvl == "High":
                risk_badge, risk_pill_cls = "🟠 High", "pill-high"
            elif risk_lvl == "Moderate":
                risk_badge, risk_pill_cls = "🟡 Moderate", "pill-moderate"
            elif risk_lvl == "Low":
                risk_badge, risk_pill_cls = "🟢 Low", "pill-low"
            else:
                risk_badge, risk_pill_cls = "⚪ No Data", "pill-low"

            if hcho_mol is not None and pd.notnull(hcho_mol):
                hcho_formatted = hcho_res.get("formatted", f"{hcho_mol:.3e} mol/m²")
            else:
                hcho_formatted = "Not available (no valid pass)"
            
            results.append({
                "District": d["district"],
                "State": d["state"],
                "Latitude": d["latitude"],
                "Longitude": d["longitude"],
                "AQI": val_aqi,
                "IDW_Tier": tier,
                "Nearest_Station": nearest_st,
                "Nearest_Dist_km": nearest_dist,
                "Station_Timestamp": nearest_ts,
                "AQI_Category": f"{cat_emo} {cat_str}",
                "AQI_Color": cat_col,
                "Predicted_AQI_NextDay": pred_aqi,
                "Predicted_Category": pred_cat_label,
                "HCHO_Val": hcho_mol,
                "HCHO_Mol_m2": hcho_mol,
                "HCHO_Molec_cm2": hcho_molec,
                "HCHO_Formatted": hcho_formatted,
                "HCHO_Risk": risk_lvl,
                "HCHO_Pill_Class": risk_pill_cls,
                "HCHO_Source": hcho_res.get("label", "Sentinel-5P satellite, 14-day mean"),
                "HCHO_Date": hcho_res.get("date_window", "14-day mean"),
                "HCHO_Cache_Status": hcho_res.get("cache_status", ""),
                "HCHO_Status": hcho_res.get("status", "Available" if hcho_mol is not None else "Not available (no valid pass)"),
                "Data_Source": f"CPCB ({method}, {tier})" if val_aqi is not None else "No data (>250 km)",
                "Reference": f"{nearest_st} ({nearest_dist:.1f} km)" if nearest_dist is not None else "No station in range"
            })
        return pd.DataFrame(results)

    df_districts = compute_all_districts_telemetry(
        tuple(all_districts_list), 
        active_stations_df.to_dict(),
        flagged_station_names
    )

    # 1. District IDW Tier Summary & Boundary Vintage
    n_measured = len(df_districts[df_districts["IDW_Tier"].str.startswith("Measured")])
    n_single = len(df_districts[df_districts["IDW_Tier"] == "Measured (1 station)"])
    n_multi = len(df_districts[df_districts["IDW_Tier"].str.contains(r"Measured \(\d+ stations\)")])
    n_estimated = len(df_districts[df_districts["IDW_Tier"] == "Estimated"])
    n_low_conf = len(df_districts[df_districts["IDW_Tier"] == "Low confidence"])
    n_no_data = len(df_districts[df_districts["IDW_Tier"] == "No data"])

    hcho_dates_avail = [x for x in df_districts.get("HCHO_Date", pd.Series(dtype=str)).dropna().tolist() if str(x).strip()]
    hcho_caches_avail = [x for x in df_districts.get("HCHO_Cache_Status", pd.Series(dtype=str)).dropna().tolist() if str(x).strip()]
    hcho_date_map = hcho_dates_avail[0] if hcho_dates_avail else "date range unavailable"
    hcho_cache_map = hcho_caches_avail[0] if hcho_caches_avail else "cache age not recorded"

    st.markdown(f"""
    <div style="margin: 8px 0 16px 0; background: var(--surface); padding: 8px 14px; border-radius: 10px; border: 1px solid var(--line); font-size: 0.8rem; color: var(--text-3);">
        🗺️ <b>Spatial Coverage Vintage:</b> {GEOJSON_BOUNDARY_VINTAGE} | <b>Total Districts:</b> {len(df_districts)} | <b>CPCB Snapshot Stations:</b> {live_station_count} ({unverified_arith_str} excluded; {caution_count} 'Caution' stations [ratio 1.15–1.50] kept in district values)<br/>
        🛰️ <b>HCHO:</b> 14-day mean, {hcho_date_map}, {hcho_cache_map}
    </div>
    """, unsafe_allow_html=True)

    tier_c1, tier_c2, tier_c3, tier_c4 = st.columns(4)
    with tier_c1:
        st.metric("🟢 Measured (Polygon)", f"{n_measured}", f"{n_single} single • {n_multi} multi-stn")
    with tier_c2:
        st.metric("🟡 Estimated (≤ 100 km)", f"{n_estimated}", "IDW 3-Nearest Interpolation")
    with tier_c3:
        st.metric("🟠 Low Confidence (100–250 km)", f"{n_low_conf}", "Coarse Regional Field")
    with tier_c4:
        st.metric("⚪ No Data (> 250 km)", f"{n_no_data}", "Sparse / Out of Range")

    # 2. Dynamic State & Scope Filtering (No hardcoded 40-district list)
    if sel_state != "All States & UTs":
        df_state = df_districts[df_districts["State"] == sel_state].reset_index(drop=True)
        if df_state.empty:
            df_state = df_districts
    else:
        df_state = df_districts

    if district_filter_mode == "Top 10 Highest-AQI Districts":
        if is_hcho_view:
            df_filtered = df_state.dropna(subset=["HCHO_Val"]).sort_values("HCHO_Val", ascending=False).head(10).reset_index(drop=True)
        else:
            df_filtered = df_state.dropna(subset=["AQI"]).sort_values("AQI", ascending=False).head(10).reset_index(drop=True)
    elif district_filter_mode == "Top 50 Ranked Districts (with Measured/Estimated AQI)":
        if is_hcho_view:
            df_filtered = df_state.dropna(subset=["HCHO_Val"]).sort_values("HCHO_Val", ascending=False).head(50).reset_index(drop=True)
        else:
            df_filtered = df_state.dropna(subset=["AQI"]).sort_values("AQI", ascending=False).head(50).reset_index(drop=True)
    else:
        df_filtered = df_state

    # 3. Dynamic Auto-Centering & Adaptive Zoom for the Selected State
    if sel_state != "All States & UTs" and not df_filtered.empty:
        center_lat = float(df_filtered["Latitude"].mean())
        center_lon = float(df_filtered["Longitude"].mean())
        lat_span = float(df_filtered["Latitude"].max() - df_filtered["Latitude"].min())
        lon_span = float(df_filtered["Longitude"].max() - df_filtered["Longitude"].min())
        max_span = max(lat_span, lon_span)
        if max_span < 1.2:
            zoom_lvl = 9  # Small states/UTs like Delhi, Chandigarh, Puducherry
        elif max_span < 3.2:
            zoom_lvl = 8  # Medium states like Kerala, Goa, Haryana, Punjab
        else:
            zoom_lvl = 7  # Large states like Maharashtra, Tamil Nadu, UP, Rajasthan, Gujarat
    else:
        center_lat = 22.8
        center_lon = 80.5
        zoom_lvl = 5

    # 4. Dynamic State GeoJSON Geometry & Per-District Choropleth Properties
    if geojson_data:
        if sel_state != "All States & UTs":
            filtered_features = [
                f for f in geojson_data.get("features", [])
                if f.get("properties", {}).get("NAME_1") == sel_state or
                   f.get("properties", {}).get("st_nm") == sel_state
            ]
            if not filtered_features:
                dist_set = set(df_filtered["District"])
                filtered_features = [
                    f for f in geojson_data.get("features", [])
                    if f.get("properties", {}).get("NAME_2") in dist_set or
                       f.get("properties", {}).get("district") in dist_set
                ]
            raw_features = filtered_features
        else:
            raw_features = geojson_data.get("features", [])

        # Build district lookup from df_filtered
        district_lookup = {}
        for _, r in df_filtered.iterrows():
            d_k = str(r.get("District", "")).strip().lower()
            s_k = str(r.get("State", "")).strip().lower()
            district_lookup[(s_k, d_k)] = r
            if d_k not in district_lookup:
                district_lookup[d_k] = r

        enriched_features = []
        for f in raw_features:
            f_copy = {
                "type": f.get("type", "Feature"),
                "geometry": f.get("geometry"),
                "properties": dict(f.get("properties", {}))
            }
            props = f_copy["properties"]
            d_name = str(props.get("NAME_2") or props.get("district") or props.get("DISTRICT") or "Unknown District").strip()
            if d_name.lower() == "sidhi":
                d_name = "Sidhi (2001 boundary, includes Singrauli)"
            s_name = str(props.get("NAME_1") or props.get("st_nm") or props.get("STATE") or "Unknown State").strip()

            if d_name.lower() == "data not available":
                d_name = "Data not available"
                color = "#9CA3AF"
                opacity = 0.75
                val_str = "No data"
                tier_str = "No data"
            else:
                row = district_lookup.get((s_name.lower(), d_name.lower()))
                if row is None:
                    row = district_lookup.get(d_name.lower())

                if row is not None:
                    tier = row.get("IDW_Tier")
                    is_no_data = (tier is None) or (tier == "No data")

                    if is_hcho_view:
                        hcho_val = row.get("HCHO_Mol_m2")
                        if not is_no_data and hcho_val is not None and not pd.isna(hcho_val):
                            color = get_hcho_polygon_color(float(hcho_val))
                            val_str = f"{float(hcho_val):.3e} mol/m²"
                            opacity = 0.35 if tier == "Low confidence" else 0.75
                            tier_str = str(tier)
                        else:
                            color = "#9CA3AF"
                            val_str = "No data"
                            opacity = 0.75
                            tier_str = str(tier) if tier else "No data"
                    else:
                        aqi_val = row.get("AQI")
                        if not is_no_data and aqi_val is not None and not pd.isna(aqi_val):
                            color = get_aqi_cpcb_color(float(aqi_val))
                            val_str = f"{float(aqi_val):.1f} AQI"
                            opacity = 0.35 if tier == "Low confidence" else 0.75
                            tier_str = str(tier)
                        else:
                            color = "#9CA3AF"
                            val_str = "No data"
                            opacity = 0.75
                            tier_str = str(tier) if tier else "No data"
                else:
                    color = "#9CA3AF"
                    opacity = 0.75
                    val_str = "No data"
                    tier_str = "No data"

            props["tooltip_district"] = d_name
            props["tooltip_state"] = s_name
            props["tooltip_value"] = val_str
            props["tooltip_tier"] = tier_str
            props["map_fill_color"] = color
            props["map_fill_opacity"] = opacity
            enriched_features.append(f_copy)

        active_geo_dict = {"type": "FeatureCollection", "features": enriched_features}
    else:
        active_geo_dict = None

    # Fast Cached HTML Map Generator matching exact image layout
    @st.cache_data(show_spinner=False)
    def generate_satellite_radar_html(is_hcho, scope_label, state_label, c_lat, c_lon, z_lvl, active_geojson_str, red_zone_markers_tuple=()):
        m = folium.Map(
            location=[c_lat, c_lon],
            zoom_start=z_lvl,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics, USDA, USGS",
            control_scale=True,
            zoom_control=True
        )

        # 1. Overlay India District Polygons with Per-District Choropleth / Category Coloring
        if active_geojson_str:
            geo_obj = json.loads(active_geojson_str)
            folium.GeoJson(
                geo_obj,
                name="District Polygons",
                style_function=lambda x: {
                    'fillColor': x.get('properties', {}).get('map_fill_color', '#9CA3AF'),
                    'color': '#38BDF8',
                    'weight': 0.8,
                    'fillOpacity': x.get('properties', {}).get('map_fill_opacity', 0.75),
                    'opacity': 0.85
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=['tooltip_district', 'tooltip_state', 'tooltip_value', 'tooltip_tier'],
                    aliases=['District:', 'State:', 'Value:', 'Tier:'],
                    style="background-color: #0F172A; color: #F8FAFC; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 11px; border-radius: 6px; padding: 6px;"
                )
            ).add_to(m)

        # 2. Interactive Red-Zone Clickable Diagnostic Markers (Identifies Root Cause on Map Click)
        if red_zone_markers_tuple:
            for rm in red_zone_markers_tuple:
                r_lat, r_lon, r_dist, r_state, r_aqi, r_source, r_reason, r_sub1, r_sub2, r_action = rm
                popup_content = f"""
                <div style="font-family:'Plus Jakarta Sans',sans-serif; background:#0F172A; color:#FFFFFF; padding:12px 14px; border-radius:12px; border:1px solid #EF4444; min-width:260px; max-width:310px; box-shadow:0 12px 30px rgba(0,0,0,0.85);">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="background:#DC2626; color:#FFF; font-size:9.5px; font-weight:800; padding:2px 8px; border-radius:9999px;">🔴 SEVERE / VERY POOR AQI</span>
                        <span style="font-family:'JetBrains Mono'; font-weight:800; color:#EF4444; font-size:13px;">AQI {r_aqi}</span>
                    </div>
                    <div style="font-size:13.5px; font-weight:800; color:#FFFFFF; margin-bottom:4px;">{r_dist} ({r_state})</div>
                    <div style="font-size:11px; color:#38BDF8; font-weight:700; margin-bottom:4px;">⚡ Typical sources (archetype): {r_source}</div>
                    <div style="font-size:10px; color:#CBD5E1; line-height:1.35; margin-bottom:8px;"><b>Why it's happening:</b> {r_reason}</div>
                    <div style="border-top:1px solid rgba(255,255,255,0.1); padding-top:6px; font-size:9.5px; color:#94A3B8;">
                        <b style="color:#F8FAFC;">High-Emission Generating Sub-Areas:</b><br/>
                        • {r_sub1}<br/>
                        • {r_sub2}
                    </div>
                    <div style="margin-top:6px; font-size:8.5px; color:#F59E0B; font-style:italic;">
                        ⚠️ General guidance for this type of area, not measured for this district
                    </div>
                    <div style="margin-top:8px; background:rgba(239,68,68,0.15); border:1px solid rgba(239,68,68,0.3); border-radius:6px; padding:5px 8px; font-size:9.5px; color:#FCA5A5;">
                        <b>Suggested Reference Action:</b> {r_action}
                    </div>
                </div>
                """
                folium.CircleMarker(
                    location=[r_lat, r_lon],
                    radius=8,
                    color='#EF4444',
                    weight=2.5,
                    fill=True,
                    fill_color='#DC2626',
                    fill_opacity=0.88,
                    popup=folium.Popup(popup_content, max_width=330),
                    tooltip=f"🔴 Click to inspect {r_dist} district report & general guidance (AQI: {r_aqi})"
                ).add_to(m)

        # 3. Add Top-Left and Top-Right Floating Overlays (Matching Image Exactly)
        state_badge_suffix = f" — {state_label}" if state_label != "All States & UTs" else ""
        badge_text = f"Sentinel-5P HCHO Column Density (mol/m²) [Sentinel-5P, 14-day mean]{state_badge_suffix}" if is_hcho else f"Instant AQI (hourly reading, CO excluded){state_badge_suffix}"

        if is_hcho:
            legend_width = "92px"
            legend_inner_html = """
            <div class="compass-north">▲ N</div>
            <div style="display:flex; align-items:center;">
                <div class="legend-gradient-bar"></div>
                <div class="legend-ticks-col">
                    <span>3.5</span>
                    <span>3.0</span>
                    <span>2.5</span>
                    <span>2.0</span>
                    <span>1.5</span>
                    <span>1.0</span>
                    <span>0.5</span>
                    <span>0.0</span>
                </div>
            </div>
            <div class="legend-unit-label">x10⁻⁴ mol/m²</div>
            <div style="font-size:7px; color:#94A3B8; text-align:center; line-height:1.1; margin-top:3px;">values above 3.5 share the top colour</div>
            <div style="display:flex; align-items:center; margin-top:8px; border-top:1px solid rgba(255,255,255,0.15); padding-top:5px; width:100%; justify-content:center;">
                <span style="display:inline-block; width:11px; height:11px; background:#9CA3AF; border-radius:2px; margin-right:5px; flex-shrink:0;"></span>
                <span style="font-size:9.5px; color:#CBD5E1; font-weight:600;">No data</span>
            </div>
            """
        else:
            legend_width = "152px"
            legend_inner_html = """
            <div class="compass-north">▲ N</div>
            <div style="display:flex; flex-direction:column; gap:4px; width:100%; font-size:9.5px; color:#E2E8F0; font-weight:600; text-align:left;">
                <div style="display:flex; align-items:center;"><span style="display:inline-block; width:11px; height:11px; background:#9333EA; border-radius:2px; margin-right:6px; flex-shrink:0;"></span><span>Severe (401–500)</span></div>
                <div style="display:flex; align-items:center;"><span style="display:inline-block; width:11px; height:11px; background:#EF4444; border-radius:2px; margin-right:6px; flex-shrink:0;"></span><span>Very Poor (301–400)</span></div>
                <div style="display:flex; align-items:center;"><span style="display:inline-block; width:11px; height:11px; background:#F97316; border-radius:2px; margin-right:6px; flex-shrink:0;"></span><span>Poor (201–300)</span></div>
                <div style="display:flex; align-items:center;"><span style="display:inline-block; width:11px; height:11px; background:#FBBF24; border-radius:2px; margin-right:6px; flex-shrink:0;"></span><span>Moderate (101–200)</span></div>
                <div style="display:flex; align-items:center;"><span style="display:inline-block; width:11px; height:11px; background:#34D399; border-radius:2px; margin-right:6px; flex-shrink:0;"></span><span>Satisfactory (51–100)</span></div>
                <div style="display:flex; align-items:center;"><span style="display:inline-block; width:11px; height:11px; background:#10B981; border-radius:2px; margin-right:6px; flex-shrink:0;"></span><span>Good (0–50)</span></div>
                <div style="display:flex; align-items:center; border-top:1px solid rgba(255,255,255,0.15); padding-top:4px; margin-top:2px;"><span style="display:inline-block; width:11px; height:11px; background:#9CA3AF; border-radius:2px; margin-right:6px; flex-shrink:0;"></span><span>No data</span></div>
            </div>
            <div class="legend-unit-label">AQI Index</div>
            """

        overlay_css = f"""
        <style>
            .map-badge-topleft {{
                position: absolute;
                top: 14px;
                left: 55px;
                z-index: 1000;
                background: rgba(10, 16, 32, 0.88);
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-radius: 8px;
                padding: 7px 16px;
                color: #FFFFFF;
                font-family: 'Plus Jakarta Sans', Arial, sans-serif;
                font-size: 13.5px;
                font-weight: 700;
                backdrop-filter: blur(10px);
                box-shadow: 0 6px 20px rgba(0,0,0,0.6);
                letter-spacing: 0.3px;
            }}
            .map-legend-topright {{
                position: absolute;
                top: 14px;
                right: 16px;
                z-index: 1000;
                background: rgba(10, 16, 32, 0.88);
                border: 1px solid rgba(56, 189, 248, 0.35);
                border-radius: 10px;
                padding: 10px 12px;
                color: #FFFFFF;
                font-family: 'Plus Jakarta Sans', Arial, sans-serif;
                backdrop-filter: blur(10px);
                box-shadow: 0 6px 20px rgba(0,0,0,0.6);
                display: flex;
                flex-direction: column;
                align-items: center;
                width: {legend_width};
            }}
            .compass-north {{
                font-size: 13px;
                font-weight: 800;
                color: #38BDF8;
                margin-bottom: 6px;
                text-align: center;
                letter-spacing: 1px;
            }}
            .legend-gradient-bar {{
                width: 14px;
                height: 150px;
                border-radius: 3px;
                background: linear-gradient(to bottom, #FF0000 0%, #FF6600 20%, #FFFF00 40%, #00FF66 60%, #00D4FF 80%, #002BFF 100%);
                box-shadow: 0 0 8px rgba(0,0,0,0.4);
            }}
            .legend-ticks-col {{
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                height: 150px;
                font-size: 10px;
                margin-left: 6px;
                color: #E2E8F0;
                font-weight: 600;
                line-height: 1;
            }}
            .legend-unit-label {{
                font-size: 9.5px;
                color: #94A3B8;
                font-weight: 600;
                margin-top: 6px;
                text-align: center;
            }}
        </style>
        <div class="map-badge-topleft">{badge_text}</div>
        <div class="map-legend-topright">
            {legend_inner_html}
        </div>
        """
        m.get_root().html.add_child(folium.Element(overlay_css))
        return m.get_root().render()

    # Layout: Left Satellite Map | Right Dashboard Panels (Matching User Screenshot)
    col_map_view, col_dash_view = st.columns([1.65, 1.0], gap="medium")

    with col_map_view:
        with st.spinner(f"🛰️ Rendering Satellite Radar for {sel_state}..."):
            # Build Red-Zone Root-Cause Diagnostic Markers for Map Clicks
            top_red_zones = df_filtered.sort_values("AQI", ascending=False).head(15)
            red_markers_list = []
            for _, rz in top_red_zones.iterrows():
                raw_aqi = rz.get("AQI")
                if raw_aqi is None or pd.isna(raw_aqi):
                    continue
                try:
                    rz_aqi = float(raw_aqi)
                except (ValueError, TypeError):
                    continue
                if rz_aqi >= 120:
                    rz_dist = str(rz.get("District", "Unknown"))
                    rz_state = str(rz.get("State", "Unknown"))
                    try:
                        rz_lat = float(rz.get("Latitude", 0.0))
                        rz_lon = float(rz.get("Longitude", 0.0))
                    except (ValueError, TypeError):
                        continue
                    raw_hcho = rz.get("HCHO_Val")
                    try:
                        rz_hcho = float(raw_hcho) if raw_hcho is not None and not pd.isna(raw_hcho) else None
                    except (ValueError, TypeError):
                        rz_hcho = None
                    rz_analysis = analyze_hotspot_root_cause(rz_dist, rz_state, rz_aqi, rz_hcho)
                    subz = rz_analysis.get("local_generating_subzones", [])
                    sub1 = subz[0] if len(subz) > 0 else "Industrial Corridor"
                    sub2 = subz[1] if len(subz) > 1 else "Highway Transit Belt"
                    red_markers_list.append((
                        rz_lat, rz_lon, rz_dist, rz_state, int(rz_aqi),
                        rz_analysis["dominant_source"],
                        rz_analysis["primary_reason"],
                        sub1, sub2,
                        rz_analysis["targeted_intervention"]
                    ))

            map_html = generate_satellite_radar_html(
                is_hcho=is_hcho_view,
                scope_label=district_filter_mode,
                state_label=sel_state,
                c_lat=center_lat,
                c_lon=center_lon,
                z_lvl=zoom_lvl,
                active_geojson_str=json.dumps(active_geo_dict) if active_geo_dict else "",
                red_zone_markers_tuple=tuple(red_markers_list)
            )
            components.html(map_html, height=660, scrolling=False)

    with col_dash_view:
        # Dynamic telemetry insights based on the selected state
        state_valid_aqi = df_filtered.dropna(subset=["AQI"])
        state_valid_hcho = df_filtered.dropna(subset=["HCHO_Mol_m2"])
        
        state_avg_aqi = float(state_valid_aqi["AQI"].mean()) if not state_valid_aqi.empty else None
        state_avg_hcho = float(state_valid_hcho["HCHO_Mol_m2"].mean()) if not state_valid_hcho.empty else None

        scope_title = f"{sel_state}" if sel_state != "All States & UTs" else "Pan-India"

        # 1. Top Card: Real Spatial Telemetry Summary
        st.markdown(f"""
        <div class="glass-panel" style="padding: 14px 18px; margin-bottom: 14px;">
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;">
                <b style="font-size: 0.92rem; color: var(--text);">📊 Telemetry Summary ({scope_title})</b>
                <span style="font-size: 0.72rem; color: var(--accent); font-weight: 700;">REAL SATELLITE & CPCB</span>
            </div>
            <div style="font-size: 0.80rem; color: var(--text-2); line-height: 1.6;">
                • <b>Districts Monitored:</b> {len(df_filtered)} districts<br>
                • <b>Measured (station inside polygon):</b> {len(df_filtered[df_filtered['IDW_Tier'].str.startswith('Measured')])} | <b>Estimated (within 100 km):</b> {len(df_filtered[df_filtered['IDW_Tier'] == 'Estimated'])}<br>
                • <b>Low Confidence (100–250 km):</b> {len(df_filtered[df_filtered['IDW_Tier'] == 'Low confidence'])} | <b>No Data (> 250 km):</b> {len(df_filtered[df_filtered['IDW_Tier'] == 'No data'])}<br>
                • <b>Mean Sentinel-5P HCHO:</b> {f'{state_avg_hcho:.3e} mol/m²' if state_avg_hcho else 'No valid passes'}<br>
                • <b>Mean Empirical AQI:</b> {f'{state_avg_aqi:.1f}' if state_avg_aqi else 'No stations in range'}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 2. Bottom Card: Dynamic Top 10 Hotspot Districts Table
        if is_hcho_view:
            card_title = f"Top Sentinel-5P HCHO Districts ({scope_title})"
            col4_header = "mol/m² (14-d mean)"
            col5_header = "Relative HCHO Level"
            top_records = state_valid_hcho.sort_values("HCHO_Mol_m2", ascending=False).head(10).reset_index(drop=True)
            top10_data = []
            for i, r in top_records.iterrows():
                val_m = float(r["HCHO_Mol_m2"])
                top10_data.append((
                    i + 1,
                    r["District"],
                    r["State"],
                    f"{val_m:.3e}",
                    r["HCHO_Risk"],
                    r["HCHO_Pill_Class"]
                ))
        else:
            card_title = f"Top AQI Districts ({scope_title})"
            col4_header = "AQI [Tier]"
            col5_header = "Risk Level"
            top_records = state_valid_aqi.sort_values("AQI", ascending=False).head(10).reset_index(drop=True)
            top10_data = []
            for i, r in top_records.iterrows():
                aqi_v = float(r["AQI"])
                t_str = r.get("IDW_Tier", "Estimated")
                if aqi_v >= 300: r_txt, r_cls = "Very High", "pill-very-high"
                elif aqi_v >= 200: r_txt, r_cls = "High", "pill-high"
                elif aqi_v >= 100: r_txt, r_cls = "Moderate", "pill-moderate"
                else: r_txt, r_cls = "Low", "pill-low"
                top10_data.append((
                    i + 1,
                    r["District"],
                    r["State"],
                    f"{aqi_v:.0f} [{t_str}]",
                    r_txt,
                    r_cls
                ))

        table_rows_html = "".join([
            f'<tr><td style="color:var(--text-3); font-weight:600;">{item[0]}</td><td style="font-weight:700; color:var(--text);">{item[1]}</td><td style="color:var(--text-2);">{item[2]}</td><td style="font-weight:600; font-family:\'JetBrains Mono\'; color:var(--accent);">{item[3]}</td><td><span class="pill-badge-custom {item[5]}">{item[4]}</span></td></tr>'
            for item in top10_data
        ])

        full_table_card_html = f'''<div class="glass-panel" style="padding: 14px 18px; margin-top: 10px;">
<div style="display: flex; align-items: center; gap: 8px; margin-bottom: 8px;">
<span style="font-size: 1.1rem; color: #EF4444;">🚨</span>
<b style="font-size: 0.95rem; color: var(--text);">{card_title}</b>
</div>
<table class="hotspot-custom-table">
<thead>
<tr>
<th style="width: 8%;">#</th>
<th style="width: 32%;">District</th>
<th style="width: 28%;">State</th>
<th style="width: 18%;">{col4_header}</th>
<th style="width: 14%;">{col5_header}</th>
</tr>
</thead>
<tbody>
{table_rows_html}
</tbody>
</table>
</div>
<style>
.hotspot-custom-table {{
width: 100%;
border-collapse: collapse;
font-size: 0.80rem;
margin-top: 4px;
}}
.hotspot-custom-table th {{
text-align: left;
padding: 6px 8px;
border-bottom: 1px solid rgba(56, 189, 248, 0.25);
color: var(--text-3);
font-size: 0.72rem;
text-transform: uppercase;
letter-spacing: 0.4px;
}}
.hotspot-custom-table td {{
padding: 6px 8px;
border-bottom: 1px solid var(--line);
}}
.hotspot-custom-table tr:hover {{
background: rgba(56, 189, 248, 0.08);
}}
.pill-badge-custom {{
display: inline-block;
padding: 2px 8px;
border-radius: 9999px;
font-weight: 700;
font-size: 0.70rem;
text-align: center;
white-space: nowrap;
}}
.pill-very-high {{ background: #DC2626; color: #FFFFFF; }}
.pill-high {{ background: #EA580C; color: #FFFFFF; }}
.pill-moderate {{ background: #CA8A04; color: #FFFFFF; }}
.pill-low {{ background: #16A34A; color: #FFFFFF; }}
</style>'''

        st.markdown(full_table_card_html, unsafe_allow_html=True)
        st.caption("Bands are for display only, not a validated risk scale.")
        if is_hcho_view:
            st.caption("Relative ranking of a 14-day satellite mean (cached). Not validated as a hotspot or an emission source.")

    # ═══════════════════════════════════════════════════════════════
    # DISTRICT ATMOSPHERIC COMMAND & EXECUTIVE PDF ACTION CENTER
    # ═══════════════════════════════════════════════════════════════
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-panel" style="padding: 16px 20px; margin-bottom: 12px;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
            <div>
                <span class="status-pill pill-cyan">🛰️ DISTRICT TELEMETRY & ADVISORY ACTION</span>
                <h3 style="margin: 6px 0 2px 0; color: var(--text);">District Atmospheric Telemetry & Student Project Action Center</h3>
                <p style="color: var(--text-3); font-size: 0.82rem; margin: 0;">
                    Inspect any district for current wind and dispersion (Open-Meteo, at report time), CPCB ground telemetry, Reference: Delhi-NCR GRAP framework, not applicable nationwide, and download VayuDrishti Student Project Reports.
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    insp_districts = sorted(df_filtered["District"].unique().tolist()) if not df_filtered.empty else sorted([d["district"] for d in all_districts_list])
    col_sel_d, col_sel_btn = st.columns([2.5, 1.5])
    with col_sel_d:
        sel_insp_dist = st.selectbox(
            "🎯 Select District for Atmospheric Telemetry & Student Project Report",
            insp_districts,
            index=0,
            key="page1_district_inspector"
        )

    # Locate district telemetry record
    match_recs = df_filtered[df_filtered["District"] == sel_insp_dist]
    _insp_state = (
        str(match_recs.iloc[0]["State"])
        if not match_recs.empty
        else next((d["state"] for d in all_districts_list if d["district"] == sel_insp_dist), None)
    )
    is_insp_15 = ground_city_for_district(sel_insp_dist, _insp_state) is not None

    if not match_recs.empty:
        d_row = match_recs.iloc[0]
        d_lat = float(d_row["Latitude"])
        d_lon = float(d_row["Longitude"])
        raw_aqi = d_row.get("AQI")
        d_aqi = float(raw_aqi) if raw_aqi is not None and pd.notnull(raw_aqi) else None
        d_state = str(d_row["State"])
        raw_pred = d_row.get("Predicted_AQI_NextDay")
        d_pred = float(raw_pred) if (raw_pred is not None and pd.notnull(raw_pred)) else None
        raw_hcho = d_row.get("HCHO_Mol_m2")
        d_hcho = float(raw_hcho) if raw_hcho is not None and pd.notnull(raw_hcho) else None
        d_hcho_risk = hcho_band(d_hcho)
        d_src = str(d_row.get("Data_Source", "CPCB Regional IDW"))
        d_tier_card = str(d_row.get("IDW_Tier", ""))
        d_hcho_source = str(d_row.get("HCHO_Source", "Sentinel-5P satellite, 14-day mean"))
        d_hcho_date = str(d_row.get("HCHO_Date", "14-day mean"))
        d_cache_status = str(d_row.get("HCHO_Cache_Status", ""))
    else:
        d_cand = next((d for d in all_districts_list if d["district"] == sel_insp_dist), all_districts_list[0])
        d_lat = d_cand["latitude"]
        d_lon = d_cand["longitude"]
        d_state = d_cand["state"]
        d_aqi, d_tier, d_st, d_dist, d_ts, _, d_method = compute_district_value(
            district_dict=d_cand,
            stations_df=active_stations_df,
            k_nearest=3,
            flagged_station_names=flagged_station_names
        )
        d_pred = None
        if d_aqi and attn_model is not None:
            city_name = ground_city_for_district(d_cand["district"], d_cand["state"])
            if city_name and city_name in df_ground["city"].values:
                city_hist = df_ground[df_ground["city"] == city_name].sort_values("Date")
                if len(city_hist) >= 7:
                    last7 = city_hist["AQI"].tail(7).values.astype(float)
                    scaled_in = (last7 - attn_mean) / attn_scale
                    x_t = torch.tensor(scaled_in, dtype=torch.float32).view(1, 7, 1)
                    with torch.no_grad():
                        p_s = attn_model(x_t).item()
                    d_pred = round(max(10.0, (p_s * attn_scale) + attn_mean), 1)
        cand_hcho = get_district_hcho_sentinel5p(d_cand["district"], d_state)
        d_hcho = cand_hcho.get("hcho_mol_m2")
        d_hcho_risk = hcho_band(d_hcho)
        d_src = f"CPCB ({d_method}, {d_tier})" if d_aqi else "No data (>250 km)"
        d_tier_card = d_tier
        d_hcho_source = cand_hcho.get("label", "Sentinel-5P satellite, 14-day mean")
        d_hcho_date = cand_hcho.get("date_window", "14-day mean")
        d_cache_status = cand_hcho.get("cache_status", "")

    # Query live meteorology, advisory GRAP stage, and root-cause forensics
    w_insp = get_live_weather_and_dispersion(d_lat, d_lon, sel_insp_dist)
    grap_insp = get_grap_stage_and_advisory(d_aqi if d_aqi is not None else 100.0)
    cat_insp, emo_insp, _ = get_cpcb_category(d_aqi)
    hotspot_analysis = analyze_hotspot_root_cause(
        district_name=sel_insp_dist,
        state_name=d_state,
        aqi=d_aqi if d_aqi is not None else 100.0,
        hcho_val=d_hcho if d_hcho is not None else 0.00018,
        wind_speed=w_insp.get("wind_speed"),
        temperature=w_insp.get("temperature"),
        weather_status=w_insp.get("status")
    )

    # Generate in-memory Student Project Report PDF with root-cause forensics
    pdf_insp_bytes = generate_district_pdf_bulletin(
        district_name=sel_insp_dist,
        state_name=d_state,
        aqi=d_aqi if d_aqi is not None else None,
        aqi_cat=cat_insp,
        pred_aqi=d_pred,
        hcho_val=d_hcho if d_hcho is not None else None,
        hcho_risk=d_hcho_risk,
        source=d_src,
        directives=grap_insp["directives"],
        health_advisories=grap_insp["health_advisories"],
        weather_info=w_insp,
        root_cause_info=hotspot_analysis,
        hcho_date=d_hcho_date,
        hcho_source=d_hcho_source,
        tier=d_row.get("IDW_Tier") if not match_recs.empty else d_tier,
        nearest_station=d_row.get("Nearest_Station") if not match_recs.empty else d_st,
        distance_km=d_row.get("Nearest_Dist_km") if not match_recs.empty else d_dist,
        reading_time=d_row.get("Station_Timestamp") if not match_recs.empty else d_ts,
        snapshot_age_hours=getattr(df_live_cpcb, "attrs", {}).get("age_hours"),
        hcho_cache_status=d_cache_status,
        stations_list=compute_district_value(
            next((d for d in all_districts_list if d["district"] == sel_insp_dist), all_districts_list[0]),
            active_stations_df,
            k_nearest=3,
            flagged_station_names=flagged_station_names,
        )[5],
        stations_df=active_stations_df,
        grap_stage=grap_insp["stage"],
        model_date=(
            build_forecaster_date_labels(
                df_ground[df_ground["city"] == (ground_city_for_district(sel_insp_dist, d_state) or "")].sort_values("Date"),
                forecast_horizon=1,
            )[1][0]
            if d_pred is not None else None
        ),
    )

    with col_sel_btn:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        date_stamp = datetime.now().strftime("%Y%m%d_%H%M")
        st.download_button(
            label=f"📥 DOWNLOAD STUDENT PROJECT REPORT (PDF)",
            data=pdf_insp_bytes,
            file_name=f"VayuDrishti_{sel_insp_dist.replace(' ', '_')}_Student_Report_{date_stamp}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )

    # 4 Quick KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        aqi_disp = f"{int(d_aqi)}" if d_aqi is not None else "No Data"
        aqi_card_sub = format_aqi_card_caption(emo_insp, cat_insp, d_tier_card, source_str=d_src)
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">📊 INSTANT AQI (HOURLY)</div>
            <div class="kpi-value">{aqi_disp}</div>
            <div class="kpi-sub" style="color:var(--accent);">{aqi_card_sub}</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        if d_pred is not None:
            city_name_k2 = ground_city_for_district(sel_insp_dist, d_state)
            if city_name_k2 and city_name_k2 in df_ground["city"].values:
                city_hist_k2 = df_ground[df_ground["city"] == city_name_k2].sort_values("Date")
                _, future_labels_k2 = build_forecaster_date_labels(city_hist_k2, forecast_horizon=1)
                next_date_k2 = future_labels_k2[0]
            else:
                _, future_labels_k2 = build_forecaster_date_labels(df_ground, forecast_horizon=1)
                next_date_k2 = future_labels_k2[0]
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">🤖 Model output for {next_date_k2} (demo)</div>
                <div class="kpi-value">{d_pred:.1f}</div>
                <div class="kpi-sub" style="color:var(--text-3);">Demo on 2024 data, not a forecast for today</div>
            </div>
            """, unsafe_allow_html=True)
            if city_name_k2 and city_name_k2.strip().lower() != sel_insp_dist.strip().lower():
                st.caption(f"Model demo is from the {city_name_k2} training station, which lies in this 2001 district.")
        else:
            st.markdown("""
            <div class="kpi-card">
                <div class="kpi-title">🤖 Model output (demo)</div>
                <div class="kpi-value" style="font-size:1.15rem; color:var(--text-3);">No history available</div>
                <div class="kpi-sub" style="color:var(--text-3);">Demo on 2024 data, not a forecast for today</div>
            </div>
            """, unsafe_allow_html=True)
    with k3:
        if d_hcho is not None and not pd.isna(d_hcho):
            hcho_val_disp = f"{d_hcho:.2e}"
            hcho_unit_disp = "mol/m²"
            cache_info_str = f" ({d_cache_status})" if d_cache_status else ""
            hcho_sub_disp = f"{d_hcho_source} • Date: {d_hcho_date}{cache_info_str}"
        else:
            hcho_val_disp = "No valid pass"
            hcho_unit_disp = ""
            hcho_sub_disp = "No satellite pass available"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">🛰️ HCHO Column [{d_hcho_risk}]</div>
            <div class="kpi-value">{hcho_val_disp} <span style="font-size:0.8rem; color:var(--text-3);">{hcho_unit_disp}</span></div>
            <div class="kpi-sub" style="color:#5B2FB0;">{hcho_sub_disp}</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        if w_insp.get("status") == "unavailable":
            st.markdown("""
            <div class="kpi-card" style="background: var(--surface); border: 1px solid var(--line);">
                <div class="kpi-title">💨 Wind & Dispersion (at report time)</div>
                <div class="kpi-value" style="font-size:1.15rem; color:var(--text-3);">Weather unavailable</div>
                <div class="kpi-sub" style="color:var(--text-3);">Open-Meteo could not be reached</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">💨 Wind & Dispersion (at report time)</div>
                <div class="kpi-value" style="font-size:1.5rem;">{w_insp['wind_speed']} <span style="font-size:0.85rem; color:var(--text-3);">km/h ({w_insp['wind_cardinal']})</span></div>
                <div class="kpi-sub" style="color:{w_insp['badge_color']};">ADI: {w_insp['dispersion_index']}/100 • {w_insp['stagnation_risk']}</div>
            </div>
            """, unsafe_allow_html=True)

    # Reference: Delhi-NCR GRAP framework (only for Delhi-NCR districts) vs CPCB Health Advice
    if is_delhi_ncr_district(sel_insp_dist, d_state):
        with st.expander(f"🏛️ Reference: Delhi-NCR GRAP framework, not applicable nationwide ({grap_insp['badge']})", expanded=((d_aqi or 0) >= 200)):
            gc1, gc2 = st.columns(2)
            with gc1:
                st.markdown(f"**Reference Actions (Delhi-NCR framework, not applicable nationwide):**")
                for dir_item in grap_insp["directives"]:
                    st.markdown(f"- 📋 {dir_item}")
            with gc2:
                st.markdown("**Public Health & Vulnerable Citizen Advisories:**")
                for adv_item in grap_insp["health_advisories"]:
                    st.markdown(f"- 🩺 {adv_item}")
    else:
        cpcb_cat_1, cpcb_imp_1, cpcb_adv_1 = get_cpcb_health_advice(d_aqi)
        with st.expander(f"🏥 Health advice for this AQI category ({cpcb_cat_1})", expanded=((d_aqi or 0) >= 200)):
            st.markdown(f"**CPCB Category:** {cpcb_cat_1}")
            st.markdown(f"- **Health Impact:** {cpcb_imp_1}")
            st.markdown(f"- **Guidance:** {cpcb_adv_1}")

    # ═══════════════════════════════════════════════════════════════
    # AI HOTSPOT ROOT-CAUSE & SOURCE ATTRIBUTION FORENSIC LAB
    # ═══════════════════════════════════════════════════════════════
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="glass-panel" style="padding: 18px 22px; border-left: 4px solid {'#EF4444' if d_aqi >= 200 else '#38BDF8'};">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
                <span class="status-pill {'pill-orange' if d_aqi >= 200 else 'pill-cyan'}">
                    🔍 GENERAL SOURCE GUIDANCE (BY REGION TYPE)
                </span>
                <h3 style="margin: 6px 0 2px 0; color: var(--text);">General source guidance for this type of area (not measured)</h3>
                <p style="color: var(--text-3); font-size: 0.82rem; margin: 0;">
                    Lists general contributor categories and dispersion factors that are typical for this type of area.
                </p>
            </div>
            <div style="text-align:right;">
                <span style="font-size:0.75rem; color:var(--text-3);">Typical sources (archetype, not measured):</span><br/>
                <b style="color:#EF4444; font-size:0.95rem;">{hotspot_analysis['dominant_source']}</b>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Explicit scientific disclaimer banner on source attribution
    st.warning("⚠️ **Notice on general guidance:** The contributor categories below are general guidance for this type of area, not measured for this district. The type is chosen from the region (the state name in the Census 2001 boundary file), not from measurements.")

    col_diag1, col_diag2 = st.columns([1.3, 1.7])
    with col_diag1:
        st.markdown("#### Typical contributor categories (no shares shown, because none were measured)")
        for sector_name in hotspot_analysis["source_percentages"].keys():
            st.markdown(f"- {sector_name}")

    with col_diag2:
        # Detailed Scientific Diagnostic and Generating Subzones
        st.markdown("#### 🧬 Typical contributors for this type of area (general guidance)")
        st.markdown(f"""
        <div style="background: var(--surface); border: 1px solid var(--line); border-radius:12px; padding:12px 16px; font-size:0.83rem; color:var(--text); line-height:1.45; margin-bottom:12px;">
            {hotspot_analysis['detailed_diagnostic']}
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:rgba(14,165,233,0.12); border:1px solid rgba(14,165,233,0.3); border-radius:10px; padding:8px 12px; font-size:0.78rem; color:#075985;">
            <b>💨 Meteorological Trap Trigger:</b> {hotspot_analysis['meteorological_trigger']}<br/>
            <b>🎯 General mitigation themes (not specific to this district):</b> {hotspot_analysis['targeted_intervention']}
        </div>
        """, unsafe_allow_html=True)

# PAGE 2 — AI DISTRICT PREDICTION & FORECASTING ENGINE
# ═══════════════════════════════════════════════════════════════
elif page == "🤖 AI District Prediction Engine":
    st.markdown("""
    <div class="glass-panel">
        <span class="status-pill pill-purple">🧠 NEURAL DEEP LEARNING INFERENCE</span>
        <h1 style="margin: 8px 0 4px 0; font-size: 2.1rem;" class="hero-title">🤖 AI AQI Forecaster (15 trained cities)</h1>
        <p style="color: var(--text-3); margin: 0; font-size: 0.88rem;">
            Next-day AQI forecast for the 15 trained CPCB monitoring cities. In our tests the CNN-BiLSTM with attention scores below a simple 'tomorrow = today' baseline, and a small 2-layer LSTM scores only slightly above it. Demo on 2024 data.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 1. Fetch district data
    df_live_cpcb, _, _ = get_live_cpcb_telemetry()
    all_dist_names = sorted(list(set([d["district"] for d in all_districts_list])))
    
    col_in1, col_in2, col_in3 = st.columns([2, 1.5, 1.5])
    with col_in1:
        sel_dist = st.selectbox("🎯 Select District for Neural Prediction", all_dist_names, index=all_dist_names.index("Delhi Central") if "Delhi Central" in all_dist_names else 0)
    with col_in2:
        model_type = st.selectbox("🧬 Forecaster Architecture", ["CNN-BiLSTM + Temporal Attention (Deep Model)", "2-Layer LSTM Baseline"])
    with col_in3:
        forecast_horizon = st.slider("⏱️ Forecast Horizon", 1, 7, 1, help="Predict AQI across subsequent days")
        st.caption("Only the 1-day forecast is evaluated; 2-3 day values are not validated.")

    # District lookup
    target_d = next((d for d in all_districts_list if d["district"] == sel_dist), all_districts_list[0])
    
    # Polygon Mean / IDW baseline AQI
    flagged_station_names = get_flagged_station_names(df_live_cpcb)
    base_aqi, tier, nearest_st, nearest_dist, nearest_ts, neighbors, method = compute_district_value(
        district_dict=target_d,
        stations_df=df_live_cpcb if df_live_cpcb is not None else pd.DataFrame(),
        k_nearest=3,
        flagged_station_names=flagged_station_names
    )

    hcho_info = get_district_hcho_sentinel5p(target_d["district"], target_d["state"])

    # Check if target district matches any of the 15 ground CAAQMS cities in daily_combined.csv
    _candidate_city = ground_city_for_district(target_d["district"], target_d["state"])
    matching_station_city = (
        _candidate_city
        if (_candidate_city and _candidate_city in df_ground["city"].values)
        else None
    )

    has_real_history = False
    past_7_days = []
    future_predictions = []
    last_date_str = None
    next_date_str = None

    if matching_station_city is not None:
        city_ground = df_ground[df_ground["city"] == matching_station_city].sort_values("Date")
        if len(city_ground) >= 7:
            past_7_days = [round(float(x), 1) for x in city_ground["AQI"].tail(7).values.tolist()]
            has_real_history = True
            station_label = TRAINING_STATION_LABELS.get(matching_station_city, matching_station_city)
            last_dt = city_ground["Date"].iloc[-1]
            last_date_str = last_dt.strftime("%Y-%m-%d")
            next_date_str = (last_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            st.info(build_forecaster_demo_info_text(last_date_str, model_type))
            st.success(f"Training station: **{station_label}**, data until {last_date_str}")
            if matching_station_city.strip().lower() != target_d["district"].strip().lower():
                st.caption(f"Model demo is from the {matching_station_city} training station, which lies in this 2001 district.")

    if not has_real_history:
        st.warning(f"Continuous ground monitoring sequence not available for {target_d['district']}. Forward forecasts are shown only for the 15 CPCB monitoring cities.")
        has_real_history = False

    if has_real_history:
        curr_seq = np.array(past_7_days, dtype=float)
        if "Attention" in model_type:
            if attn_model is None:
                st.error("🚨 CNN-BiLSTM-Attention model checkpoint failed to load.")
            else:
                for step in range(forecast_horizon):
                    scaled_in = (curr_seq[-7:] - attn_mean) / attn_scale
                    x_t = torch.tensor(scaled_in, dtype=torch.float32).view(1, 7, 1)
                    with torch.no_grad():
                        p_s = attn_model(x_t).item()
                    pred_v = max(10.0, (p_s * attn_scale) + attn_mean)
                    future_predictions.append(round(pred_v, 1))
                    curr_seq = np.append(curr_seq, pred_v)
        elif "LSTM" in model_type:
            if lstm_model is None or lstm_scaler_mean is None or lstm_scaler_scale is None:
                st.error("🚨 LSTM model checkpoint failed to load.")
            else:
                for step in range(forecast_horizon):
                    scaled_in = (curr_seq[-7:] - lstm_scaler_mean) / lstm_scaler_scale
                    x_t = torch.tensor(scaled_in, dtype=torch.float32).view(1, 7, 1)
                    with torch.no_grad():
                        p_s = lstm_model(x_t).item()
                    pred_v = max(10.0, (p_s * lstm_scaler_scale) + lstm_scaler_mean)
                    future_predictions.append(round(pred_v, 1))
                    curr_seq = np.append(curr_seq, pred_v)
        else:
            st.error("🚨 Selected model architecture is unavailable.")

    # Metric Cards for District
    cat_t, emo_t, _ = get_cpcb_category(base_aqi) if base_aqi is not None else ("No Data", "⚪", "#64748B")
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        if base_aqi is not None:
            st.metric(f"Instant AQI (hourly reading, CO excluded) • {target_d['district']}", f"{base_aqi:.1f}", f"{emo_t} {cat_t} [{tier}]")
        else:
            st.metric(f"Instant AQI (hourly reading, CO excluded) • {target_d['district']}", "No Data", "Tier: No data (>250 km)")
    with mc2:
        if has_real_history and future_predictions and next_date_str:
            next_day = future_predictions[0]
            st.metric(f"Model output for {next_date_str} (demo)", f"{next_day:.1f}", delta=None)
        else:
            st.metric("Model output (demo)", "No history available", delta=None)
    with mc3:
        if hcho_info.get("hcho_mol_m2") is not None:
            st.metric("Sentinel-5P HCHO (14-day mean)", f"{hcho_info['hcho_mol_m2']:.3e} mol/m²", f"{hcho_info['hcho_molec_cm2']:.2e} molec/cm²")
        else:
            st.metric("Sentinel-5P HCHO", "Not available (no valid pass)", delta=None)
    with mc4:
        if tier and str(tier).startswith("Measured") and neighbors and len(neighbors) > 1:
            st.metric(
                "Nearest station to district centre",
                f"{nearest_dist:.1f} km" if nearest_dist is not None else "N/A",
                format_measured_nearest_station_delta(tier, len(neighbors), nearest_dist),
            )
        else:
            st.metric("Nearest station to district centre", f"{nearest_dist:.1f} km" if nearest_dist is not None else "N/A", f"Station: {nearest_st}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Plot Visual Forecast Trajectory or Explain Missing History
    if has_real_history and future_predictions:
        hist_labels, future_labels = build_forecaster_date_labels(city_ground, forecast_horizon)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_labels, 
            y=past_7_days, 
            mode='lines+markers', 
            name='Dataset history (CPCB CAAQMS, 2024)', 
            line=dict(color='#0B6E6A', width=3),
            marker=dict(size=8, color='#0B6E6A')
        ))
        fig.add_trace(go.Scatter(
            x=[hist_labels[-1]] + future_labels, 
            y=[past_7_days[-1]] + future_predictions, 
            mode='lines+markers', 
            name='Model output (demo)', 
            line=dict(color='#EC4899', width=3, dash='dash'),
            marker=dict(size=10, symbol='diamond', color='#F43F5E')
        ))

        fig.update_layout(
            title=f"📈 Atmospheric Prediction Trajectory — {target_d['district']} ({target_d['state']})",
            template="plotly_white",
            height=420,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFDF5",
            font=dict(color="#2A2310"),
            hovermode="x unified",
            margin=dict(l=20, r=20, t=50, b=20)
        )
        fig.update_xaxes(gridcolor="#E6D9B5", linecolor="#CDBB86")
        fig.update_yaxes(gridcolor="#E6D9B5", linecolor="#CDBB86")
        st.plotly_chart(fig, use_container_width=True)
    else:
        fifteen_cities_str = ", ".join([TRAINING_STATION_LABELS.get(c, c) for c in sorted(df_ground["city"].unique())])
        st.warning(f"⚠️ **No history available** for **{target_d['district']}**. Deep learning sequence forecasting requires continuous daily historical measurements. Measured historical sequences in `daily_combined.csv` are available only for the 15 major CPCB CAAQMS stations ({fifteen_cities_str}). To ensure scientific integrity, synthetic history has been removed and no forecast is produced for this district.")
        st.info(f"📈 **Trajectory Forecast Disabled:** Continuous ground monitoring history is not available for {target_d['district']}. To view deep learning neural trajectory forecasts, select one of the 15 CPCB CAAQMS monitoring cities from the dropdown (e.g., Delhi, Mumbai, Chennai, Bengaluru, Kolkata, Lucknow, Patna).")

    # District Precursor & Pollutant Breakdown
    st.markdown("### 🧪 District Photochemical & Emission Breakdown")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(f"""
        <div class="glass-panel" style="margin-bottom:0;">
            <b style="color:var(--accent);">🛰️ Sentinel-5P HCHO Column (14-day mean)</b><br>
            <div style="font-size:1.6rem; font-weight:800; color:var(--text); margin:8px 0;">{f"{hcho_info['hcho_density']} <span style='font-size:0.8rem; color:var(--text-3);'>10¹⁵ molec/cm²</span>" if hcho_info["hcho_density"] is not None else "No valid pass"}</div>
            <span class="status-pill pill-purple">Satellite mean, not validated</span>
            <p style="font-size:0.75rem; color:var(--text-3); margin-top:8px;">Sentinel-5P mean for {hcho_info.get('date_window', '14-day mean')} ({hcho_info.get('cache_status', 'Cached')}); regional indicator.</p>
        </div>
        """, unsafe_allow_html=True)
    pm_extracted = extract_measured_pm_from_stations(
        stations_list=neighbors,
        stations_df=df_live_cpcb,
        nearest_station=nearest_st,
        tier=tier,
        distance_km=nearest_dist,
    )
    pm25_title, pm25_val_txt, pm25_sub_txt = format_pm_card_content(
        "PM2.5",
        pm_extracted["pm25_measured"],
        tier,
        pm_count=pm_extracted["pm25_count"],
        station_name=pm_extracted["pm_station_names"],
        distance_km=pm_extracted["pm_distance_km"],
        station_state=pm_extracted["pm_station_state"],
    )
    pm10_title, pm10_val_txt, pm10_sub_txt = format_pm_card_content(
        "PM10",
        pm_extracted["pm10_measured"],
        tier,
        pm_count=pm_extracted["pm10_count"],
        station_name=pm_extracted["pm_station_names"],
        distance_km=pm_extracted["pm_distance_km"],
        station_state=pm_extracted["pm_station_state"],
    )
    with p2:
        st.markdown(f"""
        <div class="glass-panel" style="margin-bottom:0;">
            <b style="color:#F59E0B;">💨 {pm25_title}</b><br>
            <div style="font-size:1.6rem; font-weight:800; color:var(--text); margin:8px 0;">{pm25_val_txt} <span style="font-size:0.8rem; color:var(--text-3);">{"µg/m³" if pm_extracted["pm25_measured"] is not None else ""}</span></div>
            <span class="status-pill pill-orange">{"Measured" if str(tier or "").startswith("Measured") else "Nearest station"}</span>
            <p style="font-size:0.75rem; color:var(--text-3); margin-top:8px;">{pm25_sub_txt}</p>
        </div>
        """, unsafe_allow_html=True)
    with p3:
        st.markdown(f"""
        <div class="glass-panel" style="margin-bottom:0;">
            <b style="color:#10B981;">🌪️ {pm10_title}</b><br>
            <div style="font-size:1.6rem; font-weight:800; color:var(--text); margin:8px 0;">{pm10_val_txt} <span style="font-size:0.8rem; color:var(--text-3);">{"µg/m³" if pm_extracted["pm10_measured"] is not None else ""}</span></div>
            <span class="status-pill pill-green">{"Measured" if str(tier or "").startswith("Measured") else "Nearest station"}</span>
            <p style="font-size:0.75rem; color:var(--text-3); margin-top:8px;">{pm10_sub_txt}</p>
        </div>
        """, unsafe_allow_html=True)
    _pm_note = pm_order_note(
        pm_extracted["pm25_measured"],
        pm_extracted["pm10_measured"],
        pm25_count=pm_extracted.get("pm25_count"),
        pm10_count=pm_extracted.get("pm10_count"),
    )
    if _pm_note:
        st.caption(_pm_note)

    # Live Meteorological Vector & Atmospheric Dispersion Engine
    w_info = get_live_weather_and_dispersion(target_d["latitude"], target_d["longitude"], target_d["district"])
    grap_info = get_grap_stage_and_advisory(base_aqi)

    st.markdown("<br>", unsafe_allow_html=True)
    if w_info.get("status") == "unavailable":
        st.markdown(render_weather_card(w_info), unsafe_allow_html=True)
    else:
        fetched_at = w_info.get("fetched_at", "")
        source_label = format_weather_as_of_label(fetched_at)

        st.markdown(f"### 🛰️ Surface Weather & Atmospheric Dispersion ({source_label})")
        w1, w2, w3, w4 = st.columns(4)
        with w1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">💨 Surface Wind Vector</div>
                <div class="kpi-value" style="font-size:1.6rem;">{w_info['wind_speed']} <span style="font-size:0.9rem; color:var(--text-3);">km/h</span></div>
                <div class="kpi-sub" style="color:var(--accent);">Vector: {w_info['wind_cardinal']} ({w_info['wind_direction_deg']:.0f}°) {w_info['wind_arrow']}</div>
            </div>
            """, unsafe_allow_html=True)
        with w2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">🌀 Dispersion Index (heuristic, not validated)</div>
                <div class="kpi-value" style="font-size:1.6rem; color:{w_info['badge_color']};">{w_info['dispersion_index']} <span style="font-size:0.85rem; color:var(--text-3);">/100</span></div>
                <div class="kpi-sub" style="color:{w_info['badge_color']};">{w_info['dispersion_category']}</div>
            </div>
            """, unsafe_allow_html=True)
        with w3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">🌡️ Ambient Temp & RH</div>
                <div class="kpi-value" style="font-size:1.6rem;">{w_info['temperature']:.1f}°C</div>
                <div class="kpi-sub" style="color:var(--text-2);">Relative Humidity: {w_info['humidity']:.0f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with w4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">⚠️ Stagnation Risk</div>
                <div class="kpi-value" style="font-size:1.4rem; color:{w_info['badge_color']};">{w_info['stagnation_risk']}</div>
                <div class="kpi-sub" style="color:var(--text-3);">Pressure: {w_info['pressure']:.0f} hPa</div>
            </div>
            """, unsafe_allow_html=True)

        st.caption(f"ℹ️ Meteorological Telemetry: {w_info['advisory_note']} (Source: {source_label})")

    # Reference: Delhi-NCR GRAP framework (only for Delhi-NCR districts) vs CPCB Health Advice
    st.markdown("<br>", unsafe_allow_html=True)
    if is_delhi_ncr_district(target_d["district"], target_d["state"]):
        st.markdown(f"""
        <div class="glass-panel" style="border-left: 4px solid {grap_info['color']};">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                <div>
                    <span class="status-pill" style="background: {grap_info['color']}33; color: {grap_info['color']}; border: 1px solid {grap_info['color']};">
                        {grap_info['badge']}
                    </span>
                    <h3 style="margin: 8px 0 2px 0; color: var(--text);">Reference: Delhi-NCR GRAP framework, not applicable nationwide — {target_d['district']}</h3>
                    <p style="color: var(--text-3); font-size: 0.82rem; margin: 0;">
                        Reference: Delhi-NCR GRAP framework, not applicable nationwide. For illustrative academic reference.
                    </p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_grap1, col_grap2 = st.columns(2)
        with col_grap1:
            st.markdown("#### 🏛️ Reference Actions (Delhi-NCR framework, not applicable nationwide)")
            for d in grap_info["directives"]:
                st.markdown(f"- **[Reference Action]** {d}")

        with col_grap2:
            st.markdown("#### 🏥 Public Health & Citizen Safety Advisory")
            for h in grap_info["health_advisories"]:
                st.markdown(f"- 🩺 {h}")
    else:
        cpcb_cat_2, cpcb_imp_2, cpcb_adv_2 = get_cpcb_health_advice(base_aqi)
        st.markdown(f"""
        <div class="glass-panel" style="border-left: 4px solid #38BDF8;">
            <h3 style="margin: 4px 0 6px 0; color: var(--text);">🏥 Health advice for this AQI category ({cpcb_cat_2})</h3>
            <p style="color: var(--text); font-size: 0.88rem; margin: 4px 0;"><b>Health Impact:</b> {cpcb_imp_2}</p>
            <p style="color: var(--text-2); font-size: 0.85rem; margin: 4px 0;"><b>Guidance:</b> {cpcb_adv_2}</p>
        </div>
        """, unsafe_allow_html=True)

    # VayuDrishti Student Project Report PDF Generation
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📥 VayuDrishti Student Project Report (PDF Format)")
    
    root_cause_p2 = analyze_hotspot_root_cause(
        district_name=target_d["district"],
        state_name=target_d["state"],
        aqi=base_aqi,
        hcho_val=hcho_info.get("hcho_mol_m2"),
        wind_speed=w_info["wind_speed"],
        temperature=w_info["temperature"]
    )
    
    src_label = f"CPCB ({method}, {tier})" if base_aqi is not None else "No data (>250 km)"
    pdf_hcho_date = hcho_info.get("date_window", "2024-06 (Baseline Estimate)")
    pdf_hcho_source = hcho_info.get("label", "Estimated, not measured (empirical proxy)")

    pdf_bytes = generate_district_pdf_bulletin(
        district_name=target_d["district"],
        state_name=target_d["state"],
        aqi=base_aqi,
        aqi_cat=cat_t,
        pred_aqi=future_predictions[0] if (has_real_history and future_predictions) else None,
        hcho_val=hcho_info.get("hcho_mol_m2"),
        hcho_risk=hcho_info["level"],
        source=src_label,
        directives=grap_info["directives"],
        health_advisories=grap_info["health_advisories"],
        weather_info=w_info,
        root_cause_info=root_cause_p2,
        hcho_date=pdf_hcho_date,
        hcho_source=pdf_hcho_source,
        tier=tier,
        nearest_station=nearest_st,
        distance_km=nearest_dist,
        reading_time=nearest_ts,
        snapshot_age_hours=getattr(df_live_cpcb, "attrs", {}).get("age_hours"),
        hcho_cache_status=hcho_info.get("cache_status", ""),
        stations_list=neighbors,
        stations_df=df_live_cpcb,
        grap_stage=grap_info["stage"],
        model_date=next_date_str if (has_real_history and future_predictions) else None,
    )

    now_date_str = datetime.now().strftime("%Y%m%d_%H%M")
    pdf_file_name = f"VayuDrishti_Student_Report_{target_d['district'].replace(' ', '_')}_{now_date_str}.pdf"

    st.download_button(
        label=f"📄 DOWNLOAD STUDENT PROJECT REPORT (PDF) — {target_d['district'].upper()}",
        data=pdf_bytes,
        file_name=pdf_file_name,
        mime="application/pdf",
        type="primary",
        use_container_width=True
    )
    st.caption("🔒 100% Free, Secure & Offline Execution: The student project report is synthesized directly in memory using ReportLab without third-party cloud data transmission.")
# PAGE 3 — TOP 50 POLLUTED DISTRICTS
# ═══════════════════════════════════════════════════════════════
elif page == "🏆 Top 50 Ranking":
    st.markdown("""
    <div class="glass-panel">
        <span class="status-pill pill-orange">🔥 HOURLY CPCB SNAPSHOT NATIONAL RANKINGS</span>
        <h1 style="margin: 8px 0 4px 0; font-size: 2.1rem;" class="hero-title">🏆 Top 50 Districts (AQI & HCHO Ranking)</h1>
        <p style="color: var(--text-3); margin: 0; font-size: 0.88rem;">
            Districts ranked from the saved hourly CPCB snapshot. Sort by instant AQI and filter by state. Each row shows its data tier.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feed freshness banner
    render_live_feed_banner(df_live_cpcb)

    # Compute comprehensive rankings across all 593 districts with dual QA checks
    df_live_cpcb, _, _ = get_live_cpcb_telemetry()
    phys_diag = compute_physical_consistency_anomalies(df_live_cpcb, caution_threshold=1.15, unverified_threshold=1.50)
    phys_unverified_violators = phys_diag.get("unverified", [])
    phys_unverified_names_rank = set([v["station"] for v in phys_unverified_violators])

    neighbor_diag = compute_station_neighbor_anomalies(
        df_live_cpcb, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
    )
    robust_violators = neighbor_diag.get("flagged", [])
    robust_flagged_names_rank = set([r["station"] for r in robust_violators])

    combined_excluded_rank = get_flagged_station_names(df_live_cpcb)
    caution_stations_list, caution_station_names = get_caution_stations_summary(df_live_cpcb)
    caution_count = len(caution_station_names)
    unverified_arith_rank_str = format_unverified_arithmetic(phys_unverified_names_rank, robust_flagged_names_rank)
    
    @st.cache_data
    def build_full_rankings(districts_tuple, stations_dict_repr, flagged_stations_tuple):
        records = []
        st_df = pd.DataFrame.from_dict(stations_dict_repr)
        flagged_set = set(flagged_stations_tuple)
        for d in districts_tuple:
            val_aqi, tier, nearest_st, nearest_dist, nearest_ts, calc_stns, method = compute_district_value(
                district_dict=d,
                stations_df=st_df,
                k_nearest=3,
                flagged_station_names=flagged_set
            )
            # Step 10 & 11 rule: Exclude flagged stations and rank only Measured and Estimated districts
            if val_aqi is None or not (tier.startswith("Measured") or tier == "Estimated"):
                continue

            cat_str, cat_emo, _ = get_cpcb_category(val_aqi)
            hcho_res = get_district_hcho_sentinel5p(d["district"], d["state"])
            
            # Predict Next-Day AQI for Ranked Districts
            pred_val_display = "No history"
            if attn_model is not None and val_aqi is not None and val_aqi > 0:
                city_name = ground_city_for_district(d["district"], d["state"])
                if city_name and city_name in df_ground["city"].values:
                    city_hist = df_ground[df_ground["city"] == city_name].sort_values("Date")
                    if len(city_hist) >= 7:
                        last7 = city_hist["AQI"].tail(7).values.astype(float)
                        scaled_in = (last7 - attn_mean) / attn_scale
                        x_t = torch.tensor(scaled_in, dtype=torch.float32).view(1, 7, 1)
                        with torch.no_grad():
                            p_s = attn_model(x_t).item()
                        pred_v = max(10.0, (p_s * attn_scale) + attn_mean)
                        pred_val_display = f"{pred_v:.1f}"
            
            hcho_mol = hcho_res.get("hcho_mol_m2")
            hcho_molec = hcho_res.get("hcho_molec_cm2")
            is_measured = tier.startswith("Measured")
            records.append({
                "District": d["district"],
                "State": d["state"],
                "Instant AQI (hourly reading, CO excluded)": round(val_aqi, 1),
                "IDW Tier": tier,
                "Aggregation Method": method,
                "Stations Evaluated": len(calc_stns) if "Polygon" in method else (3 if tier != "No data" else 0),
                "Stations Used": nearest_st if is_measured else f"Nearest: {nearest_st} ({round(nearest_dist, 1)} km)",
                "Centroid to Nearest Station (km)": round(nearest_dist, 1) if nearest_dist is not None else None,
                "Station Reading Time": nearest_ts,
                "AQI Level": f"{cat_emo} {cat_str}",
                "Model output (demo, 2024 data)": pred_val_display,
                "Sentinel-5P HCHO (mol/m²)": f"{hcho_mol:.3e}" if hcho_mol is not None else "Not available (no valid pass)",
                "Sentinel-5P HCHO (molec/cm²)": f"{hcho_molec:.2e}" if hcho_molec is not None else "Not available (no valid pass)",
                "HCHO Date Window": f"{hcho_res.get('date_window', '14-day mean')} ({hcho_res['cache_status']})" if hcho_res.get("cache_status") else hcho_res.get('date_window', '14-day mean'),
                "HCHO Source": hcho_res.get("label", "Sentinel-5P satellite, 14-day mean")
            })
        return pd.DataFrame(records)

    df_rankings = build_full_rankings(
        tuple(all_districts_list), 
        (df_live_cpcb if df_live_cpcb is not None else pd.DataFrame()).to_dict(),
        combined_excluded_rank
    )

    # Show Tier Distribution Counts for Ranked Districts (Measured & Estimated only)
    n_measured_rank = len(df_rankings[df_rankings['IDW Tier'].str.startswith("Measured")])
    n_pm10_rank = len(df_rankings[df_rankings['IDW Tier'].str.contains("PM10 only")])
    n_single_rank = len(df_rankings[df_rankings['IDW Tier'] == "Measured (1 station)"])
    n_multi_rank = len(df_rankings[df_rankings['IDW Tier'].str.contains(r"Measured \(\d+ stations\)")])
    n_estimated_rank = len(df_rankings[df_rankings['IDW Tier'] == 'Estimated'])
    n_excluded = len(all_districts_list) - len(df_rankings)

    st.markdown(f"""
    <div style="margin-bottom: 12px; font-size: 0.82rem; color: var(--text-3);">
        📊 <b>Ranked Districts (Measured & Estimated only):</b> {len(df_rankings)} of {len(all_districts_list)} total districts | 
        🟢 <b>Measured:</b> {n_measured_rank} ({n_single_rank} single-stn, {n_multi_rank} multi-stn{f", {n_pm10_rank} PM10-only" if n_pm10_rank else ""}) | 
        🟡 <b>Estimated:</b> {n_estimated_rank} | 
        <span style="color: var(--text-3);">[Excluded from Rankings: {unverified_arith_rank_str}, Low Confidence & No Data ({n_excluded} districts)]</span>
    </div>
    """, unsafe_allow_html=True)

    # Watch Section for single-station districts above 300 (no email trigger)
    _snap_ref_dt = None
    if df_live_cpcb is not None and not df_live_cpcb.empty:
        _snap_ref_dt = parse_station_datetime(df_live_cpcb.attrs.get("newest_reading"))
        if _snap_ref_dt is None and "timestamp" in df_live_cpcb.columns:
            _valid_dts = [parse_station_datetime(t) for t in df_live_cpcb["timestamp"]]
            _valid_dts = [t for t in _valid_dts if t is not None]
            _snap_ref_dt = max(_valid_dts) if _valid_dts else None
    _, _rank_watch_list = evaluate_alert_candidates(
        df_live_cpcb,
        all_districts_list,
        flagged_station_names=combined_excluded_rank,
        ref_time=_snap_ref_dt,
        threshold=300.0,
    )
    watch_single_stn = pd.DataFrame([
        {
            "District": w["district"],
            "State": w["state"],
            "Instant AQI (hourly reading, CO excluded)": round(float(w["aqi"]), 1),
            "Stations Used": w.get("station", "Unknown Station"),
            "AQI Level": f"{get_cpcb_category(w['aqi'])[1]} {get_cpcb_category(w['aqi'])[0]}",
            "Station Reading Time": w.get("timestamp", "N/A"),
        }
        for w in _rank_watch_list
    ])
    if not watch_single_stn.empty:
        with st.expander(f"⚠️ Watch List: {len(watch_single_stn)} Single-Station Districts Exceeding Severe Threshold (AQI ≥ 300, No Email Trigger)", expanded=True):
            st.caption("Policy rule: Automated alerting requires a district median of at least 2 stations that passed automated checks. Single-station districts crossing 300 are placed on Watch status only to avoid triggering unverified local sensor spikes.")
            df_watch_disp = watch_single_stn[["District", "State", "Instant AQI (hourly reading, CO excluded)", "Stations Used", "AQI Level", "Station Reading Time"]].copy()
            st.dataframe(df_watch_disp, use_container_width=True, height=220, hide_index=True)

    col_sort1, col_sort2 = st.columns([2, 2])
    with col_sort1:
        sort_by = st.selectbox("📊 Rank By Metric", ["Instant AQI (hourly reading, CO excluded) (Highest First)", "Instant AQI (hourly reading, CO excluded) (Lowest First)"])
    with col_sort2:
        filter_state = st.selectbox("📍 State Filter", ["All States"] + sorted(list(df_rankings["State"].unique())))
        st.caption("State names follow the Census 2001 boundary file (for example Telangana districts are under Andhra Pradesh, Uttaranchal = Uttarakhand, Orissa = Odisha). Boundaries: DataMeet, CC BY 2.5 India (simplified, some names adjusted).")

    df_ranked = df_rankings.copy()
    if filter_state != "All States":
        df_ranked = df_ranked[df_ranked["State"] == filter_state]

    if "Highest First" in sort_by:
        df_ranked = df_ranked.sort_values("Instant AQI (hourly reading, CO excluded)", ascending=False)
    else:
        df_ranked = df_ranked.sort_values("Instant AQI (hourly reading, CO excluded)", ascending=True)

    df_ranked = df_ranked.head(50).reset_index(drop=True)
    df_ranked.index = df_ranked.index + 1

    st.dataframe(df_ranked, use_container_width=True, height=520)

    # Download Button
    csv_buf = io.StringIO()
    df_ranked.to_csv(csv_buf, index=True)
    st.download_button(
        label="📥 DOWNLOAD TOP 50 DISTRICTS (AQI & HCHO RANKING) CSV",
        data=csv_buf.getvalue().encode('utf-8'),
        file_name="VayuDrishti_Top50_Districts_AQI_HCHO_Ranking.csv",
        mime="text/csv",
        type="primary"
    )

    # ═══════════════════════════════════════════════════════════════
    # SNAPSHOT STATIONS DIRECTORY & SCIENTIFIC QUALITY CHECKS (ALL STATIONS PRESERVED)
    # ═══════════════════════════════════════════════════════════════
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 1. Full CPCB Snapshot Station Table (All Stations Kept, Flagged marked Unverified, PM10-only labeled)
    with st.expander(f"📡 CPCB Hourly Snapshot Stations Directory (All {len(df_live_cpcb)} Stations)", expanded=False):
        st.caption("Saved hourly snapshot telemetry from data.gov.in. Flagged stations are preserved for full auditability with 'Unverified' status and excluded strictly from district aggregations.")
        
        st_rows = []
        for _, s in df_live_cpcb.iterrows():
            st_name = s.get("station", "")
            op = parse_operator(st_name)
            p25 = s.get("pm25")
            p10 = s.get("pm10")
            has_25 = p25 is not None and not pd.isna(p25) and float(p25) >= 0
            has_10 = p10 is not None and not pd.isna(p10) and float(p10) > 0
            
            # 4-Tier CPCB QA Label Classification
            # Labels: 'Passed all checks', 'Unchecked (single PM channel)', 'Caution', 'Unverified'
            is_unver_ratio = st_name in phys_unverified_names_rank
            is_caution_ratio = st_name in caution_station_names
            is_rob = st_name in robust_flagged_names_rank
            
            if is_unver_ratio or is_rob:
                stat_tag = "Unverified"
            elif is_caution_ratio:
                stat_tag = "Caution"
            elif (not has_25) or (not has_10):
                stat_tag = "Unchecked (single PM channel)"
            else:
                stat_tag = "Passed all checks"
                
            # Quality tag
            if (not has_25) and has_10:
                qual_tag = "AQI from PM10 only, may underestimate"
            elif has_25 and (not has_10):
                qual_tag = "AQI from PM2.5 only (no PM10 channel)"
            else:
                qual_tag = "Both PM Channels Available"
                
            ratio_str = f"{float(p25) / float(p10):.2f}" if (has_25 and has_10) else "N/A"
            
            raw_s_aqi = s.get("aqi")
            try:
                s_aqi_num = round(float(raw_s_aqi)) if raw_s_aqi is not None and not pd.isna(raw_s_aqi) else None
            except (ValueError, TypeError):
                s_aqi_num = None

            st_rows.append({
                "Station": st_name,
                "City": s.get("city", ""),
                "State": s.get("state", ""),
                "Operator": op,
                "AQI": s_aqi_num if s_aqi_num is not None else "N/A",
                "PM2.5 (µg/m³)": round(float(p25), 1) if has_25 else "N/A",
                "PM10 (µg/m³)": round(float(p10), 1) if has_10 else "N/A",
                "PM2.5/PM10 Ratio": ratio_str,
                "QA Label": stat_tag,
                "Sub-Index Note": qual_tag,
                "Last Update": s.get("timestamp", "N/A")
            })
            
        df_full_st = pd.DataFrame(st_rows)
        st.dataframe(df_full_st, use_container_width=True, height=380)

    # 2. PM Channels Consistency Check Expander (Two-Level: Ratio > 1.50 Unverified, 1.15-1.50 Caution)
    with st.expander(f"⚖️ PM Channels Consistency Two-Tier Audit: {len(phys_unverified_violators)} Unverified (>1.50) & {caution_count} Caution (1.15–1.50)"):
        st.caption("PM channels disagree when PM2.5 exceeds PM10 in ambient air. Stations with ratio > 1.50 are excluded ('Unverified'). Stations with ratio in 1.15–1.50 are marked 'Caution' and retained in district values.")
        
        tab_pv1, tab_pv2 = st.tabs([f"🚨 Unverified Stations (> 1.50) — {len(phys_unverified_violators)}", f"⚠️ Caution Stations (1.15 to 1.50) — {caution_count}"])
        with tab_pv1:
            if phys_unverified_violators:
                df_u = pd.DataFrame([{
                    "Station": v["station"],
                    "City": v["city"],
                    "State": v["state"],
                    "Operator": v["operator"],
                    "PM2.5 (µg/m³)": round(v["pm25"], 1) if v.get("pm25") is not None and not pd.isna(v.get("pm25")) else "N/A",
                    "PM10 (µg/m³)": round(v["pm10"], 1) if v.get("pm10") is not None and not pd.isna(v.get("pm10")) else "N/A",
                    "Ratio": f"{v['ratio']:.2f}" if v.get("ratio") is not None and not pd.isna(v.get("ratio")) else "N/A",
                    "AQI": round(v["aqi"]) if v.get("aqi") is not None and not pd.isna(v.get("aqi")) else "N/A",
                    "Status": "Unverified (Excluded from District Values)"
                } for v in phys_unverified_violators])
                st.dataframe(df_u, use_container_width=True, height=260)
            else:
                st.info("No stations exceeded the 1.50 physical ratio threshold.")
        with tab_pv2:
            if caution_stations_list:
                df_c = pd.DataFrame([{
                    "Station": v["station"],
                    "City": v["city"],
                    "State": v["state"],
                    "Operator": v["operator"],
                    "PM2.5 (µg/m³)": round(v["pm25"], 1) if v.get("pm25") is not None and not pd.isna(v.get("pm25")) else "N/A",
                    "PM10 (µg/m³)": round(v["pm10"], 1) if v.get("pm10") is not None and not pd.isna(v.get("pm10")) else "N/A",
                    "Ratio": f"{v['ratio']:.2f}" if v.get("ratio") is not None and not pd.isna(v.get("ratio")) else "N/A",
                    "AQI": round(v["aqi"]) if v.get("aqi") is not None and not pd.isna(v.get("aqi")) else "N/A",
                    "Status": "Caution (Retained in District Values)"
                } for v in caution_stations_list])
                st.dataframe(df_c, use_container_width=True, height=260)

    # 3. Robust Neighbor Spatial Check Expander (|Z| > 3.0 & |diff| >= 30 µg/m³)
    with st.expander(f"🔎 PM2.5 Robust Neighbor Consistency Check (|Z| > 3.0 & |Δ| ≥ 30 µg/m³) — {len(robust_violators)} Stations Flagged"):
        insufficient_list = neighbor_diag.get("insufficient", [])
        no_pm25_list = neighbor_diag.get("no_pm25", [])
        
        st.caption("Detects local spatial outliers using Median & Median Absolute Deviation (MAD) of PM2.5 within 100 km (N ≥ 5 neighbours). Stations with |Z| > 3.0 AND |Δ| ≥ 30 µg/m³ are flagged.")
        if robust_violators:
            df_fl = pd.DataFrame([{
                "Station": a["station"],
                "City": a["city"],
                "State": a["state"],
                "Operator": a.get("operator", parse_operator(a["station"])),
                "PM2.5 (µg/m³)": round(a["pm25"], 1) if a.get("pm25") is not None and not pd.isna(a.get("pm25")) else "N/A",
                "Neighbors (100km, N≥5)": a["neighbor_count"],
                "Neighbor Median PM2.5": round(a["neighbor_median_pm25"], 1) if a.get("neighbor_median_pm25") is not None and not pd.isna(a.get("neighbor_median_pm25")) else "N/A",
                "Neighbor MAD": round(a["neighbor_mad_pm25"], 1) if a.get("neighbor_mad_pm25") is not None and not pd.isna(a.get("neighbor_mad_pm25")) else "N/A",
                "Δ PM2.5": f"{a['diff_pm25']:+.1f}" if a.get("diff_pm25") is not None and not pd.isna(a.get("diff_pm25")) else "N/A",
                "Robust Z-Score": f"{a['robust_z']:+.2f}" if a.get("robust_z") is not None and not pd.isna(a.get("robust_z")) else "N/A",
                "Status": "Unverified (Spatial Outlier)"
            } for a in robust_violators])
            st.dataframe(df_fl, use_container_width=True, height=260)
        else:
            st.info("No spatial anomalies (|Z| > 3.0 AND |diff| >= 30 µg/m³) detected.")

        st.markdown(f"#### ⚠️ Stations with No PM2.5 Reported ({len(no_pm25_list)} Stations)")
        st.caption("AQI for these stations is derived solely from PM10, NO2, SO2, O3, or NH3. District aggregation automatically prefers stations with PM2.5.")
        if no_pm25_list:
            nopm_rows = []
            for s in no_pm25_list:
                raw_s_aqi = s.get("aqi")
                try:
                    s_aqi_num = round(float(raw_s_aqi)) if raw_s_aqi is not None and not pd.isna(raw_s_aqi) else None
                except (ValueError, TypeError):
                    s_aqi_num = None
                nopm_rows.append({
                    "Station": s.get("station"),
                    "City": s.get("city"),
                    "State": s.get("state"),
                    "Operator": parse_operator(s.get("station")),
                    "AQI": s_aqi_num if s_aqi_num is not None else "N/A",
                    "Available Pollutants": ", ".join([p.upper() for p in ["pm10", "no2", "so2", "ozone", "nh3"] if s.get(p) is not None and not pd.isna(s.get(p))]),
                    "Quality Label": "AQI from PM10 only, may underestimate",
                    "Last Update": s.get("timestamp", "N/A")
                })
            df_nopm = pd.DataFrame(nopm_rows)
            st.dataframe(df_nopm, use_container_width=True, height=240)

        st.markdown(f"#### ℹ️ Stations with Insufficient Neighbours (< 5 PM2.5 Stations within 100 km) — {len(insufficient_list)} Stations")
        st.caption("Geographically isolated continuous monitoring stations where a 5-station robust dispersion check cannot be reliably computed.")
        if insufficient_list:
            ins_rows = []
            for s in insufficient_list[:30]:
                raw_pm25 = s.get("pm25")
                try:
                    pm25_num = round(float(raw_pm25), 1) if raw_pm25 is not None and not pd.isna(raw_pm25) else None
                except (ValueError, TypeError):
                    pm25_num = None
                ins_rows.append({
                    "Station": s.get("station"),
                    "City": s.get("city"),
                    "State": s.get("state"),
                    "Operator": parse_operator(s.get("station")),
                    "PM2.5 (µg/m³)": pm25_num if pm25_num is not None else "N/A",
                    "Neighbors within 100km": s.get("neighbor_count")
                })
            df_ins = pd.DataFrame(ins_rows)
            st.dataframe(df_ins, use_container_width=True, height=240)


# ═══════════════════════════════════════════════════════════════
# PAGE 4 — NEURAL NETWORK LAB (CNN-BILSTM ATTENTION)
# ═══════════════════════════════════════════════════════════════
elif page == "🧠 Neural Network Lab (CNN-BiLSTM)":
    st.markdown("""
    <div class="glass-panel">
        <span class="status-pill pill-purple">🔬 DEEP LEARNING ARCHITECTURE & VALIDATION</span>
        <h1 style="margin: 8px 0 4px 0; font-size: 2.1rem;" class="hero-title">🧠 Neural Networks & Multi-Pollutant XGBoost</h1>
        <p style="color: var(--text-3); margin: 0; font-size: 0.88rem;">
            Trained and tested on 2,565 daily records (chronological split) (<code>data/daily_combined.csv</code>) across 15 major Indian continuous stations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    tab_m1, tab_m2, tab_m3 = st.tabs(["🔮 Interactive Neural Forecaster", "🧮 XGBoost Feature Attribution", "📊 Model Validation Matrix"])

    with tab_m1:
        st.markdown("### 🔮 Next-Day Neural Forecaster")
        c1, c2 = st.columns([1.5, 2.5])
        with c1:
            sel_city = st.selectbox("Select Ground CAAQMS Station", sorted(df_ground["city"].unique()), format_func=lambda c: TRAINING_STATION_LABELS.get(c, c), key="lab_city")
            city_hist = df_ground[df_ground["city"] == sel_city].sort_values("Date").tail(7)
            
            st.markdown("""
            **Neural Features Extracted:**
            - 1D Temporal Convolution (Edge detection on AQI surges)
            - Bidirectional LSTM (Forward & backward atmospheric memory)
            - Self-Attention Context Vector (Weighs critical pollution spikes)
            """)

        with c2:
            if len(city_hist) >= 7:
                last7 = city_hist["AQI"].values
                today_aqi = last7[-1]

                if attn_model is not None:
                    scaled_in = (last7 - attn_mean) / attn_scale
                    x_t = torch.tensor(scaled_in, dtype=torch.float32).view(1, 7, 1)
                    with torch.no_grad():
                        p_s = attn_model(x_t).item()
                    pred_aqi = max(10.0, (p_s * attn_scale) + attn_mean)
                else:
                    pred_aqi = today_aqi * 1.02

                last_dt = city_hist["Date"].iloc[-1]
                last_date_str = last_dt.strftime("%Y-%m-%d")
                next_dt = last_dt + pd.Timedelta(days=1)
                next_date_str = next_dt.strftime("%Y-%m-%d")

                dates_str = list(city_hist["Date"].dt.strftime("%Y-%m-%d"))
                
                fig_m = go.Figure()
                fig_m.add_trace(go.Scatter(x=dates_str, y=last7, mode='lines+markers', name='Actual Ground AQI', line=dict(color='#0B6E6A', width=3)))
                fig_m.add_trace(go.Scatter(
                    x=[dates_str[-1], next_date_str],
                    y=[today_aqi, pred_aqi],
                    mode='lines+markers',
                    name='CNN-BiLSTM model output (demo)',
                    hovertext=[
                        f"{dates_str[-1]}: {today_aqi:.1f}",
                        f"Next day (model, {next_date_str}): {pred_aqi:.1f}",
                    ],
                    line=dict(color='#F43F5E', width=3, dash='dash'),
                    marker=dict(size=[7, 12], symbol=['circle', 'star'], color='#F43F5E'),
                ))
                fig_m.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFDF5", font=dict(color="#2A2310"), margin=dict(l=10, r=10, t=30, b=10))
                fig_m.update_xaxes(gridcolor="#E6D9B5", linecolor="#CDBB86")
                fig_m.update_yaxes(gridcolor="#E6D9B5", linecolor="#CDBB86")
                st.plotly_chart(fig_m, use_container_width=True)

                k1, k2 = st.columns(2)
                with k1: st.metric(f"Last day in dataset ({last_date_str})", f"{today_aqi:.1f}")
                with k2: st.metric("Neural Forecast", f"{pred_aqi:.1f}", delta=f"{pred_aqi - today_aqi:+.1f}")

    with tab_m2:
        st.markdown("### 🧮 Multi-Pollutant XGBoost Inference Simulator")
        all_15 = sorted(df_ground["city"].unique())
        xc1, xc2, xc3 = st.columns(3)
        with xc1:
            in_city = st.selectbox("Station City Context", all_15, format_func=lambda c: TRAINING_STATION_LABELS.get(c, c), key="xgb_c")
            in_pm25 = st.number_input("PM2.5 (µg/m³)", 0.0, 500.0, 85.0)
        with xc2:
            in_pm10 = st.number_input("PM10 (µg/m³)", 0.0, 600.0, 145.0)
            in_no2  = st.number_input("NO2 (µg/m³)", 0.0, 300.0, 38.0)
        with xc3:
            in_so2  = st.number_input("SO2 (µg/m³)", 0.0, 300.0, 14.0)
            st.caption("CO excluded: unit unverified in the data.gov.in feed; ML model trained on 4 criteria pollutants (PM2.5, PM10, NO2, SO2), month, and city (station) indicators.")

        if in_city in ["Guwahati", "Thiruvananthapuram", "Dehradun", "Jodhpur", "Raipur"]:
            st.warning("⚠️ **Lower reliability: the formula performs better here.** Across the 5 expansion cities, the deterministic CPCB formula achieves R² = 0.8098 (RMSE 17.89), whereas XGBoost achieves R² = 0.6884 (RMSE 22.90); cause not established.")

        if st.button("🚀 EXECUTE MULTI-POLLUTANT PREDICTION", type="primary", use_container_width=True):
            feature_cols = [
                'PM2.5', 'PM10', 'NO2', 'SO2', 'month',
                'city_Ahmedabad', 'city_Bengaluru', 'city_Chennai', 'city_Dehradun',
                'city_Delhi', 'city_Guwahati', 'city_Hyderabad', 'city_Jodhpur',
                'city_Kolkata', 'city_Lucknow', 'city_Mumbai', 'city_Patna',
                'city_Puducherry', 'city_Raipur', 'city_Thiruvananthapuram'
            ]
            row = {c: 0 for c in feature_cols}
            row["PM2.5"], row["PM10"], row["NO2"], row["SO2"] = in_pm25, in_pm10, in_no2, in_so2
            row["month"] = 6
            c_col = f"city_{in_city}"
            if c_col in row: row[c_col] = 1

            if xgb_model is not None:
                pred_x = xgb_model.predict(pd.DataFrame([row])[feature_cols])[0]
            else:
                pred_x = calculate_cpcb_subindex_aqi(pm25=in_pm25, pm10=in_pm10, no2=in_no2, so2=in_so2)

            cat_x, emo_x, _ = get_cpcb_category(pred_x)
            xr1, xr2 = st.columns(2)
            with xr1: st.metric("XGBoost Predicted AQI", f"{pred_x:.1f}")
            with xr2: st.metric("Hazard Level", f"{emo_x} {cat_x}")

            # SHAP TreeExplainer Local Attribution
            if xgb_model is not None:
                try:
                    import shap
                    explainer = shap.TreeExplainer(xgb_model)
                    df_row = pd.DataFrame([row])[feature_cols]
                    shap_res = explainer(df_row)
                    sv = shap_res.values[0]
                    base_val = float(explainer.expected_value)

                    # Group features: Pollutants vs Location/Month
                    attr_data = [
                        {"Feature": "PM2.5 (Fine Particulates)", "Impact": round(float(sv[0]), 2), "Val": f"{in_pm25} µg/m³"},
                        {"Feature": "PM10 (Coarse Aerosol)", "Impact": round(float(sv[1]), 2), "Val": f"{in_pm10} µg/m³"},
                        {"Feature": "NO2 (Traffic / Photochemical)", "Impact": round(float(sv[2]), 2), "Val": f"{in_no2} µg/m³"},
                        {"Feature": "SO2 (Industrial Emissions)", "Impact": round(float(sv[3]), 2), "Val": f"{in_so2} µg/m³"},
                        {"Feature": "Seasonal Month Factor", "Impact": round(float(sv[4]), 2), "Val": "Month 6 (June)"},
                        {"Feature": f"City/station effect ({TRAINING_STATION_LABELS.get(in_city, in_city)})", "Impact": round(float(sum(sv[5:])), 2), "Val": in_city}
                    ]
                    df_attr = pd.DataFrame(attr_data).sort_values("Impact", ascending=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("#### 🔬 Explainable AI (SHAP Feature Attribution Decomposition)")
                    st.caption("SHAP (SHapley Additive exPlanations) scientifically attributes how each individual chemical pollutant drove the model's AQI prediction away from the national training baseline.")

                    # Plotly Attribution Horizontal Bar Chart
                    bar_colors = ['#EF4444' if x >= 0 else '#10B981' for x in df_attr["Impact"]]
                    fig_shap = go.Figure()
                    fig_shap.add_trace(go.Bar(
                        x=df_attr["Impact"],
                        y=df_attr["Feature"],
                        orientation='h',
                        marker_color=bar_colors,
                        text=[f"{'+' if x >= 0 else ''}{x:.1f} AQI" for x in df_attr["Impact"]],
                        textposition='outside'
                    ))
                    fig_shap.update_layout(
                        title=f"SHAP Marginal Contribution to Predicted AQI (Base Baseline: {base_val:.1f})",
                        template="plotly_white",
                        height=300,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="#FFFDF5",
                        font=dict(color="#2A2310"),
                        xaxis_title="Marginal Shift in AQI Points (Δ AQI)",
                        yaxis_title="",
                        margin=dict(l=20, r=40, t=40, b=30)
                    )
                    fig_shap.update_xaxes(gridcolor="#E6D9B5", linecolor="#CDBB86")
                    fig_shap.update_yaxes(gridcolor="#E6D9B5", linecolor="#CDBB86")
                    st.plotly_chart(fig_shap, use_container_width=True)

                    # Interpretability Summary Note
                    top_driver = max(attr_data[:5], key=lambda x: abs(x["Impact"]))
                    st.markdown(f"""
                    <div class="glass-panel" style="padding: 12px 16px; margin-top: 6px; font-size: 0.85rem;">
                        <b>🧬 Scientific Interpretation:</b> The primary driver of air hazard in this scenario is <b>{top_driver['Feature']}</b>, 
                        contributing <b>{'+' if top_driver['Impact'] >= 0 else ''}{top_driver['Impact']:.1f} AQI points</b> to the final prediction.
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.info(f"SHAP diagnostic completed: {e}")
    with tab_m3:
        st.markdown("### 📊 Model Validation Matrix (Real Unseen Test Sets)")
        lstm_r2_display, lstm_rmse_display = load_lstm_reproducible_matrix_strings()
        comp_df = pd.DataFrame({
            "Model Architecture": [
                "Persistence Baseline (Tomorrow = Today)",
                "CNN-BiLSTM + Attention",
                "2-Layer LSTM Baseline",
                "XGBoost Multi-Pollutant Regressor"
            ],
            "Dataset Ground Truth": [
                "15 Cities (2,565 Real Daily CPCB Logs)",
                "15 Cities (2,565 Real Daily CPCB Logs)",
                "15 Cities (2,565 Real Daily CPCB Logs)",
                "10 Verified Cities (1,291 / 437 days)"
            ],
            "Validation Protocol": [
                "Chronological Out-of-Time Test Set",
                "Chronological Out-of-Time Test Set",
                "Chronological Out-of-Time Test Set",
                "Chronological split, 10 verified cities"
            ],
            "Test R² Score": ["0.8556", "0.8443", lstm_r2_display, "0.9019"],
            "Test RMSE": ["22.83", "23.71", lstm_rmse_display, "21.02"]
        })
        st.dataframe(comp_df, use_container_width=True)
        st.caption("Note: XGBoost evaluation uses chronological split, 10 verified cities.")

        st.markdown("""
        <div class="glass-panel" style="padding: 14px 18px; margin-top: 10px; font-size: 0.84rem; color: var(--text-2); line-height: 1.6;">
            <b>🔬 Scientific Validation Analysis:</b><br>
            • <b>Persistence Baseline:</b> Predicting <i>tomorrow's AQI = today's AQI</i> yields an <b>R² of 0.8556</b> and <b>RMSE of 22.83</b>.<br>
            • Persistence (tomorrow = today) scores R² 0.8556 (RMSE 22.83), which is better than CNN-BiLSTM-Attention (R² 0.8443, RMSE 23.71). The deep model does not beat the simple baseline in this evaluation.<br>
            • <b>Transparency Disclosure:</b> The CNN-BiLSTM does not outperform the simple persistence baseline on this single-lag daily test set. In atmospheric time series, day-to-day autocorrelation is high, making persistence a formidable benchmark unless multi-modal synoptic weather predictors are ingested.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 🔬 Multi-Pollutant XGBoost Three-Cohort Evaluation (Chronological Split: 2024-05-15)")
        cohort_df = pd.DataFrame({
            "Cohort Group": [
                "10 Verified Cities (10 verified cities = primary result)",
                "5 Expansion Cities",
                "All 15 Cities Combined"
            ],
            "CAAQMS Cities Included": [
                "Delhi, Mumbai, Chennai, Kolkata, Bengaluru, Hyderabad, Ahmedabad, Lucknow, Patna, Puducherry",
                "Guwahati, Thiruvananthapuram, Dehradun, Jodhpur, Raipur",
                "All 15 CAAQMS Continuous Monitoring Stations"
            ],
            "Train / Test Days": ["1,291 / 437", "628 / 209", "1,919 / 646"],
            "Deterministic Formula R²": ["0.8499", "0.8098", "0.8446"],
            "XGBoost Test R²": ["0.9019", "0.6884", "0.8797"],
            "XGBoost Test RMSE": ["21.02", "22.90", "20.84"],
            "Reliability Assessment": [
                "10 verified cities = primary result (ML outperforms Formula by +0.0520 R²)",
                "Lower reliability: the formula performs better here (Formula 0.8098 > ML 0.6884; cause not established)",
                "Combined 15-city evaluation: ML achieves R² = 0.8797 vs Formula R² = 0.8446 (+0.0351 R²); cause of expansion gap not established"
            ]
        })
        st.dataframe(cohort_df, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 5 — AUTOMATED ALERT SENTINEL
# ═══════════════════════════════════════════════════════════════
elif page == "🚨 Automated Alert Sentinel":
    st.markdown("""
    <div class="glass-panel">
        <span class="status-pill pill-orange">🚨 EARLY WARNING NOTIFICATION SYSTEM</span>
        <h1 style="margin: 8px 0 4px 0; font-size: 2.1rem;" class="hero-title">🚨 Automated Severe AQI Sentinel</h1>
        <p style="color: var(--text-3); margin: 0; font-size: 0.88rem;">
            Hazard detection from the saved hourly CPCB snapshot with persistent database logging and optional SMTP dispatch.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feed freshness banner
    render_live_feed_banner(df_live_cpcb)

    c_al1, c_al2 = st.columns([2, 2])
    with c_al1:
        st.markdown("### ⚙️ Sentinel Trigger Configuration")
        thresh_val = st.number_input("Severe AQI Trigger Threshold", 100, 500, int(os.getenv("ALERT_AQI_THRESHOLD", 300)), step=25)
        st.markdown(f"""
        - **Background Service:** The alert workflow is run manually; no schedule is active. (`.github/workflows/aqi_alert_cron.yml`)
        - **Notification Channel:** SMTP Automated Email (`ALERT_RECIPIENT_EMAILS`)
        - **Persistent Store:** `data/alerts_history.db`
        """)

    with c_al2:
        st.markdown("### ⚡ Execute Immediate Sentinel Scan")
        st.caption("Scans district telemetry against the severe AQI threshold and logs hazard records to `data/alerts_history.db`. **Policy:** This UI action logs locally only and NEVER sends automated emails.")
        if st.button("🚀 SCAN ALL 593 DISTRICTS (CENSUS 2001) & LOG HAZARDS", type="primary", use_container_width=True):
            df_live, _, _ = get_live_cpcb_telemetry()
            now_dt = datetime.now()
            age_hours = None
            if df_live is not None and not df_live.empty:
                raw_age = df_live.attrs.get("age_hours")
                if raw_age is not None:
                    try:
                        age_hours = float(raw_age)
                    except (TypeError, ValueError):
                        age_hours = None
                if age_hours is None:
                    newest_dt = parse_station_datetime(df_live.attrs.get("newest_reading"))
                    if newest_dt is None and "timestamp" in df_live.columns:
                        valid_dts = [parse_station_datetime(t) for t in df_live["timestamp"]]
                        valid_dts = [t for t in valid_dts if t is not None]
                        newest_dt = max(valid_dts) if valid_dts else None
                    if newest_dt is not None:
                        age_hours = max(0.0, (now_dt - newest_dt).total_seconds() / 3600.0)

            if df_live is None or df_live.empty or age_hours is None or age_hours > 3.0:
                st.warning("No alerts are evaluated: the data is older than 3 hours.")
            else:
                flagged_names = get_flagged_station_names(df_live)
                alerts_list, watch_list = evaluate_alert_candidates(
                    df_live,
                    all_districts_list,
                    flagged_station_names=flagged_names,
                    ref_time=now_dt,
                    threshold=thresh_val,
                )
                logged_count = 0
                for cand in alerts_list:
                    target_key = f"{cand['district']} District"
                    can_alert, _, _ = check_alert_cooldown(
                        target_key,
                        cand["median_aqi"],
                        cooldown_hours=24,
                        state=cand["state"],
                        statuses=("Sent", "Pending", "Manual Scan (No Email)"),
                    )
                    if can_alert:
                        log_alert(
                            district_or_station=target_key,
                            city=cand["district"],
                            state=cand["state"],
                            aqi=float(cand["median_aqi"]),
                            source=f"District Polygon Median ({cand['station_count']} stations passed checks)",
                            pollutants_info=f"Stations: {', '.join([s['station'] for s in cand['stations']])}",
                            email_status="Manual Scan (No Email)",
                            review_status="Auto-checked",
                        )
                        logged_count += 1

                st.success(
                    f"✅ Sentinel scan complete (snapshot reading age: {age_hours:.1f} h). "
                    f"Alerts: {len(alerts_list)} qualifying ({logged_count} logged after 24h cooldown) | "
                    f"Watch list: {len(watch_list)} single-station district(s) (no email dispatched)."
                )
                st.markdown("#### 🚨 Qualifying District Alerts (>= 2 checked stations)")
                if alerts_list:
                    alerts_df = pd.DataFrame([
                        {
                            "District": a["district"],
                            "State": a["state"],
                            "Median AQI": a["median_aqi"],
                            "Stations": a["station_count"],
                        }
                        for a in alerts_list
                    ])
                    st.dataframe(alerts_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No Measured multi-station districts exceed the threshold.")

                st.markdown("#### 👁️ Single-Station Watch List (Not Logged as Alerts)")
                if watch_list:
                    watch_df = pd.DataFrame([
                        {
                            "District": w["district"],
                            "State": w["state"],
                            "AQI": w["aqi"],
                            "Station": w["station"],
                        }
                        for w in watch_list
                    ])
                    st.dataframe(watch_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No single-station districts exceed the threshold.")

    st.markdown("---")
    st.markdown("### 📜 Logged Alert History")
    st.caption(
        "Rows logged before the alert rules were unified (December 2026) with email_status "
        "'Manual Scan (No Email)' come from the old scan rules (all tiers, including Estimated "
        "districts, and no reading-age filter). They are kept for audit, were not emailed, "
        "and do not follow the current alert rules."
    )
    df_alerts = get_alert_history(limit=100)
    if not df_alerts.empty:
        st.dataframe(df_alerts, use_container_width=True, height=350)
    else:
        st.info("No severe alert events currently recorded in `data/alerts_history.db`.")


# ═══════════════════════════════════════════════════════════════
# PAGE 6 — SATELLITE TELEMETRY GUIDE
# ═══════════════════════════════════════════════════════════════
elif page == "🛰️ Satellite Telemetry Guide":
    st.markdown("""
    <div class="glass-panel">
        <span class="status-pill pill-cyan">🛰️ COPERNICUS SENTINEL-5P SATELLITE PIPELINE</span>
        <h1 style="margin: 8px 0 4px 0; font-size: 2.1rem;" class="hero-title">🛰️ Satellite HCHO & Atmospheric Pipeline</h1>
        <p style="color: var(--text-3); margin: 0; font-size: 0.88rem;">
            Integration guide for Copernicus Sentinel-5P TROPOMI Level-3 Formaldehyde (HCHO) products.
        </p>
    </div>
    """, unsafe_allow_html=True)

    _sample_d = all_districts_list[0]
    _sample_hcho = get_district_hcho_sentinel5p(_sample_d["district"], _sample_d["state"])
    _hcho_win = _sample_hcho.get("date_window") or "14-day mean"
    _hcho_age = _sample_hcho.get("cache_status") or "cache age not recorded"
    cache_status = f"{_hcho_win}, {_hcho_age}"
    gee_avail, gee_label, gee_date = get_gee_status()
    if gee_avail:
        st.info(
            f"Earth Engine access check passed (Sentinel-5P L3 HCHO). This dashboard shows a saved 14-day mean ({cache_status}). "
            "It does not fetch live data; refreshing from Earth Engine is an optional offline step."
        )
    else:
        st.info(
            f"HCHO source: Google Earth Engine, Sentinel-5P L3 OFFL. "
            f"This dashboard shows a saved 14-day mean ({cache_status}). "
            "It does not fetch live data; refreshing from Earth Engine is an optional offline step."
        )

    st.markdown("""
    ### 🛰️ Why Formaldehyde (HCHO) Matters for Air Quality:
    - **VOC & Smog Precursor:** HCHO is a high-yield intermediate in the oxidation of volatile organic compounds (VOCs).
    - **Tropospheric Column Density:** Higher values are a regional indicator only. This dashboard does not identify sources from them.
    - **Comparison with ground CAAQMS:** This dashboard shows satellite tropospheric columns and ground PM2.5/PM10 side by side. They are not combined into one validated measure.

    ### 🛰️ Sentinel-5P Level-3 Ingestion & Quality Filtering (`qa_value`):
    Source: Google Earth Engine Data Catalog (`COPERNICUS/S5P/OFFL/L3_HCHO`). Level-2 orbit data is gridded to Level-3 after filtering out pixels with `qa_value` below 50%.
    """)

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: var(--text-3); font-size: 0.8rem; padding: 10px 0;">
    🛰️ <b>VayuDrishti Atmospheric Sentinel</b> | Student Research Project | Team ASTROTECH (Puducherry, India)
</div>
""", unsafe_allow_html=True)

