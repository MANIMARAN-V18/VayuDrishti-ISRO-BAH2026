"""
VayuDrishti — Live Atmospheric Dispersion & Wind Vector Engine
Powered by Open-Meteo High-Resolution Numerical Weather Model (100% Free & Open Access).
No API key, no telemetry leakage, secure HTTPS connection with automated offline fallback.
"""

import json
import urllib.request
import urllib.error
import time
import ssl
import re
from datetime import datetime, timezone

try:
    import certifi
except ImportError:
    certifi = None

# Simple in-memory fallback cache with TTL
_WEATHER_CACHE = {}
_CACHE_TTL_SECONDS = 900          # 15 minutes for successful results
_FAILURE_CACHE_TTL_SECONDS = 60   # At most 60 seconds for failures


def _clean_error_message(e):
    msg = str(e)
    # Strip URL if present
    msg = re.sub(r'https?://[^\s>]+', '', msg)
    msg = re.sub(r'^<urlopen error\s*', '', msg)
    msg = re.sub(r'>$', '', msg)
    msg = msg.strip()
    return msg or type(e).__name__


def _deg_to_compass(deg):
    """Converts wind degrees (0-360) into compass direction and arrow."""
    if deg is None:
        return "Calm", "•"
    deg = float(deg) % 360
    directions = [
        ("N", "↓"),   # blowing towards South / from North
        ("NNE", "↙"),
        ("NE", "↙"),
        ("ENE", "←"),
        ("E", "←"),
        ("ESE", "↖"),
        ("SE", "↖"),
        ("SSE", "↑"),
        ("S", "↑"),
        ("SSW", "↗"),
        ("SW", "↗"),
        ("WSW", "→"),
        ("W", "→"),
        ("WNW", "↘"),
        ("NW", "↘"),
        ("NNW", "↓")
    ]
    idx = int((deg + 11.25) / 22.5) % 16
    return directions[idx][0], directions[idx][1]


def get_live_weather_and_dispersion(lat, lon, district_name="District"):
    """
    Fetches real-time surface meteorology and calculates atmospheric dispersion parameters.
    Returns:
        dict containing:
        - status: 'ok' or 'unavailable'
        - temperature (°C) or None
        - humidity (%) or None
        - pressure (hPa) or None
        - wind_speed (km/h) or None
        - wind_direction_deg (°) or None
        - wind_cardinal (e.g. 'NW') or None
        - wind_arrow (e.g. '↘') or None
        - dispersion_index (0 - 100) or None
        - dispersion_category or None
        - stagnation_risk or None
        - advisory_note or None
        - source: 'Open-Meteo'
        - fetched_at: UTC string or None
        - error_type / error_msg / message
    """
    now = time.time()
    cache_key = f"{round(lat, 2)}_{round(lon, 2)}"
    
    if cache_key in _WEATHER_CACHE:
        cached_time, cached_data = _WEATHER_CACHE[cache_key]
        ttl = _CACHE_TTL_SECONDS if cached_data.get("status") == "ok" else _FAILURE_CACHE_TTL_SECONDS
        if now - cached_time < ttl:
            return cached_data

    if certifi is None:
        exc_type = "ImportError"
        clean_msg = "certifi module not found"
        print(f"Weather fetch failed for {lat},{lon}: {exc_type}: {clean_msg}", flush=True)
        fail_res = {
            "status": "unavailable",
            "temperature": None,
            "humidity": None,
            "pressure": None,
            "wind_speed": None,
            "wind_direction_deg": None,
            "wind_cardinal": None,
            "wind_arrow": None,
            "wind_gusts": None,
            "dispersion_index": None,
            "dispersion_category": None,
            "stagnation_risk": None,
            "badge_color": None,
            "advisory_note": None,
            "source": "Open-Meteo",
            "fetched_at": None,
            "error_type": exc_type,
            "error_msg": clean_msg,
            "message": f"{exc_type}: {clean_msg}",
            "msg": f"{exc_type}: {clean_msg}"
        }
        _WEATHER_CACHE[cache_key] = (now, fail_res)
        return fail_res

    try:
        tls_context = ssl.create_default_context(cafile=certifi.where())
    except Exception as e:
        exc_type = type(e).__name__
        clean_msg = _clean_error_message(e)
        print(f"Weather fetch failed for {lat},{lon}: {exc_type}: {clean_msg}", flush=True)
        fail_res = {
            "status": "unavailable",
            "temperature": None,
            "humidity": None,
            "pressure": None,
            "wind_speed": None,
            "wind_direction_deg": None,
            "wind_cardinal": None,
            "wind_arrow": None,
            "wind_gusts": None,
            "dispersion_index": None,
            "dispersion_category": None,
            "stagnation_risk": None,
            "badge_color": None,
            "advisory_note": None,
            "source": "Open-Meteo",
            "fetched_at": None,
            "error_type": exc_type,
            "error_msg": clean_msg,
            "message": f"{exc_type}: {clean_msg}",
            "msg": f"{exc_type}: {clean_msg}"
        }
        _WEATHER_CACHE[cache_key] = (now, fail_res)
        return fail_res

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat:.4f}&longitude={lon:.4f}&"
        f"current=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
    )

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "VayuDrishti-ISRO-BAH2026/1.0"}
        )
        with urllib.request.urlopen(req, timeout=4.0, context=tls_context) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            curr = data.get("current", {})
            
            temp = float(curr["temperature_2m"])
            humidity = float(curr["relative_humidity_2m"])
            pressure = float(curr["surface_pressure"])
            wind_speed = float(curr["wind_speed_10m"])
            wind_dir = float(curr["wind_direction_10m"])
            wind_gusts = float(curr.get("wind_gusts_10m", wind_speed * 1.3))
    except Exception as e:
        if hasattr(e, "reason") and isinstance(e.reason, BaseException):
            exc_type = type(e.reason).__name__
            clean_msg = _clean_error_message(e.reason)
        else:
            exc_type = type(e).__name__
            clean_msg = _clean_error_message(e)

        print(f"Weather fetch failed for {lat},{lon}: {exc_type}: {clean_msg}", flush=True)
        fail_res = {
            "status": "unavailable",
            "temperature": None,
            "humidity": None,
            "pressure": None,
            "wind_speed": None,
            "wind_direction_deg": None,
            "wind_cardinal": None,
            "wind_arrow": None,
            "wind_gusts": None,
            "dispersion_index": None,
            "dispersion_category": None,
            "stagnation_risk": None,
            "badge_color": None,
            "advisory_note": None,
            "source": "Open-Meteo",
            "fetched_at": None,
            "error_type": exc_type,
            "error_msg": clean_msg,
            "message": f"{exc_type}: {clean_msg}",
            "msg": f"{exc_type}: {clean_msg}"
        }
        _WEATHER_CACHE[cache_key] = (now, fail_res)
        return fail_res

    cardinal, arrow = _deg_to_compass(wind_dir)

    # Compute Atmospheric Dispersion Index (ADI)
    wind_factor = min(50.0, (wind_speed / 25.0) * 50.0)
    humidity_penalty = max(0.0, (humidity - 50.0) * 0.5)
    adi_raw = max(5.0, min(100.0, 20.0 + wind_factor - humidity_penalty + (temp * 0.6)))
    adi = round(adi_raw, 1)

    if adi < 35.0 or wind_speed < 5.0:
        disp_cat = "Stagnant (Poor Mixing)"
        stag_risk = "High Trap Risk"
        badge_color = "#DC2626"
        note = "Weak surface winds & atmospheric inversion trap vehicular & biomass plumes near breathing level."
    elif adi < 65.0:
        disp_cat = "Moderate Dispersion"
        stag_risk = "Moderate Ventilation"
        badge_color = "#CA8A04"
        note = "Steady surface breeze facilitates gradual dilution of localized particulate concentrations."
    else:
        disp_cat = "High Ventilation"
        stag_risk = "Optimal Flushing"
        badge_color = "#16A34A"
        note = "Strong boundary layer turbulence and advection actively flush suspended aerosols outward."

    fetched_at_utc = datetime.now(timezone.utc).strftime("%H:%M UTC")

    result = {
        "status": "ok",
        "temperature": temp,
        "humidity": humidity,
        "pressure": pressure,
        "wind_speed": wind_speed,
        "wind_direction_deg": wind_dir,
        "wind_cardinal": cardinal,
        "wind_arrow": arrow,
        "wind_gusts": wind_gusts,
        "dispersion_index": adi,
        "dispersion_category": disp_cat,
        "stagnation_risk": stag_risk,
        "badge_color": badge_color,
        "advisory_note": note,
        "source": "Open-Meteo",
        "fetched_at": fetched_at_utc,
        "error_type": None,
        "error_msg": None,
        "message": None,
        "msg": None
    }

    _WEATHER_CACHE[cache_key] = (now, result)
    return result


def render_weather_card(w_info):
    """
    Renders the weather and atmospheric dispersion UI component.
    When status is 'unavailable', returns ONE grey card:
    'Weather unavailable (Open-Meteo could not be reached)'
    and hides wind, temperature, humidity, pressure, dispersion index, stagnation risk, and narrative note.
    When 'ok', shows 'Open-Meteo, as of HH:MM'.
    """
    if not w_info or w_info.get("status") == "unavailable":
        return """
        <div class="kpi-card" style="background: var(--surface); border: 1px solid var(--line); padding: 20px; border-radius: 8px; text-align: center;">
            <div style="font-size: 1.15rem; font-weight: 600; color: var(--text-3);">Weather unavailable (Open-Meteo could not be reached)</div>
        </div>
        """

    fetched_at = w_info.get("fetched_at", "")
    hh_mm = "00:00"
    if fetched_at:
        m = re.search(r'(\d{2}:\d{2})', str(fetched_at))
        if m:
            hh_mm = m.group(1)

    source_label = f"Open-Meteo, as of {hh_mm}"
    badge_color = w_info.get('badge_color', '#CA8A04')

    return f"""
    <div style="margin-bottom: 8px;">
        <h3 style="margin: 0 0 12px 0; font-size: 1.3rem;">🛰️ Surface Weather & Atmospheric Dispersion ({source_label})</h3>
    </div>
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px;">
        <div class="kpi-card">
            <div class="kpi-title">💨 Surface Wind Vector</div>
            <div class="kpi-value" style="font-size:1.6rem;">{w_info.get('wind_speed')} <span style="font-size:0.9rem; color:var(--text-3);">km/h</span></div>
            <div class="kpi-sub" style="color:var(--accent);">Vector: {w_info.get('wind_cardinal')} ({w_info.get('wind_direction_deg', 0):.0f}°) {w_info.get('wind_arrow')}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">🌀 Dispersion Index (heuristic, not validated)</div>
            <div class="kpi-value" style="font-size:1.6rem; color:{badge_color};">{w_info.get('dispersion_index')} <span style="font-size:0.85rem; color:var(--text-3);">/100</span></div>
            <div class="kpi-sub" style="color:{badge_color};">{w_info.get('dispersion_category')}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">🌡️ Ambient Temp & RH</div>
            <div class="kpi-value" style="font-size:1.6rem;">{w_info.get('temperature', 0):.1f}°C</div>
            <div class="kpi-sub" style="color:var(--text-2);">Relative Humidity: {w_info.get('humidity', 0):.0f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">⚠️ Stagnation Risk</div>
            <div class="kpi-value" style="font-size:1.4rem; color:{badge_color};">{w_info.get('stagnation_risk')}</div>
            <div class="kpi-sub" style="color:var(--text-3);">Pressure: {w_info.get('pressure', 0):.0f} hPa</div>
        </div>
    </div>
    <div style="margin-top: 8px; font-size: 0.82rem; color: var(--text-3);">
        ℹ️ Meteorological Telemetry: {w_info.get('advisory_note')} (Source: {source_label})
    </div>
    """
