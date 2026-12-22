"""
VayuDrishti — Student Project Atmospheric Report Generator
Powered by ReportLab (100% Free, Secure, Local Offline Execution).
Student research prototype for academic evaluation — not an official government bulletin.
"""

import io
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from grap_advisory_engine import get_grap_stage_and_advisory

logger = logging.getLogger(__name__)

# Page geometry constants (A4 portrait)
PAGE_SIZE = A4
LEFT_MARGIN = 36
RIGHT_MARGIN = 36
TOP_MARGIN = 36
BOTTOM_MARGIN = 44
FRAME_WIDTH = PAGE_SIZE[0] - LEFT_MARGIN - RIGHT_MARGIN  # 523.28 pt

IST_TZ = timezone(timedelta(hours=5, minutes=30))

# Census 2001 Andhra Pradesh districts that are now in Telangana
# Note: Boundary GeoJSON uses "Rangareddi"; both spellings are matched.
TELANGANA_DISTRICTS_FROM_AP_2001 = {
    "adilabad",
    "nizamabad",
    "karimnagar",
    "medak",
    "warangal",
    "khammam",
    "nalgonda",
    "mahbubnagar",
    "rangareddy",
    "rangareddi",
    "hyderabad",
}

# Delhi-NCR districts for GRAP applicability
DELHI_NCR_DISTRICTS = {
    "delhi",
    "central delhi",
    "east delhi",
    "new delhi",
    "north delhi",
    "north east delhi",
    "north west delhi",
    "shahdara",
    "south delhi",
    "south east delhi",
    "south west delhi",
    "west delhi",
    "gurugram",
    "gurgaon",
    "faridabad",
    "ghaziabad",
    "gautam buddha nagar",
    "noida",
    "sonipat",
    "sonepat",
    "jhajjar",
    "rohtak",
    "meerut",
    "baghpat",
    "bulandshahr",
    "hapur",
    "panipat",
    "rewari",
    "palwal",
    "nuh",
    "mewat",
    "alwar",
    "bharatpur",
    "muzaffarnagar",
    "shamli",
    "mahendragarh",
    "bhiwani",
    "charkhi dadri",
    "jind",
    "karnal",
}

# CPCB official AQI categories and health impact statements
CPCB_HEALTH_BANDS = [
    (0, 50, "Good", "Minimal impact.", "Air quality is satisfactory; normal outdoor activities are fine."),
    (51, 100, "Satisfactory", "Minor breathing discomfort to sensitive people.", "Sensitive individuals should monitor symptoms during prolonged outdoor exertion."),
    (101, 200, "Moderate", "Breathing discomfort to people with lung disease such as asthma, and discomfort to people with heart disease, children and older adults.", "People with lung or heart disease, children, and older adults should reduce prolonged outdoor exertion."),
    (201, 300, "Poor", "Breathing discomfort to most people on prolonged exposure.", "Reduce long or heavy outdoor exertion, especially for sensitive groups."),
    (301, 400, "Very Poor", "Respiratory illness on prolonged exposure.", "Avoid prolonged outdoor exertion; keep outdoor activities short."),
    (401, 500, "Severe", "Affects healthy people and seriously affects people with existing diseases.", "Avoid all outdoor physical activity; stay indoors where possible."),
]

FOOTER_TEXT = (
    "VayuDrishti Student Project Report - Team ASTROTECH, Puducherry | "
    "Student research prototype. Not an official CPCB or ISRO product."
)

_REGISTERED_FONT_CACHE = None


def get_table_column_widths(frame_width=FRAME_WIDTH):
    """
    Computes table column widths from frame_width so the sum never exceeds frame_width.
    """
    meta_widths = [
        round(frame_width * 0.19, 2),
        round(frame_width * 0.31, 2),
        round(frame_width * 0.19, 2),
        round(frame_width * 0.31, 2),
    ]
    telem_widths = [
        round(frame_width * 0.24, 2),
        round(frame_width * 0.22, 2),
        round(frame_width * 0.28, 2),
        round(frame_width * 0.26, 2),
    ]
    for widths in (meta_widths, telem_widths):
        overflow = sum(widths) - frame_width
        if overflow > 0:
            widths[-1] = round(widths[-1] - overflow - 0.01, 2)
    return {
        "meta": meta_widths,
        "telemetry": telem_widths,
        "frame_width": round(frame_width, 2),
    }


def _font_supports_chars(ttf_path, required_chars=("\u00b5", "\u00b3", "\u00b0")):
    """Checks whether a TrueType font file contains glyphs for all required_chars."""
    try:
        probe = TTFont("_ProbeFont", ttf_path)
        cmap = getattr(probe.face, "charWidths", {})
        return all(ord(ch) in cmap for ch in required_chars)
    except Exception:
        return False


def _find_repo_font_candidates():
    """Finds local .ttf font files inside the repository (excluding venv/.git)."""
    repo_root = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    for search_dir in (os.path.join(repo_root, "assets", "fonts"), os.path.join(repo_root, "fonts"), repo_root):
        if not os.path.isdir(search_dir):
            continue
        for fname in sorted(os.listdir(search_dir)):
            if fname.lower().endswith(".ttf") and "bold" not in fname.lower() and "italic" not in fname.lower() and "oblique" not in fname.lower():
                candidates.append(os.path.join(search_dir, fname))
    return candidates


def register_pdf_fonts(force_refresh=False):
    """
    Registers a TrueType font supporting micro sign and superscript 3, searching in order:
      1. Font file already in the repo
      2. DejaVu Sans inside matplotlib (mpl-data/fonts/ttf)
      3. ReportLab bundled font (Vera.ttf)
      4. Fallback to built-in Helvetica with ASCII units ('ug/m3')
    Returns dict: {regular, bold, italic, bold_italic, use_ascii_units, source, font_path}
    """
    global _REGISTERED_FONT_CACHE
    if _REGISTERED_FONT_CACHE is not None and not force_refresh:
        return _REGISTERED_FONT_CACHE

    required = ("\u00b5", "\u00b3", "\u00b2")
    candidates = []

    # 1. Repo local font files
    for path in _find_repo_font_candidates():
        candidates.append(("VayuRepoFont", path, None, None, None, "repo local font"))

    # 2. Matplotlib DejaVu Sans
    try:
        import matplotlib
        mpl_ttf_dir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        dv_reg = os.path.join(mpl_ttf_dir, "DejaVuSans.ttf")
        if os.path.isfile(dv_reg):
            candidates.append((
                "DejaVuSans",
                dv_reg,
                os.path.join(mpl_ttf_dir, "DejaVuSans-Bold.ttf"),
                os.path.join(mpl_ttf_dir, "DejaVuSans-Oblique.ttf"),
                os.path.join(mpl_ttf_dir, "DejaVuSans-BoldOblique.ttf"),
                "matplotlib mpl-data/fonts/ttf",
            ))
    except Exception:
        pass

    # 3. ReportLab bundled font
    try:
        import reportlab
        rl_font_dir = os.path.join(os.path.dirname(reportlab.__file__), "fonts")
        vera_reg = os.path.join(rl_font_dir, "Vera.ttf")
        if os.path.isfile(vera_reg):
            candidates.append((
                "Vera",
                vera_reg,
                os.path.join(rl_font_dir, "VeraBd.ttf"),
                os.path.join(rl_font_dir, "VeraIt.ttf"),
                os.path.join(rl_font_dir, "VeraBI.ttf"),
                "reportlab bundled font",
            ))
    except Exception:
        pass

    for family_name, reg_path, bold_path, ital_path, bi_path, source_desc in candidates:
        if os.path.isfile(reg_path) and _font_supports_chars(reg_path, required):
            try:
                pdfmetrics.registerFont(TTFont(family_name, reg_path))
                bold_name = family_name
                ital_name = family_name
                bi_name = family_name
                if bold_path and os.path.isfile(bold_path):
                    bold_name = f"{family_name}-Bold"
                    pdfmetrics.registerFont(TTFont(bold_name, bold_path))
                if ital_path and os.path.isfile(ital_path):
                    ital_name = f"{family_name}-Italic"
                    pdfmetrics.registerFont(TTFont(ital_name, ital_path))
                if bi_path and os.path.isfile(bi_path):
                    bi_name = f"{family_name}-BoldItalic"
                    pdfmetrics.registerFont(TTFont(bi_name, bi_path))
                pdfmetrics.registerFontFamily(
                    family_name,
                    normal=family_name,
                    bold=bold_name,
                    italic=ital_name,
                    boldItalic=bi_name,
                )
                info = {
                    "regular": family_name,
                    "bold": bold_name,
                    "italic": ital_name,
                    "bold_italic": bi_name,
                    "use_ascii_units": False,
                    "source": source_desc,
                    "font_path": reg_path,
                }
                logger.info("PDF font selected: %s (%s)", family_name, source_desc)
                print(f"PDF font selected: {family_name} ({source_desc})")
                _REGISTERED_FONT_CACHE = info
                return info
            except Exception:
                continue

    # 4. Last fallback: built-in Helvetica + ASCII 'ug/m3'
    info = {
        "regular": "Helvetica",
        "bold": "Helvetica-Bold",
        "italic": "Helvetica-Oblique",
        "bold_italic": "Helvetica-BoldOblique",
        "use_ascii_units": True,
        "source": "Helvetica fallback (ASCII units)",
        "font_path": None,
    }
    logger.info("PDF font selected: Helvetica (ASCII fallback)")
    print("PDF font selected: Helvetica (ASCII fallback)")
    _REGISTERED_FONT_CACHE = info
    return info


def format_district_state_display(district_name, state_name):
    """
    Formats '<District>, <State>' without nested brackets.
    For the 10 Census 2001 Andhra Pradesh districts now in Telangana, returns
    '<District>, Telangana (Census 2001 boundary: Andhra Pradesh)'.
    If district and state names are identical (e.g. Delhi, Puducherry), prints the name once.
    """
    d_clean = (district_name or "").strip()
    s_clean = (state_name or "").strip()
    d_norm = d_clean.lower()
    s_norm = s_clean.lower()

    if d_norm in TELANGANA_DISTRICTS_FROM_AP_2001 and s_norm in ("andhra pradesh", "telangana", ""):
        return f"{d_clean}, Telangana (Census 2001 boundary: Andhra Pradesh)"
    if not s_clean or d_norm == s_norm:
        return d_clean or s_clean or "Unknown"
    return f"{d_clean}, {s_clean}"


def is_delhi_ncr_district(district_name, state_name=""):
    """Returns True only for Delhi-NCR districts."""
    d_norm = (district_name or "").strip().lower()
    s_norm = (state_name or "").strip().lower()
    if s_norm == "delhi":
        return True
    return d_norm in DELHI_NCR_DISTRICTS


def get_cpcb_health_advice(aqi):
    """
    Returns (category, impact_text, simple_advice) strictly from CPCB AQI categories.
    """
    if aqi is None:
        return (
            "No data",
            "No AQI value is available for this district.",
            "Check nearby monitoring stations when data becomes available.",
        )
    val = float(aqi)
    for lo, hi, cat, impact, advice in CPCB_HEALTH_BANDS:
        if lo <= val <= hi:
            return cat, impact, advice
    if val > 500:
        _, _, cat, impact, advice = CPCB_HEALTH_BANDS[-1]
        return cat, impact, advice
    _, _, cat, impact, advice = CPCB_HEALTH_BANDS[0]
    return cat, impact, advice


def _parse_ist_datetime(raw_ts):
    """Parses a reading timestamp string or datetime into a timezone-aware IST datetime, or None."""
    if raw_ts is None:
        return None
    if isinstance(raw_ts, datetime):
        if raw_ts.tzinfo is not None:
            return raw_ts.astimezone(IST_TZ)
        return raw_ts.replace(tzinfo=IST_TZ)
    s = str(raw_ts).strip()
    if not s or s.upper() == "N/A":
        return None
    if s.endswith("Z"):
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(IST_TZ)
        except ValueError:
            pass
    try:
        dt_iso = datetime.fromisoformat(s)
        if dt_iso.tzinfo is not None:
            return dt_iso.astimezone(IST_TZ)
        return dt_iso.replace(tzinfo=IST_TZ)
    except ValueError:
        pass
    s_no_ist = s[:-4].strip() if s.endswith(" IST") else s
    for fmt in ("%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M"):
        try:
            return datetime.strptime(s_no_ist, fmt).replace(tzinfo=IST_TZ)
        except ValueError:
            continue
    return None


def _format_ist_timestamp(raw_ts):
    """Formats a reading timestamp string or datetime into '<YYYY-MM-DD HH:MM> IST' or returns None."""
    dt = _parse_ist_datetime(raw_ts)
    if dt is not None:
        return dt.strftime("%Y-%m-%d %H:%M IST")
    if raw_ts is None:
        return None
    s = str(raw_ts).strip()
    if not s or s.upper() == "N/A":
        return None
    if "IST" in s or "UTC" in s:
        return s
    return f"{s} IST"


def _compute_snapshot_age_hours(reading_time, report_time):
    """Computes (report_time - reading_time) in hours rounded to 1 decimal in IST, or None."""
    rd_dt = _parse_ist_datetime(reading_time)
    if rd_dt is None:
        return None
    rp_dt = _parse_ist_datetime(report_time) or datetime.now(IST_TZ)
    diff_hours = (rp_dt - rd_dt).total_seconds() / 3600.0
    return round(max(0.0, diff_hours), 1)


def _format_weather_time(fetched_at):
    """Formats weather fetched_at timestamp clearly as IST or UTC."""
    if not fetched_at:
        return "not available"
    s = str(fetched_at).strip()
    if s.endswith("Z"):
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(IST_TZ)
            return dt.strftime("%Y-%m-%d %H:%M IST")
        except ValueError:
            return s
    if "UTC" in s:
        return s
    return f"{s} UTC"


def _format_data_source_block(tier, distance_km, station_count=None, source=None, farthest_distance_km=None):
    """
    Builds the transparent data source description for the PDF without listing station names.
    Keeps tier, station count, nearest distance, and (for IDW) farthest distance & >100 km note.
    """
    tier_str = str(tier or "").strip()
    dist_str = f"{float(distance_km):.1f} km" if distance_km is not None else "N/A"
    far_str = f" | Farthest station used: {float(farthest_distance_km):.1f} km" if farthest_distance_km is not None else ""
    far_val = farthest_distance_km if farthest_distance_km is not None else distance_km
    far_note = (
        " | One or more stations are more than 100 km away; their weight in the IDW value is small."
        if (far_val is not None and float(far_val) > 100.0)
        else ""
    )

    if tier_str.startswith("Measured"):
        m_cnt = re.search(r"\((\d+)\s+stations?\)", tier_str)
        tier_cnt = int(m_cnt.group(1)) if m_cnt else (1 if "1 station" in tier_str else None)
        if tier_cnt is not None and station_count is not None and tier_cnt != int(station_count):
            return (
                f"Tier: Measured | {tier_cnt} stations in the district | "
                f"{int(station_count)} used for the PM2.5 median | Nearest station to district centre: {dist_str}"
            )
        cnt_txt = f" | Stations: {int(station_count)}" if station_count is not None else ""
        return f"Tier: {tier_str}{cnt_txt} | Nearest station to district centre: {dist_str}"
    if tier_str == "Estimated":
        n_txt = f"{int(station_count)} nearest stations (IDW)" if station_count is not None else "nearest stations (IDW)"
        return f"Tier: Estimated | Stations used: {n_txt} | Nearest station to district centre: {dist_str}{far_str}{far_note}"
    if tier_str == "Low confidence":
        n_txt = f"{int(station_count)} nearest stations (IDW)" if station_count is not None else "nearest stations (IDW)"
        return (
            f"Tier: Low confidence | Low confidence: nearest station is more than 100 km away"
            f" | Stations used: {n_txt} | Nearest station to district centre: {dist_str}{far_str}{far_note}"
        )
    if tier_str == "No data":
        return "Tier: No data | No checked station within 250 km; no AQI value is given."
    if source:
        return str(source)
    cnt_txt = f" | Stations: {int(station_count)}" if station_count is not None else ""
    return f"Tier: {tier_str or 'Unknown'}{cnt_txt} | Nearest station to district centre: {dist_str}"


def _sanitize_no_realtime(text):
    """Ensures the phrase 'real-time' never appears in PDF text."""
    if not text:
        return ""
    s = str(text)
    for old, new in (
        ("Real-Time", "Hourly Snapshot"),
        ("Real-time", "Hourly snapshot"),
        ("real-time", "hourly snapshot"),
        ("Realtime", "Hourly snapshot"),
        ("realtime", "hourly snapshot"),
    ):
        s = s.replace(old, new)
    return s


def _draw_page_footer(canvas, doc, font_name):
    """Draws the single wrapped disclaimer footer bottom-centred inside page margins on every page."""
    canvas.saveState()
    footer_style = ParagraphStyle(
        "PageFooter",
        fontName=font_name,
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#64748B"),
        alignment=1,
    )
    p = Paragraph(FOOTER_TEXT, footer_style)
    _, h = p.wrapOn(canvas, FRAME_WIDTH, BOTTOM_MARGIN)
    y = max(8.0, (BOTTOM_MARGIN - h) / 2.0 - 4.0)
    p.drawOn(canvas, LEFT_MARGIN, y)
    canvas.restoreState()


def _split_station_names(nearest_station):
    """Splits a '; '-separated station string into a clean list of unique station names."""
    if not nearest_station:
        return []
    seen = set()
    out = []
    for part in str(nearest_station).split(";"):
        name = part.strip()
        if name and name.lower() != "none" and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def build_bulletin_content_spec(
    district_name,
    state_name,
    aqi,
    aqi_cat,
    pred_aqi,
    hcho_val,
    hcho_risk,
    source,
    directives,
    health_advisories,
    weather_info=None,
    root_cause_info=None,
    hcho_date=None,
    hcho_source=None,
    tier=None,
    nearest_station=None,
    distance_km=None,
    reading_time=None,
    snapshot_age_hours=None,
    pm25_measured=None,
    pm10_measured=None,
    pm_station_names=None,
    pm_distance_km=None,
    hcho_cache_status=None,
    use_ascii_units=False,
    report_time=None,
    pm25_count=None,
    pm10_count=None,
    pm_station_state=None,
    grap_stage=None,
    model_date=None,
    stations_used_list=None,
    neighbour_stations=None,
):
    """
    Builds structured, pure-text content specification for the PDF bulletin.
    Separated from ReportLab rendering so tests can verify content directly.
    """
    unit_pm = "ug/m3" if use_ascii_units else "\u00b5g/m\u00b3"
    unit_deg = "deg C" if use_ascii_units else "\u00b0C"
    unit_hcho = "mol/m2" if use_ascii_units else "mol/m\u00b2"

    state_display = format_district_state_display(district_name, state_name)
    now_dt = _parse_ist_datetime(report_time) or datetime.now(IST_TZ)
    generated_str = now_dt.strftime("%Y-%m-%d %H:%M IST")

    reading_ist = _format_ist_timestamp(reading_time)
    reading_line = f"Reading time: {reading_ist}" if reading_ist else "Reading time: not available"

    # Compute snapshot age at report time in IST (never reuse page-load age if reading_time is known)
    computed_age = _compute_snapshot_age_hours(reading_time, now_dt)
    effective_age = computed_age if computed_age is not None else snapshot_age_hours
    if effective_age is not None:
        age_val = float(effective_age)
        age_line = f"Snapshot age: {age_val:.1f} h at report time"
        if age_val > 24.0:
            age_warning = "OLD snapshot: the data is more than 24 hours old."
        elif age_val >= 3.0:
            age_warning = "STALE snapshot: 3 to 24 hours old."
        else:
            age_warning = ""
    else:
        age_line = "Snapshot age: not available"
        age_warning = ""

    # Station list & count
    if stations_used_list is None:
        stations_used_list = _split_station_names(pm_station_names or nearest_station)
    else:
        stations_used_list = [str(s).strip() for s in stations_used_list if str(s).strip()]

    tier_str = str(tier or "").strip()
    is_measured_tier = tier_str.startswith("Measured")
    is_multi_station_measured = is_measured_tier and (
        len(stations_used_list) > 1
        or (pm25_count is not None and pm25_count > 1)
        or (pm10_count is not None and pm10_count > 1)
        or ("stations)" in tier_str and "1 station" not in tier_str)
    )
    farthest_distance_km = None
    if is_measured_tier:
        station_count = len(stations_used_list) if stations_used_list else (1 if nearest_station else None)
    elif tier_str in ("Estimated", "Low confidence"):
        if neighbour_stations:
            station_count = len(neighbour_stations)
            nb_dists = [float(nb["distance_km"]) for nb in neighbour_stations if nb.get("distance_km") is not None]
            if nb_dists:
                farthest_distance_km = max(nb_dists)
        elif len(stations_used_list) > 1:
            station_count = len(stations_used_list)
        else:
            station_count = None
    else:
        station_count = None
    data_source_text = _format_data_source_block(
        tier,
        distance_km,
        station_count=station_count,
        source=source,
        farthest_distance_km=farthest_distance_km,
    )

    # AQI row
    aqi_val_text = f"{int(round(aqi))}" if aqi is not None else "No data (no value given)"
    aqi_class_text = f"{aqi_cat} | {reading_line} | {age_line}"

    # Model output row
    if pred_aqi is not None:
        pred_label = f"Model output for {model_date} (demo, 2024 data)" if model_date else "Model output (demo, 2024 data)"
        pred_val_text = f"{float(pred_aqi):.1f} AQI"
        pred_class_text = "Demo on 2024 data, not a forecast for today"
    else:
        pred_label = "Model output (demo, 2024 data)"
        pred_val_text = "No history available"
        pred_class_text = "Requires 2024 CAAQMS training history"

    # HCHO row
    hcho_date_label = hcho_date or "14-day mean"
    hcho_age_label = str(hcho_cache_status).strip() if hcho_cache_status else "Age not recorded"
    if hcho_val is not None:
        hcho_val_text = f"{float(hcho_val):.2e} {unit_hcho}"
        hcho_class_text = f"Date range: {hcho_date_label} | {hcho_age_label}"
        hcho_base_text = "Satellite mean, regional indicator, not validated"
    else:
        hcho_val_text = "Not available (no valid pass)"
        hcho_class_text = f"Date range: {hcho_date_label} | {hcho_age_label}"
        hcho_base_text = "Satellite mean, regional indicator, not validated"

    # PM2.5 and PM10 row (strictly measured values only; never AQI * constant)
    has_pm25 = pm25_measured is not None
    has_pm10 = pm10_measured is not None
    pm_base_text = f"CPCB 24-hr NAAQS: PM2.5 60 {unit_pm}, PM10 100 {unit_pm}"

    def _stn_word(cnt):
        return "1 station" if cnt == 1 else f"{cnt} stations"

    pm_shown_in_row = False
    if is_multi_station_measured:
        pm_row_title = "Measured particulate matter (district median)"
        if has_pm25 or has_pm10:
            parts = []
            if has_pm25:
                cnt_txt = f" (median of {_stn_word(pm25_count)})" if pm25_count is not None else ""
                parts.append(f"PM2.5: {float(pm25_measured):.1f} {unit_pm}{cnt_txt}")
            if has_pm10:
                cnt_txt = f" (median of {_stn_word(pm10_count)})" if pm10_count is not None else ""
                parts.append(f"PM10: {float(pm10_measured):.1f} {unit_pm}{cnt_txt}")
            pm_val_text = " | ".join(parts)
            pm_class_text = "District median of checked stations"
            if has_pm25 and has_pm10 and float(pm25_measured) > float(pm10_measured):
                pm_class_text += " | PM2.5 median is higher than PM10 median; the two medians may use different stations."
        else:
            pm_val_text = "PM2.5 and PM10: not available for this district"
            pm_class_text = "No measured particulate channel available"
    elif is_measured_tier:
        pm_row_title = "Measured particulate matter"
        if has_pm25 or has_pm10:
            parts = []
            if has_pm25:
                parts.append(f"PM2.5: {float(pm25_measured):.1f} {unit_pm}")
            if has_pm10:
                parts.append(f"PM10: {float(pm10_measured):.1f} {unit_pm}")
            pm_val_text = " | ".join(parts)
            st_lbl = (stations_used_list[0] if stations_used_list else None) or pm_station_names or nearest_station or "station"
            pm_dist_lbl = f"{float(pm_distance_km):.1f} km" if pm_distance_km is not None else (
                f"{float(distance_km):.1f} km" if distance_km is not None else "N/A"
            )
            pm_class_text = f"Measured at {st_lbl} ({pm_dist_lbl})"
            pm_shown_in_row = True
        else:
            pm_val_text = "PM2.5 and PM10: not available for this district"
            pm_class_text = "No measured particulate channel available"
    else:
        pm_row_title = "Nearest-station particulate matter (not inside this district)"
        if has_pm25 or has_pm10:
            parts = []
            if has_pm25:
                parts.append(f"PM2.5: {float(pm25_measured):.1f} {unit_pm}")
            if has_pm10:
                parts.append(f"PM10: {float(pm10_measured):.1f} {unit_pm}")
            pm_val_text = " | ".join(parts)
            st_lbl = pm_station_names or nearest_station or "station"
            pm_dist_lbl = f"{float(pm_distance_km):.1f} km" if pm_distance_km is not None else (
                f"{float(distance_km):.1f} km" if distance_km is not None else "N/A"
            )
            state_suffix = f", {pm_station_state}" if pm_station_state else ""
            pm_class_text = f"Measured at {st_lbl} ({pm_dist_lbl}{state_suffix})"
            pm_shown_in_row = True
        else:
            pm_val_text = "PM2.5 and PM10: not available for this district"
            pm_class_text = "No measured particulate channel available"

    telemetry_rows = [
        ["Observed Metric", "Telemetry Value", "Details & Timing", "Reference / Standard"],
        ["AQI (hourly reading, CO excluded)", aqi_val_text, aqi_class_text, "CPCB National Air Quality Index"],
        [pred_label, pred_val_text, pred_class_text, "15-City CAAQMS Sequence Demo"],
        ["HCHO Column Density", hcho_val_text, hcho_class_text, hcho_base_text],
        [pm_row_title, pm_val_text, pm_class_text, pm_base_text],
    ]

    if weather_info:
        if weather_info.get("status") == "unavailable":
            telemetry_rows.append([
                "Surface Wind Vector",
                "Weather not available",
                "Open-Meteo could not be reached",
                "Open-Meteo numerical weather",
            ])
            telemetry_rows.append([
                "Atmospheric Dispersion Index",
                "Weather not available",
                "Open-Meteo could not be reached",
                "Heuristic index (home-made, not validated)",
            ])
        else:
            wind_val = weather_info.get("wind_speed")
            wind_txt = f"{wind_val:.1f} km/h ({weather_info.get('wind_cardinal', 'N/A')})" if wind_val is not None else "Weather not available"
            disp_val = weather_info.get("dispersion_index")
            disp_txt = f"{disp_val:.1f} / 100" if disp_val is not None else "Weather not available"
            temp_val = weather_info.get("temperature")
            hum_val = weather_info.get("humidity")
            temp_txt = f"Temp: {temp_val:.1f} {unit_deg}" if temp_val is not None else "Temp: N/A"
            hum_txt = f"RH: {hum_val:.0f}%" if hum_val is not None else "RH: N/A"
            w_time_txt = _format_weather_time(weather_info.get("fetched_at"))
            telemetry_rows.append([
                "Surface Wind Vector",
                wind_txt,
                f"{weather_info.get('stagnation_risk', 'Normal')} | Observed: {w_time_txt}",
                f"{temp_txt} | {hum_txt}",
            ])
            telemetry_rows.append([
                "Atmospheric Dispersion Index",
                disp_txt,
                str(weather_info.get("dispersion_category", "Normal")),
                "Heuristic index (home-made, not validated)",
            ])

    # Section 2: General guidance only (no named places, no percentages)
    sec2_label = "General guidance for this type of area, not measured for this district"
    sec2_body = (
        "Urban and regional particulate levels commonly reflect a mix of local road dust, "
        "vehicular exhaust, domestic or biomass combustion, and regional background transport, "
        "modulated by surface wind speed and boundary-layer mixing."
    )

    # Section 3: Delhi-NCR GRAP only for NCR districts; otherwise CPCB Health Advice
    is_ncr = is_delhi_ncr_district(district_name, state_name)
    resolved_grap_stage = None
    if is_ncr:
        resolved_grap_stage = grap_stage or get_grap_stage_and_advisory(aqi)["stage"]
        stage_clean = re.sub(r"^GRAP\s+", "", str(resolved_grap_stage).strip(), flags=re.IGNORECASE)
        stage_clean = re.sub(r"\bPre-GRAP\b", "Pre-Stage", stage_clean, flags=re.IGNORECASE)
        grap_heading = f"3. REFERENCE: DELHI-NCR GRAP FRAMEWORK, {stage_clean.upper()}, NOT APPLICABLE NATIONWIDE"
    else:
        grap_heading = ""

    cpcb_cat, cpcb_impact, cpcb_advice = get_cpcb_health_advice(aqi)

    # Section 4: Stations Used (always print real station names when available)
    if tier_str in ("Estimated", "Low confidence"):
        if neighbour_stations:
            nb_parts = []
            for nb in neighbour_stations:
                st_n = str(nb.get("station", "")).strip()
                if not st_n:
                    continue
                d_km = nb.get("distance_km")
                st_st = str(nb.get("state", "") or "").strip()
                meta_bits = []
                if d_km is not None:
                    meta_bits.append(f"{float(d_km):.1f} km")
                if st_st:
                    meta_bits.append(st_st)
                nb_parts.append(f"{st_n} ({', '.join(meta_bits)})" if meta_bits else st_n)
            stations_section_text = "; ".join(nb_parts) if nb_parts else "Station names not available"
        elif stations_used_list:
            if len(stations_used_list) == 1 and distance_km is not None:
                st_st = f", {pm_station_state}" if pm_station_state else ""
                stations_section_text = f"{stations_used_list[0]} ({float(distance_km):.1f} km{st_st})"
            else:
                stations_section_text = "; ".join(stations_used_list)
        else:
            stations_section_text = "Station names not available"
    elif is_measured_tier:
        if stations_used_list:
            stations_section_text = "; ".join(stations_used_list)
        else:
            stations_section_text = "Station names not available"
    else:
        stations_section_text = "; ".join(stations_used_list) if stations_used_list else "Station names not available"

    telemetry_note = (
        "AQI and particulate matter come from the saved snapshot. "
        "Wind, temperature and the dispersion index were observed at report time."
    )

    # Sanitize all strings against 'real-time'
    telemetry_rows = [[_sanitize_no_realtime(cell) for cell in row] for row in telemetry_rows]

    return {
        "district_name": district_name,
        "state_display": state_display,
        "generated_str": generated_str,
        "reading_line": reading_line,
        "age_line": age_line,
        "age_warning": age_warning,
        "data_source_text": _sanitize_no_realtime(data_source_text),
        "telemetry_rows": telemetry_rows,
        "telemetry_note": telemetry_note,
        "sec2_label": sec2_label,
        "sec2_body": sec2_body,
        "is_ncr": is_ncr,
        "grap_stage": resolved_grap_stage,
        "grap_heading": _sanitize_no_realtime(grap_heading),
        "directives": [_sanitize_no_realtime(d) for d in (directives or [])] if is_ncr else [],
        "cpcb_cat": cpcb_cat,
        "cpcb_impact": cpcb_impact,
        "cpcb_advice": cpcb_advice,
        "stations_section_text": stations_section_text,
        "footer_text": FOOTER_TEXT,
    }


def extract_measured_pm_from_stations(
    stations_list=None,
    stations_df=None,
    nearest_station=None,
    tier=None,
    distance_km=None,
):
    """
    Extracts measured PM2.5 and PM10 (median for Measured polygon stations, or nearest station
    for IDW Estimated/Low confidence) without ever synthesizing values from AQI.
    Returns a dict with pm25_measured, pm10_measured, pm25_count, pm10_count,
    pm_station_names, pm_station_state, pm_distance_km, stations_used_list.
    """
    import math

    def _valid_num(v):
        if v is None:
            return None
        try:
            f = float(v)
            return None if math.isnan(f) or f < 0 else f
        except (TypeError, ValueError):
            return None

    def _median(vals):
        if not vals:
            return None
        s = sorted(vals)
        n = len(s)
        mid = n // 2
        return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0

    empty_res = {
        "pm25_measured": None,
        "pm10_measured": None,
        "pm25_count": None,
        "pm10_count": None,
        "pm_station_names": None,
        "pm_station_state": None,
        "pm_distance_km": None,
        "stations_used_list": _split_station_names(nearest_station),
        "neighbour_stations": None,
    }

    tier_str = str(tier or "")
    if tier_str == "No data":
        return empty_res

    def _lookup_df_pm(st_name):
        if stations_df is None or getattr(stations_df, "empty", True) or not st_name or "station" not in stations_df.columns:
            return None, None, None
        m = stations_df[stations_df["station"] == st_name]
        if m.empty:
            return None, None, None
        row = m.iloc[0]
        st_state = str(row.get("state", "") or "").strip() or None
        return _valid_num(row.get("pm25")), _valid_num(row.get("pm10")), st_state

    if stations_list:
        all_names = [str(s.get("station", "")).strip() for s in stations_list if s.get("station")]
        if tier_str.startswith("Measured"):
            pm25_vals = []
            pm10_vals = []
            for s in stations_list:
                p25 = _valid_num(s.get("pm25"))
                p10 = _valid_num(s.get("pm10"))
                if p25 is None and p10 is None:
                    p25, p10, _ = _lookup_df_pm(s.get("station"))
                if p25 is not None:
                    pm25_vals.append(p25)
                if p10 is not None:
                    pm10_vals.append(p10)
            st_names = nearest_station or "; ".join(all_names)
            return {
                "pm25_measured": _median(pm25_vals),
                "pm10_measured": _median(pm10_vals),
                "pm25_count": len(pm25_vals),
                "pm10_count": len(pm10_vals),
                "pm_station_names": st_names,
                "pm_station_state": stations_list[0].get("state"),
                "pm_distance_km": distance_km,
                "stations_used_list": all_names or _split_station_names(nearest_station),
                "neighbour_stations": None,
            }
        first = stations_list[0]
        p25 = _valid_num(first.get("pm25"))
        p10 = _valid_num(first.get("pm10"))
        st_state = first.get("state")
        if p25 is None and p10 is None:
            df_p25, df_p10, df_state = _lookup_df_pm(first.get("station"))
            p25 = df_p25
            p10 = df_p10
            st_state = st_state or df_state
        return {
            "pm25_measured": p25,
            "pm10_measured": p10,
            "pm25_count": 1 if p25 is not None else 0,
            "pm10_count": 1 if p10 is not None else 0,
            "pm_station_names": first.get("station") or nearest_station,
            "pm_station_state": st_state,
            "pm_distance_km": first.get("distance_km") if first.get("distance_km") is not None else distance_km,
            "stations_used_list": all_names or _split_station_names(nearest_station),
            "neighbour_stations": list(stations_list),
        }

    if stations_df is not None and not getattr(stations_df, "empty", True) and nearest_station:
        names = _split_station_names(nearest_station)
        if names and "station" in stations_df.columns:
            matched = stations_df[stations_df["station"].isin(names)]
            if not matched.empty:
                pm25_vals = [v for v in (_valid_num(x) for x in matched.get("pm25", [])) if v is not None]
                pm10_vals = [v for v in (_valid_num(x) for x in matched.get("pm10", [])) if v is not None]
                st_state = None
                if "state" in matched.columns:
                    states = [str(x).strip() for x in matched["state"].dropna().tolist() if str(x).strip()]
                    if states:
                        st_state = states[0]
                return {
                    "pm25_measured": _median(pm25_vals),
                    "pm10_measured": _median(pm10_vals),
                    "pm25_count": len(pm25_vals),
                    "pm10_count": len(pm10_vals),
                    "pm_station_names": nearest_station,
                    "pm_station_state": st_state,
                    "pm_distance_km": distance_km,
                    "stations_used_list": names,
                    "neighbour_stations": None,
                }

    return empty_res


def generate_district_pdf_bulletin(
    district_name,
    state_name,
    aqi,
    aqi_cat,
    pred_aqi,
    hcho_val,
    hcho_risk,
    source,
    directives,
    health_advisories,
    weather_info=None,
    root_cause_info=None,
    hcho_date=None,
    hcho_source=None,
    tier=None,
    nearest_station=None,
    distance_km=None,
    reading_time=None,
    snapshot_age_hours=None,
    pm25_measured=None,
    pm10_measured=None,
    pm_station_names=None,
    pm_distance_km=None,
    hcho_cache_status=None,
    stations_list=None,
    stations_df=None,
    pm25_count=None,
    pm10_count=None,
    pm_station_state=None,
    grap_stage=None,
    model_date=None,
    stations_used_list=None,
    report_time=None,
    neighbour_stations=None,
):
    """
    Creates a VayuDrishti Student Project Report PDF in-memory.
    Returns: bytes of the generated PDF document.
    """
    if pm25_measured is None and pm10_measured is None and (stations_list or stations_df is not None):
        extracted = extract_measured_pm_from_stations(
            stations_list=stations_list,
            stations_df=stations_df,
            nearest_station=nearest_station,
            tier=tier,
            distance_km=distance_km,
        )
        pm25_measured = extracted["pm25_measured"]
        pm10_measured = extracted["pm10_measured"]
        pm25_count = extracted["pm25_count"]
        pm10_count = extracted["pm10_count"]
        pm_station_names = extracted["pm_station_names"]
        pm_station_state = extracted["pm_station_state"]
        pm_distance_km = extracted["pm_distance_km"]
        if stations_used_list is None:
            stations_used_list = extracted["stations_used_list"]
        if neighbour_stations is None:
            neighbour_stations = extracted.get("neighbour_stations")
    elif neighbour_stations is None and stations_list and str(tier or "").strip() in ("Estimated", "Low confidence"):
        neighbour_stations = list(stations_list)

    font_info = register_pdf_fonts()
    spec = build_bulletin_content_spec(
        district_name=district_name,
        state_name=state_name,
        aqi=aqi,
        aqi_cat=aqi_cat,
        pred_aqi=pred_aqi,
        hcho_val=hcho_val,
        hcho_risk=hcho_risk,
        source=source,
        directives=directives,
        health_advisories=health_advisories,
        weather_info=weather_info,
        root_cause_info=root_cause_info,
        hcho_date=hcho_date,
        hcho_source=hcho_source,
        tier=tier,
        nearest_station=nearest_station,
        distance_km=distance_km,
        reading_time=reading_time,
        snapshot_age_hours=snapshot_age_hours,
        pm25_measured=pm25_measured,
        pm10_measured=pm10_measured,
        pm_station_names=pm_station_names,
        pm_distance_km=pm_distance_km,
        hcho_cache_status=hcho_cache_status,
        use_ascii_units=font_info["use_ascii_units"],
        report_time=report_time,
        pm25_count=pm25_count,
        pm10_count=pm10_count,
        pm_station_state=pm_station_state,
        grap_stage=grap_stage,
        model_date=model_date,
        stations_used_list=stations_used_list,
        neighbour_stations=neighbour_stations,
    )

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=PAGE_SIZE,
        leftMargin=LEFT_MARGIN,
        rightMargin=RIGHT_MARGIN,
        topMargin=TOP_MARGIN,
        bottomMargin=BOTTOM_MARGIN,
    )
    story = build_bulletin_story(spec, font_info, frame_width=doc.width, aqi=aqi)
    font_reg = font_info["regular"]
    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_page_footer(c, d, font_reg),
        onLaterPages=lambda c, d: _draw_page_footer(c, d, font_reg),
    )
    buf.seek(0)
    return buf.getvalue()


def build_bulletin_story(spec, font_info, frame_width=FRAME_WIDTH, aqi=None):
    """Builds the ReportLab story list from spec and font_info."""

    styles = getSampleStyleSheet()
    primary_color = colors.HexColor("#0B132B")
    accent_color = colors.HexColor("#0077B6")
    alert_color = (
        colors.HexColor("#D90429")
        if (aqi or 0) >= 300
        else colors.HexColor("#F77F00")
        if (aqi or 0) >= 200
        else colors.HexColor("#008000")
    )
    dark_gray = colors.HexColor("#333333")

    font_reg = font_info["regular"]
    font_bold = font_info["bold"]

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName=font_bold,
        fontSize=17,
        leading=21,
        textColor=primary_color,
        alignment=1,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName=font_bold,
        fontSize=9,
        leading=12,
        textColor=accent_color,
        alignment=1,
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=8.5,
        leading=11.5,
        textColor=dark_gray,
        wordWrap="CJK",
    )
    table_hdr_style = ParagraphStyle(
        "TblHdr",
        parent=styles["Normal"],
        fontName=font_bold,
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
    )
    table_cell_style = ParagraphStyle(
        "TblCell",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=8,
        leading=10.5,
        textColor=dark_gray,
    )
    table_val_alert_style = ParagraphStyle(
        "TblValAlert",
        parent=table_cell_style,
        fontName=font_bold,
        textColor=alert_color,
    )
    bullet_style = ParagraphStyle(
        "DocBullet",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=8.5,
        leading=12,
        textColor=dark_gray,
    )
    section_hdr_style = ParagraphStyle(
        "SecHdr",
        parent=styles["Heading2"],
        fontName=font_bold,
        fontSize=10.5,
        leading=14,
        textColor=primary_color,
    )

    small_station_style = ParagraphStyle(
        "StationsSmall",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=7.5,
        leading=10,
        textColor=dark_gray,
    )

    col_spec = get_table_column_widths(frame_width)
    story = []

    # 1. Header Banner
    story.append(Paragraph("BHARATIYA ANTARIKSH HACKATHON 2026 - STUDENT PROJECT", subtitle_style))
    story.append(Paragraph("VAYUDRISHTI STUDENT PROJECT REPORT", title_style))
    story.append(Paragraph("Academic Research Report - Not an Official Government Document", subtitle_style))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=2, color=primary_color, spaceBefore=4, spaceAfter=10))

    # 2. Metadata Table (Paragraph cells + frame-bounded widths)
    timing_html = f"{spec['reading_line']}<br/>{spec['age_line']}"
    if spec["age_warning"]:
        timing_html += f"<br/><b>{spec['age_warning']}</b>"

    meta_data = [
        [
            Paragraph("<b>Target District:</b>", body_style),
            Paragraph(f"<b>{spec['state_display']}</b>", body_style),
            Paragraph("<b>Report generated:</b>", body_style),
            Paragraph(spec["generated_str"], body_style),
        ],
        [
            Paragraph("<b>Data Source:</b>", body_style),
            Paragraph(spec["data_source_text"], body_style),
            Paragraph("<b>Snapshot Timing:</b>", body_style),
            Paragraph(timing_html, body_style),
        ],
    ]
    t_meta = Table(meta_data, colWidths=col_spec["meta"], splitByRow=1, splitInRow=1)
    t_meta.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 12))

    # 3. Core Telemetry Matrix
    story.append(Paragraph("1. OBSERVED ATMOSPHERIC AND SATELLITE METRICS (HOURLY SNAPSHOT)", section_hdr_style))
    story.append(Spacer(1, 6))

    telem_para_rows = []
    for r_idx, row in enumerate(spec["telemetry_rows"]):
        if r_idx == 0:
            telem_para_rows.append([Paragraph(cell, table_hdr_style) for cell in row])
        else:
            para_row = []
            for c_idx, cell in enumerate(row):
                st_use = table_val_alert_style if (r_idx == 1 and c_idx == 1) else table_cell_style
                para_row.append(Paragraph(cell, st_use))
            telem_para_rows.append(para_row)

    t_telem = Table(telem_para_rows, colWidths=col_spec["telemetry"], repeatRows=1, splitByRow=1, splitInRow=1)
    t_telem.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary_color),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#FAFAFA")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t_telem)
    story.append(Spacer(1, 4))
    story.append(Paragraph(spec["telemetry_note"], small_station_style))
    story.append(Spacer(1, 10))

    # 4. Section 2: General Area Guidance (no named places, no percentages)
    story.append(Paragraph("2. GENERAL AREA GUIDANCE", section_hdr_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<b>{spec['sec2_label']}</b>", bullet_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph(spec["sec2_body"], body_style))
    story.append(Spacer(1, 12))

    # 5. Section 3: GRAP (Delhi-NCR only) or Health advice for this AQI category (all others)
    if spec["is_ncr"]:
        story.append(Paragraph(spec["grap_heading"], section_hdr_style))
        story.append(Spacer(1, 4))
        story.append(Paragraph("For illustrative academic and research reference only:", body_style))
        story.append(Spacer(1, 4))
        for idx, d in enumerate(spec["directives"], 1):
            story.append(Paragraph(f"- <b>[Reference Action {idx}]</b> {d}", bullet_style))
            story.append(Spacer(1, 2))
        story.append(Spacer(1, 6))
        health_hdr = Paragraph("<b>Health advice for this AQI category</b>", body_style)
    else:
        health_hdr = Paragraph("3. HEALTH ADVICE FOR THIS AQI CATEGORY", section_hdr_style)

    health_block = KeepTogether([
        health_hdr,
        Spacer(1, 4),
        Paragraph(f"<b>CPCB Category:</b> {spec['cpcb_cat']}", body_style),
        Spacer(1, 2),
        Paragraph(f"<b>Health Impact:</b> {spec['cpcb_impact']}", bullet_style),
        Spacer(1, 2),
        Paragraph(f"<b>Guidance:</b> {spec['cpcb_advice']}", bullet_style),
    ])
    story.append(health_block)
    story.append(Spacer(1, 12))

    # 6. Section 4: Stations Used (printed once in one wrapped paragraph)
    story.append(Paragraph("4. STATIONS USED", section_hdr_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph(spec["stations_section_text"], small_station_style))
    return story
