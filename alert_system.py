"""
alert_system.py
VayuDrishti Automated Atmospheric Sentinel & Incident Warning Pipeline.

Alert criteria:
1. Alerts require a DISTRICT MEDIAN of at least TWO stations that passed automated checks inside the district polygon.
2. Excludes 'Unverified' stations (PM channels disagree with ratio > 1.50 or spatial outlier).
3. Readings under 3 hours old.
4. No pollutant value above top CPCB breakpoint ceiling.
5. 24-hour cooldown per district/station unless AQI rose by 50+.
6. Supports --dry-run simulation mode without network transmission.
7. Schema includes review_status column for data governance and historical audits.
"""

import os
import sys
import sqlite3
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from shapely.geometry import shape, Point

load_dotenv()

# Import data fetcher and validation rules
from cpcb_live_api import fetch_live_cpcb_stations, CPCB_CEILINGS
from district_idw_engine import (
    load_india_districts_geojson,
    extract_all_districts_from_geojson,
    compute_station_neighbor_anomalies,
    classify_station_qa_label,
    assign_station_districts,
    parse_operator
)

DB_PATH = os.path.join("data", "alerts_history.db")
CSV_PATH = os.path.join("data", "alerts_history.csv")
DRY_RUN_CSV_PATH = os.path.join("data", "dry_run_history.csv")

def init_alert_db():
    """Initializes SQLite alerts and dry_run_log database tables if they don't exist, and ensures review_status column exists."""
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            district_or_station TEXT,
            city TEXT,
            state TEXT,
            aqi REAL,
            source TEXT,
            pollutants_info TEXT,
            email_status TEXT,
            review_status TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS dry_run_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_alert_id INTEGER,
            timestamp TEXT,
            district_or_station TEXT,
            city TEXT,
            state TEXT,
            aqi REAL,
            source TEXT,
            pollutants_info TEXT,
            email_status TEXT,
            review_status TEXT
        )
    """)
    # Check if review_status column exists in alerts
    cursor.execute("PRAGMA table_info(alerts)")
    cols = [c[1] for c in cursor.fetchall()]
    if "review_status" not in cols:
        cursor.execute("ALTER TABLE alerts ADD COLUMN review_status TEXT")
    conn.commit()
    conn.close()

def parse_station_datetime(ts_str):
    """Parses station timestamp strings across standard CPCB formats."""
    if not ts_str or str(ts_str).strip() in ["N/A", "None", ""]:
        return None
    ts_str = str(ts_str).strip()
    formats = [
        "%d-%m-%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S"
    ]
    for fmt in formats:
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            continue
    return None

def is_reading_under_3_hours(ts_str, ref_time=None, max_age_hours=3.0):
    """Returns True if reading timestamp is strictly under 3 hours old relative to reference time."""
    dt = parse_station_datetime(ts_str)
    if dt is None:
        return False
    ref = ref_time if ref_time is not None else datetime.now()
    age_hours = (ref - dt).total_seconds() / 3600.0
    return 0.0 <= age_hours < float(max_age_hours)

def check_alert_cooldown(target_name, current_aqi, cooldown_hours=24, state=None, statuses=("Sent", "Pending")):
    """
    Cooldown rule: Do not alert the same district/station again within 24 hours
    unless its AQI rose by 50 or more.
    Returns: (can_alert: bool, reason: str, last_aqi: float or None)
    """
    status_list = list(statuses) if statuses is not None else ["Sent", "Pending"]
    if not status_list:
        return True, "No recent alert sent within 24h", None

    init_alert_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cutoff_time = (datetime.now() - timedelta(hours=cooldown_hours)).strftime("%Y-%m-%d %H:%M:%S")
    prefix = f"{target_name} ("
    placeholders = ", ".join("?" for _ in status_list)
    params = [target_name, len(prefix), prefix, cutoff_time, *status_list]

    state_clause = ""
    if state is not None and str(state).strip():
        state_clause = " AND (state IS NULL OR TRIM(state) = '' OR LOWER(TRIM(state)) = ?)"
        params.append(str(state).strip().lower())

    cursor.execute(f"""
        SELECT aqi, timestamp, email_status FROM alerts
        WHERE (district_or_station = ? OR substr(district_or_station, 1, ?) = ?)
          AND timestamp >= ? AND email_status IN ({placeholders}){state_clause}
        ORDER BY id DESC LIMIT 1
    """, tuple(params))

    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return True, "No recent alert sent within 24h", None
        
    last_aqi, last_ts, _ = row
    aqi_rise = current_aqi - last_aqi
    if aqi_rise >= 50.0:
        return True, f"AQI spiked by +{aqi_rise:.1f} (>= 50 point rise)", last_aqi
    else:
        return False, f"Cooldown active: Alerted at {last_ts} with AQI={last_aqi:.0f} (rise: +{aqi_rise:.1f} < 50)", last_aqi

def log_alert_entry(district_or_station, city, state, aqi, source, pollutants_info="", email_status="Pending", review_status="Auto-checked"):
    """Logs an alert record to SQLite and persistent CSV with review_status (default: Auto-checked)."""
    init_alert_db()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO alerts (timestamp, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (ts, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status))
    row_id = cursor.lastrowid
    conn.commit()
    conn.close()

    # Also append to persistent CSV
    alert_row = pd.DataFrame([{
        "id": row_id,
        "timestamp": ts,
        "district_or_station": district_or_station,
        "city": city,
        "state": state,
        "aqi": aqi,
        "source": source,
        "pollutants_info": pollutants_info,
        "email_status": email_status,
        "review_status": review_status
    }])
    if os.path.exists(CSV_PATH):
        alert_row.to_csv(CSV_PATH, mode='a', header=False, index=False)
    else:
        alert_row.to_csv(CSV_PATH, mode='w', header=True, index=False)

    return row_id

def log_dry_run_entry(district_or_station, city, state, aqi, source, pollutants_info="", email_status="Dry Run", review_status="Auto-checked"):
    """Logs a dry-run evaluation to dry_run_log table in SQLite and persistent CSV without touching alerts table."""
    init_alert_db()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO dry_run_log (timestamp, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (ts, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status))
    row_id = cursor.lastrowid
    conn.commit()
    conn.close()

    # Also append to persistent CSV
    dry_row = pd.DataFrame([{
        "id": row_id,
        "timestamp": ts,
        "district_or_station": district_or_station,
        "city": city,
        "state": state,
        "aqi": aqi,
        "source": source,
        "pollutants_info": pollutants_info,
        "email_status": email_status,
        "review_status": review_status
    }])
    if os.path.exists(DRY_RUN_CSV_PATH):
        dry_row.to_csv(DRY_RUN_CSV_PATH, mode='a', header=False, index=False)
    else:
        dry_row.to_csv(DRY_RUN_CSV_PATH, mode='w', header=True, index=False)

    return row_id

def get_alert_history(limit=100):
    """Retrieves the most recent alerts from the SQLite database."""
    init_alert_db()
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(f"SELECT * FROM alerts ORDER BY id DESC LIMIT {int(limit)}", conn)
    except Exception:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df

def log_alert(district_or_station, city, state, aqi, source, pollutants_info="", email_status="Pending", review_status="Auto-checked"):
    """Helper alias for log_alert_entry."""
    return log_alert_entry(district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status)

def update_alert_email_status(alert_ids, status):
    """Updates email_status in SQLite from Pending to Sent or Failed."""
    if not alert_ids:
        return
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    placeholders = ",".join("?" for _ in alert_ids)
    cursor.execute(f"UPDATE alerts SET email_status = ? WHERE id IN ({placeholders})", [status] + list(alert_ids))
    conn.commit()
    conn.close()

def generate_district_digest_email(qualifying_districts, total_qualifying_stations, watch_districts=None):
    """Constructs a consolidated HTML and plain text digest email for qualifying districts and watch-list districts."""
    threshold = float(os.getenv("ALERT_AQI_THRESHOLD", 300))
    subject = f"[VayuDrishti Digest Alert] {len(qualifying_districts)} Districts Crossed Severe AQI Threshold (District Median AQI >= {threshold:.0f})"
    watch_districts = watch_districts or []
    
    plain_text = "=" * 80 + "\n"
    plain_text += "VAYUDRISHTI SEVERE AIR QUALITY WARNING DIGEST (CO EXCLUDED)\n"
    plain_text += "=" * 80 + "\n"
    plain_text += f"Alert Trigger Rule: District median of at least 2 stations that passed automated checks >= {threshold:.0f}\n"
    plain_text += f"Qualifying Districts (Triggered): {len(qualifying_districts)}\n"
    plain_text += f"Total Qualifying Stations:        {total_qualifying_stations}\n"
    plain_text += f"Watch-List Single-Station Districts: {len(watch_districts)} (No email trigger)\n"
    plain_text += "-" * 80 + "\n"
    plain_text += f"{'#':<3} | {'District':<26} | {'State':<18} | {'Median AQI':>10} | {'Checked Stns':>13}\n"
    plain_text += "-" * 80 + "\n"
    for idx, d in enumerate(qualifying_districts, 1):
        plain_text += f"{idx:<3} | {d['district']:<26} | {d['state']:<18} | {d['median_aqi']:>10.0f} | {d['station_count']:>13}\n"
    plain_text += "=" * 80 + "\n\n"
    
    if watch_districts:
        plain_text += "WATCH LIST: SINGLE-STATION DISTRICTS (AQI >= 300, WATCH ONLY — NO EMAIL TRIGGER)\n"
        plain_text += "Note: Single station that passed automated checks inside district polygon. Requires >= 2 stations for alert trigger.\n"
        plain_text += "-" * 80 + "\n"
        plain_text += f"{'#':<3} | {'District':<42} | {'State':<18} | {'AQI':>5} | {'Station Name'}\n"
        plain_text += "-" * 95 + "\n"
        for idx, w in enumerate(watch_districts, 1):
            plain_text += f"{idx:<3} | {w['district']:<42} | {w['state']:<18} | {w['aqi']:>5.0f} | {w['station']}\n"
        plain_text += "=" * 95 + "\n\n"

    plain_text += "DETAILED STATION TELEMETRY PER QUALIFYING DISTRICT:\n"
    plain_text += "-" * 80 + "\n"
    for d in qualifying_districts:
        plain_text += f"\n>>> District: {d['district']}, {d['state']} (Median AQI: {d['median_aqi']:.0f}, {d['station_count']} stations):\n"
        for st in d["stations"]:
            plain_text += f"    * {st['station']}: AQI = {st['aqi']:.0f} | PM2.5: {st.get('pm25', 'N/A')} | PM10: {st.get('pm10', 'N/A')} | Time: {st.get('timestamp')}\n"
            
    html_body = f"""
    <html>
    <body style="font-family: Arial, sans-serif; color: #111; line-height: 1.5;">
        <h2 style="color: #D32F2F;">VayuDrishti Severe Air Quality District Digest</h2>
        <p>The following <b>{len(qualifying_districts)}</b> administrative districts have crossed the critical threshold (<b>District Median AQI &gt;= {threshold:.0f}</b>) based on <b>at least 2 continuous monitoring stations that passed automated checks</b> inside each district polygon (CO excluded):</p>
        <table border="1" cellpadding="8" cellspacing="0" style="border-collapse: collapse; width: 100%; font-size: 13px;">
            <tr style="background-color: #B71C1C; color: white; text-align: left;">
                <th>#</th>
                <th>District</th>
                <th>State</th>
                <th>District Median AQI</th>
                <th>Stations (passed checks)</th>
            </tr>
    """
    for idx, d in enumerate(qualifying_districts, 1):
        html_body += f"""
            <tr>
                <td><b>{idx}</b></td>
                <td><b>{d['district']}</b></td>
                <td>{d['state']}</td>
                <td style="color: #D32F2F; font-weight: bold; font-size: 15px;">{d['median_aqi']:.0f}</td>
                <td>{d['station_count']} station{'s' if d['station_count'] > 1 else ''} (passed checks)</td>
            </tr>
        """
    html_body += """
        </table>
    """

    if watch_districts:
        html_body += f"""
        <h3 style="color: #E65100; margin-top: 25px;">⚠️ Watch List: Single-Station Districts (AQI &gt;= {threshold:.0f}, No Email Trigger)</h3>
        <p style="font-size: 12px; color: #555;">These districts have only 1 station that passed automated checks reporting severe AQI. Per VayuDrishti sentinel policy, automated alerting requires at least 2 stations that passed automated checks within the district polygon.</p>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse: collapse; width: 100%; font-size: 12px;">
            <tr style="background-color: #EF6C00; color: white; text-align: left;">
                <th>#</th>
                <th>District</th>
                <th>State</th>
                <th>AQI</th>
                <th>Station</th>
            </tr>
        """
        for idx, w in enumerate(watch_districts, 1):
            html_body += f"""
            <tr>
                <td>{idx}</td>
                <td><b>{w['district']}</b></td>
                <td>{w['state']}</td>
                <td style="font-weight: bold; color: #E65100;">{w['aqi']:.0f}</td>
                <td>{w['station']}</td>
            </tr>
            """
        html_body += "</table>"

    html_body += """
        <p style="margin-top: 20px; font-size: 12px; color: #666;">
            <b>Automated Sentinel Pipeline:</b> VayuDrishti Atmospheric Warning System.<br>
            All reported values are hourly instant AQI readings from CPCB CAAQMS stations that passed automated checks (CO excluded), using NAQI sub-index rules with district median aggregation.
        </p>
    </body>
    </html>
    """
    return subject, plain_text, html_body

def send_smtp_alert_email(qualifying_districts, total_qualifying_stations):
    """Sends one consolidated digest email notification via SMTP for qualifying districts."""
    smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", 587))
    sender_email = os.getenv("SMTP_SENDER_EMAIL", "").strip()
    sender_password = os.getenv("SMTP_SENDER_PASSWORD", "").strip()
    recipient_emails = os.getenv("ALERT_RECIPIENT_EMAILS", "").strip()

    if not sender_email or not sender_password or not recipient_emails:
        return False, "SMTP credentials or recipient emails not configured."

    recipients_list = [e.strip() for e in recipient_emails.split(",") if e.strip()]
    if not recipients_list:
        return False, "No valid recipient email addresses found."

    subject, plain_text, html_body = generate_district_digest_email(qualifying_districts, total_qualifying_stations)

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = ", ".join(recipients_list)
    msg.attach(MIMEText(plain_text, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    try:
        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, recipients_list, msg.as_string())
        server.quit()
        return True, f"Consolidated digest email sent successfully to {len(recipients_list)} recipient(s)."
    except Exception as e:
        return False, f"SMTP Error: {str(e)}"

def evaluate_alert_candidates(
    stations_df,
    districts_list,
    flagged_station_names=None,
    ref_time=None,
    threshold=300.0,
    max_age_hours=3.0,
):
    """
    Pure function evaluating alert and watch-list candidates from station readings.
    Rules:
      - Excludes flagged / Unverified stations (ratio > 1.50 or spatial outlier).
      - Requires reading age strictly under max_age_hours (default 3 hours) relative to ref_time.
      - Excludes stations with any pollutant outside CPCB_CEILINGS.
      - Uses assign_station_districts (Measured stations inside district polygons only).
      - alerts: district median of >= 2 checked stations at AQI >= threshold.
      - watch: single-station districts at AQI >= threshold.
    Returns:
      (alerts_list, watch_list)
    """
    if stations_df is None or stations_df.empty or not districts_list:
        return [], []

    eval_ref = ref_time if ref_time is not None else datetime.now()
    if flagged_station_names is None:
        robust_res = compute_station_neighbor_anomalies(
            stations_df, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
        )
        flagged_set = set(r["station"] for r in robust_res["flagged"])
    else:
        flagged_set = set(str(x).strip() for x in flagged_station_names)

    verified_stations = []
    for _, s in stations_df.iterrows():
        st_name = str(s.get("station", "Unknown Station")).strip()
        if st_name in flagged_set:
            continue
        qa_label = classify_station_qa_label(s, robust_flagged_set=flagged_set)
        if qa_label == "Unverified":
            continue
        if not is_reading_under_3_hours(s.get("timestamp"), ref_time=eval_ref, max_age_hours=max_age_hours):
            continue

        pollutants_suspect = False
        for p_col, ceiling in [
            ("pm25", CPCB_CEILINGS["PM2.5"]),
            ("pm10", CPCB_CEILINGS["PM10"]),
            ("no2", CPCB_CEILINGS["NO2"]),
            ("so2", CPCB_CEILINGS["SO2"]),
            ("nh3", CPCB_CEILINGS.get("NH3", 1000.0)),
            ("ozone", CPCB_CEILINGS.get("OZONE", 1000.0)),
        ]:
            p_val = s.get(p_col)
            if p_val is not None and not pd.isna(p_val):
                if float(p_val) < 0 or float(p_val) > ceiling:
                    pollutants_suspect = True
                    break
        if pollutants_suspect:
            continue

        verified_stations.append(s.to_dict())

    if not verified_stations:
        return [], []

    df_verified = pd.DataFrame(verified_stations)
    station_to_district, _ = assign_station_districts(districts_list, df_verified)

    district_stations = {}
    for st_dict in verified_stations:
        st_name = str(st_dict.get("station", "")).strip()
        assigned = station_to_district.get(st_name)
        if not assigned:
            continue
        district_stations.setdefault(assigned, []).append(st_dict)

    alerts_list = []
    watch_list = []

    for (dist_name, st_name), inside in district_stations.items():
        pm25_inside = [
            s for s in inside
            if s.get("pm25") is not None and not pd.isna(s.get("pm25")) and float(s.get("pm25")) >= 0
        ]
        calc_stations = pm25_inside if pm25_inside else inside
        median_aqi = round(float(np.median([float(s["aqi"]) for s in calc_stations])))

        if median_aqi >= float(threshold):
            if len(calc_stations) >= 2:
                alerts_list.append({
                    "district": dist_name,
                    "state": st_name,
                    "median_aqi": median_aqi,
                    "station_count": len(calc_stations),
                    "stations": calc_stations,
                })
            else:
                watch_list.append({
                    "district": dist_name,
                    "state": st_name,
                    "aqi": median_aqi,
                    "station": calc_stations[0].get("station", "Unknown Station"),
                    "pm25": calc_stations[0].get("pm25"),
                    "pm10": calc_stations[0].get("pm10"),
                    "timestamp": calc_stations[0].get("timestamp"),
                })

    alerts_list.sort(key=lambda x: x["median_aqi"], reverse=True)
    watch_list.sort(key=lambda x: x["aqi"], reverse=True)
    return alerts_list, watch_list


def run_alert_check(dry_run=False):
    """
    Main alert checking sentinel engine:
    1. Alert requires a DISTRICT MEDIAN of at least TWO stations that passed automated checks inside the district polygon.
    2. Excludes 'Unverified' stations (PM channels disagree with ratio > 1.50 or spatial outlier).
    3. Readings must be fresh (< 3 hours old). In dry-run evaluation on cached snapshots,
       evaluates freshness relative to the snapshot capture timestamp.
    4. No pollutant value above top CPCB breakpoint ceiling.
    5. 24-hour cooldown per district unless AQI rose by 50+.
    6. Dry-run mode: prints consolidated digest email to console without network transmission.
    7. Live mode: sends one consolidated digest email via SMTP.
    """
    threshold = float(os.getenv("ALERT_AQI_THRESHOLD", 300))
    mode_str = "[DRY-RUN MODE]" if dry_run else "[LIVE TRANSMISSION MODE]"
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {mode_str} Running VayuDrishti Alert Check (Threshold: District Median AQI >= {threshold:.0f})...")
    
    df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
    if df_stations is None or df_stations.empty:
        print(f"[{datetime.now()}] Could not pull live data.gov.in stations: {msg}")
        return

    # Check reference time for freshness evaluation
    station_dts = [parse_station_datetime(s.get("timestamp")) for _, s in df_stations.iterrows()]
    valid_dts = [t for t in station_dts if t is not None]
    max_feed_time = max(valid_dts) if valid_dts else None
    
    # If snapshot is older than 3 hours from now and dry-run is requested, benchmark against snapshot timestamp
    if dry_run and max_feed_time and (datetime.now() - max_feed_time).total_seconds() > 3 * 3600:
        ref_time = max_feed_time
        print(f"  Note: Benchmark snapshot timestamp used for dry-run evaluation: {ref_time}")
    else:
        ref_time = datetime.now()

    # 1. Compute robust spatial outliers on PM2.5
    robust_res = compute_station_neighbor_anomalies(
        df_stations, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
    )
    robust_flagged_set = set(r["station"] for r in robust_res["flagged"])

    unverified_count = sum(
        1 for _, s in df_stations.iterrows()
        if classify_station_qa_label(s, robust_flagged_set=robust_flagged_set) == "Unverified"
    )

    # 2 & 3. Shared station QA, freshness (<3h), polygon assignment, and district evaluation
    geojson = load_india_districts_geojson()
    districts = extract_all_districts_from_geojson(geojson)
    candidate_alerts, watch_districts = evaluate_alert_candidates(
        df_stations,
        districts,
        flagged_station_names=robust_flagged_set,
        ref_time=ref_time,
        threshold=threshold,
        max_age_hours=3.0,
    )

    print(f"Total live stations evaluated:            {len(df_stations)}")
    print(f"Stations skipped because Unverified:      {unverified_count}")

    qualifying_districts = []
    qualifying_stations = []
    alert_ids_created = []

    for cand in candidate_alerts:
        dist_name = cand["district"]
        st_name = cand["state"]
        median_aqi = cand["median_aqi"]
        calc_stations = cand["stations"]
        target_key = f"{dist_name} District"
        can_alert, cooldown_reason, last_aqi = check_alert_cooldown(
            target_key, median_aqi, cooldown_hours=24, state=st_name
        )
        if not can_alert:
            print(f"Skipping {dist_name}, {st_name}: {cooldown_reason}")
            continue

        qualifying_districts.append(cand)
        for st in calc_stations:
            qualifying_stations.append(st)

        # Log to appropriate table: dry_run_log if dry-run, else alerts table
        if dry_run:
            row_id = log_dry_run_entry(
                district_or_station=target_key,
                city=dist_name,
                state=st_name,
                aqi=median_aqi,
                source=f"District Polygon Median ({len(calc_stations)} stations passed checks)",
                pollutants_info=f"Stations: {', '.join([s['station'] for s in calc_stations])}",
                email_status="Dry Run",
                review_status="Auto-checked"
            )
        else:
            row_id = log_alert_entry(
                district_or_station=target_key,
                city=dist_name,
                state=st_name,
                aqi=median_aqi,
                source=f"District Polygon Median ({len(calc_stations)} stations passed checks)",
                pollutants_info=f"Stations: {', '.join([s['station'] for s in calc_stations])}",
                email_status="Pending",
                review_status="Auto-checked"
            )
        alert_ids_created.append(row_id)

    # Sort qualifying and watch districts descending by AQI
    qualifying_districts.sort(key=lambda x: x["median_aqi"], reverse=True)
    watch_districts.sort(key=lambda x: x["aqi"], reverse=True)
    total_qualifying_stations = len(qualifying_stations)

    print(f"\nDistricts qualifying for alert (>= 2 stations that passed automated checks, Median AQI >= {threshold:.0f}): {len(qualifying_districts)}")
    print(f"Total stations in qualifying districts:   {total_qualifying_stations}")
    print(f"Watch-list single-station districts (AQI >= {threshold:.0f}, no email): {len(watch_districts)}")

    if qualifying_districts:
        subject, plain_text, html_body = generate_district_digest_email(
            qualifying_districts, total_qualifying_stations, watch_districts=watch_districts
        )
        if dry_run:
            print("\n" + plain_text)
            print(f"Logged {len(alert_ids_created)} dry-run record(s) to 'dry_run_log' table (alerts table untouched).")
        else:
            sent_ok, email_msg = send_smtp_alert_email(qualifying_districts, total_qualifying_stations)
            print(f"[{datetime.now()}] Email notification result: {email_msg}")
            status_to_set = "Sent" if sent_ok else "Failed"
            update_alert_email_status(alert_ids_created, status_to_set)
            print(f"Updated {len(alert_ids_created)} alert record(s) status to '{status_to_set}'.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VayuDrishti Atmospheric Alert Sentinel")
    parser.add_argument("--dry-run", action="store_true", help="Execute alert check in simulation mode without sending emails")
    args = parser.parse_args()

    env_dry = os.getenv("DRY_RUN")
    if env_dry is not None and env_dry.strip().lower() in ("true", "false"):
        dry_run = env_dry.strip().lower() == "true"
    else:
        dry_run = args.dry_run

    run_alert_check(dry_run=dry_run)
