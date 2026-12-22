"""
scripts/report_prompt10_full_diagnostics.py
Comprehensive diagnostic and verification script for Prompt 10 deliverables:
1. 4-tier QA labels distribution across all live stations.
2. 594-District spatial aggregation: 'Measured' (>= 1 verified inside polygon) vs 'Estimated' (IDW).
3. SHA-256 and cell-by-cell reconstruction of daily_master_15city.csv from hourly_master.csv.
4. Alert system dry-run: qualifying count, skipped unverified count, and complete digest text.
5. SQLite and CSV alerts table audit (review_status column, alerts 1 & 2 restoration).
6. Wording audit ('PM channels disagree').
"""

import os
import sys
import hashlib
import sqlite3
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cpcb_live_api import fetch_live_cpcb_stations
from district_idw_engine import (
    load_india_districts_geojson,
    extract_all_districts_from_geojson,
    compute_district_value,
    compute_station_neighbor_anomalies,
    compute_physical_consistency_anomalies,
    classify_station_qa_label,
    compute_all_station_qa_labels,
    GEOJSON_BOUNDARY_VINTAGE
)
from alert_system import run_alert_check, DB_PATH, CSV_PATH

def run_diagnostics():
    print("=" * 90)
    print("VAYUDRISHTI SYSTEM DIAGNOSTIC REPORT -- PROMPT 10 DELIVERABLES")
    print("=" * 90)

    # -------------------------------------------------------------
    # 1. 4-Tier Station QA Labels
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print("1. LIVE CAAQMS STATION QA LABELS (4-TIER HIERARCHY)")
    print("=" * 90)
    df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
    print(f"Fetch Status:     {status}")
    print(f"Total Stations:   {len(df_stations)}")
    print(f"Records Lineage:  {df_stations.attrs.get('records_fetched', 'N/A')} of {df_stations.attrs.get('total_records', 'N/A')}")

    robust_res = compute_station_neighbor_anomalies(
        df_stations, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
    )
    robust_flagged_set = set(r["station"] for r in robust_res["flagged"])
    print(f"Spatial Outliers (|Z| > 3.0 & |diff| >= 30 µg/m³): {len(robust_flagged_set)}")

    df_tagged, qa_counts = compute_all_station_qa_labels(df_stations, robust_flagged_set=robust_flagged_set)

    print("\n--- QA Classification Breakdown across all 434 stations ---")
    for lbl in ["Passed all checks", "Unchecked (single PM channel)", "Caution", "Unverified"]:
        cnt = qa_counts.get(lbl, 0)
        pct = (cnt / len(df_stations)) * 100.0
        print(f"  * {lbl:<32}: {cnt:>3} stations ({pct:>5.1f}%)")

    unverified_stations = df_tagged[df_tagged["qa_label"] == "Unverified"]
    print(f"\nUnverified Stations Excluded from District Aggregation: {len(unverified_stations)}")

    # -------------------------------------------------------------
    # 2. District Aggregation: Measured (Inside Polygon) vs Estimated (IDW)
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print("2. 594-DISTRICT TIER COUNTS & RANKINGS (POLYGON MEASURED vs IDW ESTIMATED)")
    print("=" * 90)
    geojson = load_india_districts_geojson()
    districts = extract_all_districts_from_geojson(geojson)
    print(f"Districts Boundary Vintage: {GEOJSON_BOUNDARY_VINTAGE} ({len(districts)} districts)")

    unverified_set = set(unverified_stations["station"])

    results = []
    for d in districts:
        aqi_val, tier, nearest_st, dist_km, st_ts, calc_stns, method = compute_district_value(
            district_dict=d,
            stations_df=df_stations,
            k_nearest=3,
            flagged_station_names=unverified_set
        )
        results.append({
            "district": d["district"],
            "state": d["state"],
            "aqi": aqi_val,
            "tier": tier,
            "method": method,
            "station_count": len(calc_stns) if method.startswith("Polygon") else (3 if tier != "No data" else 0),
            "nearest_station": nearest_st,
            "distance_km": dist_km
        })

    df_dist = pd.DataFrame(results)
    is_measured = df_dist["tier"].str.startswith("Measured")
    tier_counts = {
        "Measured": int(is_measured.sum()),
        "Estimated": int((df_dist["tier"] == "Estimated").sum()),
        "Low confidence": int((df_dist["tier"] == "Low confidence").sum()),
        "No data": int((df_dist["tier"] == "No data").sum()),
        "Total Ranked (Measured + Estimated)": int(is_measured.sum() + (df_dist["tier"] == "Estimated").sum())
    }

    print("\n--- 594-District Tier Distribution ---")
    for k, v in tier_counts.items():
        print(f"  {k:<36}: {v}")

    ranked_mask = is_measured | (df_dist["tier"] == "Estimated")
    df_top10 = df_dist[ranked_mask].sort_values("aqi", ascending=False).head(10).reset_index(drop=True)

    print("\n--- Top 10 Ranked Districts (Measured + Estimated) ---")
    print(f"{'#':<3} | {'District':<24} | {'State':<18} | {'AQI':>4} | {'Tier':<22} | {'Method':<32} | {'Nearest Station / Dist'}")
    print("-" * 125)
    for idx, r in df_top10.iterrows():
        st_dist_str = f"{r['nearest_station'][:30]} ({r['distance_km']} km)"
        print(f"{idx+1:<3} | {r['district']:<24} | {r['state']:<18} | {r['aqi']:>4.0f} | {r['tier']:<22} | {r['method']:<32} | {st_dist_str}")

    # -------------------------------------------------------------
    # 3. Hourly Master Telemetry & Rebuild Lineage
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print("3. HOURLY MASTER SHA-256 & DAILY MASTER REBUILD AUDIT")
    print("=" * 90)
    hourly_path = os.path.join("data", "hourly_master.csv")
    with open(hourly_path, "rb") as f:
        sha256_hash = hashlib.sha256(f.read()).hexdigest()
    print(f"File Path:                {hourly_path}")
    print(f"File Size:                {os.path.getsize(hourly_path):,} bytes")
    print(f"SHA-256 Checksum:         {sha256_hash}")

    from rebuild_daily_master import rebuild_daily_master
    mismatches = rebuild_daily_master()
    print(f"Rebuild Verification:     {mismatches} cell mismatches across all 2,640 records.")

    # -------------------------------------------------------------
    # 4. Alert System Dry-Run & District Median Criteria
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print("4. ALERT SYSTEM DRY-RUN (DISTRICT MEDIAN >= 2 VERIFIED STATIONS)")
    print("=" * 90)
    run_alert_check(dry_run=True)

    # -------------------------------------------------------------
    # 5. Database Schema & Alerts 1 and 2 Restoration Audit
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print("5. ALERTS DATABASE AUDIT (review_status COLUMN & ALERTS 1 & 2)")
    print("=" * 90)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(alerts)")
    cols = [c[1] for c in cur.fetchall()]
    print(f"SQLite alerts table schema columns: {cols}")

    cur.execute("SELECT id, timestamp, district_or_station, city, aqi, email_status, review_status FROM alerts WHERE id IN (1, 2, 3)")
    rows = cur.fetchall()
    conn.close()

    print("\nAlert Records 1, 2, and 3 in SQLite:")
    for r in rows:
        print(f"  Alert ID {r[0]}: {r[2]} | AQI={r[4]:.0f} | email_status='{r[5]}' | review_status='{r[6]}'")

    # -------------------------------------------------------------
    # 6. Wording Audit ('PM channels disagree')
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print("6. WORDING AUDIT: VERIFY 'PM channels disagree'")
    print("=" * 90)
    phys_check = compute_physical_consistency_anomalies(df_stations)
    violator_reasons = [v["reason"] for v in phys_check["unverified"]]
    print(f"Sample reason from physical anomaly check: '{violator_reasons[0] if violator_reasons else 'None'}'")
    has_disagree = any("PM channels disagree" in r for r in violator_reasons)
    print(f"Contains 'PM channels disagree': {has_disagree}")
    print("=" * 90)

if __name__ == "__main__":
    run_diagnostics()

