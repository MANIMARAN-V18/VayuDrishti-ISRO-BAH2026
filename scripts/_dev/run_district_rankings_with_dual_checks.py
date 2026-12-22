"""
scripts/run_district_rankings_with_dual_checks.py
Executes full spatial evaluation across all 594 districts with:
1. Physical consistency check (PM2.5 / PM10 > 1.15)
2. Fixed robust z-score check (|Z| > 3.0 AND |diff| >= 30 µg/m³, N >= 5)
3. Exclusion of flagged stations from district aggregation
4. Preference for PM2.5 stations over PM10-only stations in polygon median
5. Print top-20 ranked districts (Measured & Estimated only)
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import fetch_live_cpcb_stations
from district_idw_engine import (
    load_india_districts_geojson,
    extract_all_districts_from_geojson,
    compute_district_value,
    compute_physical_consistency_anomalies,
    compute_station_neighbor_anomalies,
    GEOJSON_BOUNDARY_VINTAGE
)

def main():
    print("=" * 100)
    print("VAYUDRISHTI SPATIAL TELEMETRY EVALUATION WITH DUAL QUALITY CHECKS")
    print("=" * 100)

    # 1. Fetch live CPCB stations
    df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
    print(f"Status: {status} | {msg}")
    print(f"Total live stations fetched: {len(df_stations)}\n")

    # 2. Physical Consistency Check
    phys_res = compute_physical_consistency_anomalies(df_stations, ratio_threshold=1.15)
    phys_violators = phys_res["violators"]
    pm10_only_stations = phys_res["pm10_only"]
    phys_flagged_names = set([v["station"] for v in phys_violators])

    print("=" * 100)
    print(f"1. PHYSICAL CONSISTENCY CHECK: PM2.5 / PM10 > 1.15 ({len(phys_violators)} stations flagged)")
    print("=" * 100)
    print(f"{'#':<3} | {'Station Name':<38} | {'City':<14} | {'Operator':<12} | {'PM2.5':>6} | {'PM10':>6} | {'Ratio':>6} | {'AQI':>4}")
    print("-" * 100)
    for idx, v in enumerate(phys_violators, 1):
        print(f"{idx:<3} | {v['station'][:38]:<38} | {v['city'][:14]:<14} | {v['operator'][:12]:<12} | {v['pm25']:>6.1f} | {v['pm10']:>6.1f} | {v['ratio']:>6.2f} | {v['aqi']:>4.0f}")

    # 3. Fixed Robust Check
    robust_res = compute_station_neighbor_anomalies(
        df_stations, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
    )
    robust_flagged = robust_res["flagged"]
    robust_flagged_names = set([r["station"] for r in robust_flagged])

    print("\n" + "=" * 100)
    print(f"2. FIXED ROBUST CHECK: |Z| > 3.0 AND |diff| >= 30 µg/m³ ({len(robust_flagged)} stations flagged)")
    print("=" * 100)
    print(f"{'#':<3} | {'Station Name':<36} | {'City':<14} | {'Operator':<12} | {'PM2.5':>6} | {'N':>3} | {'Median':>6} | {'Diff':>7} | {'Robust Z':>8}")
    print("-" * 100)
    for idx, r in enumerate(robust_flagged, 1):
        print(f"{idx:<3} | {r['station'][:36]:<36} | {r['city'][:14]:<14} | {r['operator'][:12]:<12} | {r['pm25']:>6.1f} | {r['neighbor_count']:>3d} | {r['neighbor_median_pm25']:>6.1f} | {r['diff_pm25']:>+7.1f} | {r['robust_z']:>+8.2f}")

    # Combined Excluded Set
    combined_excluded = phys_flagged_names | robust_flagged_names
    overlap = phys_flagged_names & robust_flagged_names
    print("\n--- FLAG SUMMARY ---")
    print(f"Physical consistency violators (PM2.5 / PM10 > 1.15): {len(phys_flagged_names)}")
    print(f"Robust spatial outliers (|Z| > 3.0 AND |diff| >= 30):  {len(robust_flagged_names)}")
    print(f"Stations flagged by both checks:                       {len(overlap)}")
    if overlap:
        print(f"  --> Both: {list(overlap)}")
    print(f"Total unique stations excluded from district values:   {len(combined_excluded)}")
    print(f"Remaining valid stations for district aggregation:     {len(df_stations) - len(combined_excluded)}")
    print(f"Total PM10-only stations (labeled separately):         {len(pm10_only_stations)}")

    # 4. District Aggregation across all 594 districts
    geojson = load_india_districts_geojson()
    districts = extract_all_districts_from_geojson(geojson)
    print(f"\nLoaded {len(districts)} districts from {GEOJSON_BOUNDARY_VINTAGE}")

    results = []
    for d in districts:
        aqi_val, tier, nearest_st, dist_km, st_ts, calc_stns, method = compute_district_value(
            district_dict=d,
            stations_df=df_stations,
            k_nearest=3,
            flagged_station_names=combined_excluded
        )
        # Check if any station in this district polygon was flagged
        results.append({
            "district": d["district"],
            "state": d["state"],
            "aqi": aqi_val,
            "tier": tier,
            "method": method,
            "station_count": len(calc_stns) if "Polygon" in method else (3 if tier != "No data" else 0),
            "nearest_station": nearest_st,
            "distance_km": dist_km,
            "timestamp": st_ts
        })

    df_res = pd.DataFrame(results)

    # Tier counts
    is_measured = df_res["tier"].str.startswith("Measured")
    n_meas = int(is_measured.sum())
    n_est = int((df_res["tier"] == "Estimated").sum())
    n_low = int((df_res["tier"] == "Low confidence").sum())
    n_nodata = int((df_res["tier"] == "No data").sum())

    print("\n--- 594-DISTRICT TIER COUNTS (WITH DUAL-CHECK EXCLUSIONS) ---")
    print(f"Measured (Polygon):             {n_meas}")
    print(f"Estimated (15-100 km):          {n_est}")
    print(f"Low Confidence (100-250 km):    {n_low}")
    print(f"No Data (>250 km):              {n_nodata}")
    print(f"Total Ranked (Meas + Est):      {n_meas + n_est} districts")

    # 5. Top-20 Ranked Districts (Measured & Estimated only)
    ranked_mask = is_measured | (df_res["tier"] == "Estimated")
    df_ranked = df_res[ranked_mask].sort_values("aqi", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 105)
    print("TOP-20 RANKED DISTRICTS (Instant AQI, hourly reading, CO excluded)")
    print("=" * 105)
    print(f"{'Rank':<4} | {'District':<20} | {'State':<18} | {'AQI':>4} | {'Tier':<22} | {'Stns':>4} | {'Method / Details':<30}")
    print("-" * 105)
    for idx, r in enumerate(df_ranked.head(20).itertuples(), 1):
        print(f"{idx:<4} | {r.district[:20]:<20} | {r.state[:18]:<18} | {r.aqi:>4.0f} | {r.tier:<22} | {r.station_count:>4d} | {r.method[:30]:<30}")

if __name__ == "__main__":
    main()
