"""
scripts/run_threshold_sensitivity_analysis.py
Performs sensitivity analysis on the physical ratio exclusion threshold (1.15, 1.30, 1.50)
combined with the fixed robust spatial flag (|Z| > 3.0 & |diff| >= 30 µg/m³).
Prints 594-district tier counts and top-10 ranked districts for each threshold.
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
    compute_station_neighbor_anomalies,
    parse_operator,
    GEOJSON_BOUNDARY_VINTAGE
)

def evaluate_threshold(df_stations, districts, ratio_cutoff, robust_flagged_names):
    # Classify stations based on ratio_cutoff
    violators = []
    caution_list = []
    
    for _, s in df_stations.iterrows():
        p25 = s.get("pm25")
        p10 = s.get("pm10")
        has_25 = p25 is not None and not pd.isna(p25) and float(p25) >= 0
        has_10 = p10 is not None and not pd.isna(p10) and float(p10) > 0
        if has_25 and has_10:
            ratio = float(p25) / float(p10)
            st_name = s.get("station", "")
            if ratio > ratio_cutoff:
                violators.append({
                    "station": st_name,
                    "city": s.get("city", ""),
                    "state": s.get("state", ""),
                    "operator": parse_operator(st_name),
                    "pm25": float(p25),
                    "pm10": float(p10),
                    "ratio": ratio,
                    "aqi": float(s.get("aqi", 0))
                })
            elif 1.15 < ratio <= ratio_cutoff:
                caution_list.append({
                    "station": st_name,
                    "ratio": ratio
                })

    phys_excluded_names = set([v["station"] for v in violators])
    combined_excluded = phys_excluded_names | set(robust_flagged_names)
    overlap = phys_excluded_names & set(robust_flagged_names)

    # District evaluation
    results = []
    for d in districts:
        aqi_val, tier, nearest_st, dist_km, st_ts, calc_stns, method = compute_district_value(
            district_dict=d,
            stations_df=df_stations,
            k_nearest=3,
            flagged_station_names=combined_excluded
        )
        results.append({
            "district": d["district"],
            "state": d["state"],
            "aqi": aqi_val,
            "tier": tier,
            "method": method,
            "station_count": len(calc_stns) if "Polygon" in method else (3 if tier != "No data" else 0),
            "nearest_station": nearest_st,
            "distance_km": dist_km
        })

    df_res = pd.DataFrame(results)
    is_measured = df_res["tier"].str.startswith("Measured")
    tier_counts = {
        "Measured": int(is_measured.sum()),
        "Estimated": int((df_res["tier"] == "Estimated").sum()),
        "Low confidence": int((df_res["tier"] == "Low confidence").sum()),
        "No data": int((df_res["tier"] == "No data").sum()),
        "Total Ranked": int(is_measured.sum() + (df_res["tier"] == "Estimated").sum())
    }

    ranked_mask = is_measured | (df_res["tier"] == "Estimated")
    df_top10 = df_res[ranked_mask].sort_values("aqi", ascending=False).head(10).reset_index(drop=True)

    return {
        "violators": violators,
        "caution_list": caution_list,
        "phys_count": len(phys_excluded_names),
        "robust_count": len(robust_flagged_names),
        "overlap_count": len(overlap),
        "total_excluded": len(combined_excluded),
        "tier_counts": tier_counts,
        "top10": df_top10
    }

def main():
    print("=" * 95)
    print("SENSITIVITY ANALYSIS: PHYSICAL RATIO EXCLUSION THRESHOLDS (1.15 vs 1.30 vs 1.50)")
    print("=" * 95)

    df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
    print(f"Status: {status} | Live stations: {len(df_stations)}")

    # Robust spatial outliers (|Z| > 3.0 & |diff| >= 30)
    robust_res = compute_station_neighbor_anomalies(
        df_stations, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
    )
    robust_flagged_names = [r["station"] for r in robust_res["flagged"]]
    print(f"Spatial outliers flagged (|Z| > 3.0 & |diff| >= 30 µg/m³): {len(robust_flagged_names)}\n")

    geojson = load_india_districts_geojson()
    districts = extract_all_districts_from_geojson(geojson)
    print(f"Loaded {len(districts)} districts from {GEOJSON_BOUNDARY_VINTAGE}\n")

    thresholds = [1.15, 1.30, 1.50]
    sens_results = {}

    for t in thresholds:
        print("=" * 95)
        print(f"THRESHOLD: PM2.5 / PM10 > {t:.2f} EXCLUDED (Spatial outliers also excluded)")
        print("=" * 95)
        res = evaluate_threshold(df_stations, districts, t, robust_flagged_names)
        sens_results[t] = res

        print(f"Physical violators (> {t:.2f}):               {res['phys_count']} stations")
        print(f"Spatial outliers (|Z| > 3 & |diff| >= 30):   {res['robust_count']} stations")
        print(f"Stations flagged by both:                     {res['overlap_count']} stations")
        print(f"TOTAL EXCLUDED STATIONS:                     {res['total_excluded']} stations")
        print(f"STATIONS KEPT FOR DISTRICT VALUES:           {len(df_stations) - res['total_excluded']} stations")
        if t == 1.50:
            print(f"Stations in 'Caution' tier (1.15 to 1.50):    {len(res['caution_list'])} stations (KEPT in district values)")

        print("\n--- 594-DISTRICT TIER COUNTS ---")
        for tier_name, cnt in res['tier_counts'].items():
            print(f"  {tier_name:<28}: {cnt}")

        print("\n--- TOP-10 RANKED DISTRICTS ---")
        print(f"{'Rank':<4} | {'District':<20} | {'State':<18} | {'AQI':>4} | {'Tier':<22} | {'Stns':>4} | {'Method'}")
        print("-" * 95)
        for idx, r in enumerate(res['top10'].itertuples(), 1):
            print(f"{idx:<4} | {r.district[:20]:<20} | {r.state[:18]:<18} | {r.aqi:>4.0f} | {r.tier:<22} | {r.station_count:>4d} | {r.method[:25]}")
        print("\n")

    # Comparative summary table
    print("=" * 95)
    print("COMPARATIVE SENSITIVITY SUMMARY ACROSS THRESHOLDS")
    print("=" * 95)
    print(f"{'Threshold':<10} | {'Excluded':<9} | {'Measured':<9} | {'Estimated':<10} | {'Low Conf':<9} | {'No Data':<8} | {'#1 District':<18} | {'AQI':>4}")
    print("-" * 95)
    for t in thresholds:
        r = sens_results[t]
        top1 = r['top10'].iloc[0]
        tc = r['tier_counts']
        print(f"{t:<10.2f} | {r['total_excluded']:<9d} | {tc['Measured']:<9d} | {tc['Estimated']:<10d} | {tc['Low confidence']:<9d} | {tc['No data']:<8d} | {top1['district'][:18]:<18} | {top1['aqi']:>4.0f}")
    print("=" * 95)

if __name__ == "__main__":
    main()

