import sys
import os
import json
import pandas as pd
import numpy as np

# Ensure workspace root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cpcb_live_api import fetch_live_cpcb_stations, _load_raw_cache, _process_records_into_stations
from district_idw_engine import (
    load_india_districts_geojson,
    extract_all_districts_from_geojson,
    compute_all_districts_telemetry,
    GEOJSON_BOUNDARY_VINTAGE
)

def run():
    print("=" * 70)
    print("DIAGNOSTIC REPORT: LIVE AQI (CO EXCLUDED) & TRAINING DATA CO SCALE")
    print("=" * 70)

    # 1. Station counts
    df_live, status, msg = fetch_live_cpcb_stations(force_refresh=False)
    print("\n--- 1. LIVE STATION COUNTS (CO EXCLUDED) ---")
    print(f"Status: {status}")
    print(f"Message: {msg}")
    print(f"Total Valid Stations Returned: {len(df_live)}")
    stats = df_live.attrs.get("diagnostic_stats", {})
    print(f"Diagnostic Breakdown:")
    print(f"  - Total unique stations evaluated: {stats.get('unique_stations')}")
    print(f"  - Dropped (fewer than 3 criteria pollutants, CO excluded): {stats.get('dropped_fewer_than_3')}")
    print(f"  - Dropped (no PM2.5 or PM10 reported): {stats.get('dropped_no_pm')}")
    print(f"  - Dropped (missing coordinates): {stats.get('dropped_missing_coords')}")
    print(f"  - Valid stations: {stats.get('valid_stations_count')}")

    # State counts
    print(f"\nState Breakdown for Valid Stations ({df_live['state'].nunique()} States/UTs):")
    st_counts = df_live['state'].value_counts()
    for st, count in st_counts.items():
        print(f"  - {st:<25s}: {count:>3d} stations")

    # 2. 594-District IDW Tier Counts
    print("\n--- 2. 594-DISTRICT IDW TIER COUNTS (WITH 434 VALID STATIONS) ---")
    geojson_data = load_india_districts_geojson()
    districts_list = extract_all_districts_from_geojson(geojson_data)
    print(f"Total Districts Loaded: {len(districts_list)} ({GEOJSON_BOUNDARY_VINTAGE})")

    df_districts, tier_counts = compute_all_districts_telemetry(districts_list, df_live)
    print("\nIDW Tier Distribution:")
    for tier in ["Measured", "Estimated", "Low confidence", "No data"]:
        cnt = tier_counts.get(tier, 0)
        pct = (cnt / len(districts_list)) * 100.0
        print(f"  - {tier:<16s}: {cnt:>3d} districts ({pct:>5.1f}%)")
    print(f"Total: {sum(tier_counts.values())} districts")

    # 3. Top-20 Ranked Districts
    print("\n--- 3. TOP-20 RANKED DISTRICTS (INSTANT AQI, CO EXCLUDED) ---")
    df_ranked = df_districts[df_districts["AQI"].notna()].sort_values("AQI", ascending=False).reset_index(drop=True)
    df_ranked.index = df_ranked.index + 1
    print(f"Total Ranked Districts (Districts with AQI): {len(df_ranked)}")
    print(f"{'Rank':<5s} {'District':<22s} {'State':<20s} {'Instant AQI':<12s} {'Tier':<15s} {'Nearest Station':<35s} {'Dist (km)':<10s}")
    print("-" * 125)
    for i, (_, row) in enumerate(df_ranked.head(20).iterrows(), 1):
        print(f"{i:<5d} {row['District']:<22s} {row['State']:<20s} {row['AQI']:<12.0f} {row['Tier']:<15s} {row['Nearest_Station'][:33]:<35s} {row['Distance_km']:<10.1f}")

    # 4. Count zeros in each pollutant column of data/daily_combined.csv and show how they were created
    print("\n--- 4. ZERO ANALYSIS IN data/daily_combined.csv ---")
    csv_path = "data/daily_combined.csv"
    df_csv = pd.read_csv(csv_path)
    print(f"Dataset Shape: {df_csv.shape[0]} rows, {df_csv.shape[1]} columns")
    print(f"Date Range: {df_csv['Date'].min()} to {df_csv['Date'].max()} across {df_csv['City'].nunique()} cities")
    
    pollutant_cols = ["PM2.5", "PM10", "NO2", "SO2", "CO", "AQI_avg"]
    print(f"\nZero and Null Counts per Pollutant Column:")
    print(f"{'Column':<10s} {'Total Rows':<12s} {'Zeros (0.0)':<14s} {'Zero %':<10s} {'Nulls (NaN)':<12s} {'Min Non-Zero':<14s} {'Max Value'}")
    print("-" * 85)
    for col in pollutant_cols:
        if col in df_csv.columns:
            tot = len(df_csv)
            n_zeros = int((df_csv[col] == 0).sum())
            pct_zeros = (n_zeros / tot) * 100.0
            n_nulls = int(df_csv[col].isnull().sum())
            non_zero_series = df_csv[df_csv[col] > 0][col]
            min_nz = f"{non_zero_series.min():.4f}" if not non_zero_series.empty else "N/A"
            max_val = f"{df_csv[col].max():.4f}" if not df_csv[col].dropna().empty else "N/A"
            print(f"{col:<10s} {tot:<12d} {n_zeros:<14d} {pct_zeros:<9.2f}% {n_nulls:<12d} {min_nz:<14s} {max_val}")

    print("\nZero CO Breakdown by City:")
    for city, count in df_csv.groupby("City")["CO"].apply(lambda x: (x == 0).sum()).items():
        tot_city = len(df_csv[df_csv["City"] == city])
        print(f"  - {city:<20s}: {count:>3d} zeros / {tot_city:>3d} days ({count/tot_city*100:>5.1f}%)")

if __name__ == "__main__":
    run()

