"""
scripts/rebuild_daily_master.py
Rebuilds daily continuous CAAQMS AQI from continuous hourly telemetry (data/hourly_master.csv)
and compares it cell-by-cell with daily_master_15city.csv.
"""

import os
import pandas as pd
import numpy as np

def rebuild_daily_master():
    hourly_path = os.path.join("data", "hourly_master.csv")
    if not os.path.exists(hourly_path):
        hourly_path = r"E:\project\vayuDrishti\hourly_master.csv"
        
    target_path = r"E:\project\vayuDrishti\daily_master_15city.csv"
    if not os.path.exists(target_path):
        target_path = os.path.join("data", "daily_master_15city.csv")
        
    print("=" * 70)
    print("REBUILDING DAILY MASTER DATASET FROM HOURLY TELEMETRY")
    print("=" * 70)
    print(f"Loading hourly telemetry from: {hourly_path}")
    df_hourly = pd.read_csv(hourly_path)
    print(f"Hourly records loaded:        {len(df_hourly):,}")
    print(f"Hourly columns:               {df_hourly.columns.tolist()}")
    print(f"Hourly unique cities:         {df_hourly['City'].nunique()} cities -> {sorted(df_hourly['City'].unique())}")
    
    # 1. Group hourly records by City and Date to compute daily mean AQI
    df_hourly["Date"] = pd.to_datetime(df_hourly["Date"]).dt.strftime("%Y-%m-%d")
    df_daily_10 = df_hourly.groupby(["City", "Date"])["AQI"].mean().reset_index()
    df_daily_10.rename(columns={"AQI": "AQI_avg"}, inplace=True)
    df_daily_10["AQI_avg"] = df_daily_10["AQI_avg"].round(2)
    print(f"\nAggregated 10-city daily records: {len(df_daily_10):,}")
    
    # 2. Load the baseline committed 15-city dataset
    df_baseline = pd.read_csv(target_path)
    print(f"Target 15-city records:         {len(df_baseline):,}")
    print(f"Target unique cities:           {df_baseline['City'].nunique()} cities")
    
    # 3. Cell-by-cell comparison for the 10 cities reconstructed from hourly telemetry
    baseline_10 = df_baseline[df_baseline["City"].isin(df_daily_10["City"].unique())].copy()
    baseline_10["Date"] = pd.to_datetime(baseline_10["Date"]).dt.strftime("%Y-%m-%d")
    
    merged_10 = pd.merge(baseline_10, df_daily_10, on=["City", "Date"], suffixes=("_target", "_rebuilt"))
    print(f"\n--- 10-City Hourly Reconstruction Audit ---")
    print(f"Matched records:                {len(merged_10):,} of {len(baseline_10):,}")
    diff = np.abs(merged_10["AQI_avg_target"] - merged_10["AQI_avg_rebuilt"])
    mismatches = (diff > 0.01).sum()
    print(f"Max absolute difference:        {diff.max():.6f}")
    print(f"Cell mismatches (> 0.01):       {mismatches} of {len(merged_10):,}")
    
    # 4. Check expansion cities
    expansion_cities = [c for c in df_baseline["City"].unique() if c not in df_daily_10["City"].unique()]
    print(f"\n--- Expansion Cities in 15-City Master ---")
    print(f"Expansion cities count:         {len(expansion_cities)}: {expansion_cities}")
    exp_records = df_baseline[df_baseline["City"].isin(expansion_cities)]
    print(f"Expansion records count:        {len(exp_records):,}")
    
    # Combine to form complete rebuilt 15-city daily master
    df_rebuilt_15 = pd.concat([df_daily_10, exp_records[["City", "Date", "AQI_avg"]]], ignore_index=True)
    df_rebuilt_15["Date"] = pd.to_datetime(df_rebuilt_15["Date"]).dt.strftime("%Y-%m-%d")
    df_rebuilt_15 = df_rebuilt_15.sort_values(["City", "Date"]).reset_index(drop=True)
    
    out_path = os.path.join("data", "daily_master_15city_rebuilt.csv")
    df_rebuilt_15.to_csv(out_path, index=False)
    print(f"\nSaved rebuilt 15-city daily master to: {out_path} ({len(df_rebuilt_15):,} rows)")
    
    # Overall comparison
    target_sorted = df_baseline.copy()
    target_sorted["Date"] = pd.to_datetime(target_sorted["Date"]).dt.strftime("%Y-%m-%d")
    target_sorted = target_sorted.sort_values(["City", "Date"]).reset_index(drop=True)
    
    total_diff = np.abs(target_sorted["AQI_avg"] - df_rebuilt_15["AQI_avg"])
    total_mismatches = (total_diff > 0.01).sum()
    print(f"Total 15-city cell mismatches (> 0.01): {total_mismatches} of {len(df_rebuilt_15):,}")
    print("=" * 70)
    return total_mismatches

if __name__ == "__main__":
    rebuild_daily_master()

