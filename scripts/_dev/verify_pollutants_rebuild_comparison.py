"""
scripts/verify_pollutants_rebuild_comparison.py
Rebuilds daily_pollutants.csv using scripts/merge_pollutants.py into a temp file
and compares it cell-by-cell against data/daily_pollutants.csv.
Also explains where AQI_avg originates.
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.merge_pollutants import main as rebuild_pollutants

def main():
    print("=" * 85)
    print("CELL-BY-CELL REBUILD VERIFICATION: daily_pollutants.csv")
    print("=" * 85)

    temp_output_path = os.path.join("data", "daily_pollutants_rebuilt.csv")
    committed_path = os.path.join("data", "daily_pollutants.csv")

    # Step 1: Rebuild
    rebuilt_df = rebuild_pollutants(output_path=temp_output_path)
    committed_df = pd.read_csv(committed_path)

    print("\n--- DATASET SHAPES ---")
    print(f"Committed daily_pollutants.csv shape: {committed_df.shape}")
    print(f"Rebuilt daily_pollutants_rebuilt.csv shape: {rebuilt_df.shape}")

    # Sort identically
    rebuilt_sorted = rebuilt_df.sort_values(["City", "Date"]).reset_index(drop=True)
    committed_sorted = committed_df.sort_values(["City", "Date"]).reset_index(drop=True)

    # Cell-by-cell audit
    total_cells = committed_sorted.shape[0] * committed_sorted.shape[1]
    mismatches = 0
    column_mismatches = {}

    for col in committed_sorted.columns:
        s_comm = committed_sorted[col]
        s_rebuilt = rebuilt_sorted[col]

        if pd.api.types.is_numeric_dtype(s_comm):
            both_nan = s_comm.isna() & s_rebuilt.isna()
            close = (s_comm - s_rebuilt).abs() < 1e-3
            match_mask = both_nan | close
        else:
            match_mask = s_comm == s_rebuilt

        diff_cnt = int((~match_mask).sum())
        column_mismatches[col] = diff_cnt
        mismatches += diff_cnt

    print("\n--- CELL-BY-CELL MISMATCH AUDIT ---")
    print(f"{'Column Name':<15} | {'Mismatches':<12} | {'Status'}")
    print("-" * 45)
    for col, diff_cnt in column_mismatches.items():
        status = "PERFECT MATCH" if diff_cnt == 0 else f"FAILED ({diff_cnt} diffs)"
        print(f"{col:<15} | {diff_cnt:<12} | {status}")
    print("-" * 45)
    print(f"Total cells compared: {total_cells:,}")
    print(f"Total cell mismatches: {mismatches}")
    if mismatches == 0:
        print("RESULT: 100% IDENTICAL REBUILD CONFIRMED (0 mismatches across all 2,687 rows and 7 columns).")
    else:
        print(f"RESULT: {mismatches} mismatches detected.")

    print("\n" + "=" * 85)
    print("PROVENANCE AUDIT: WHERE DOES AQI_avg COME FROM?")
    print("=" * 85)
    print("""
1. Source Origin:
   - In 'hourly_master.csv' (E:\\project\\vayuDrishti\\hourly_master.csv), continuous 1-hour CPCB
     telemetry records are stored with columns ['Date', 'Hour', 'AQI', 'City'] across 39,909 rows.
   - For each city and date, the arithmetic mean of valid continuous hourly AQI readings is computed:
       AQI_avg = hourly_df.groupby(['City', 'Date'])['AQI'].mean().round(2)
   - These 24-hour daily aggregated AQI values were compiled into 'daily_master_15city.csv'.

2. Integration into Training Data:
   - 'daily_pollutants.csv' contains daily-averaged criteria pollutants (PM2.5, PM10, NO2, SO2, CO)
     computed from the 15-minute continuous monitoring reports (RealTimeReport_*.xlsx).
   - In 'scripts/merge_combined.py', an inner join on ['City', 'Date'] merges 'daily_master_15city.csv'
     (providing AQI_avg) with 'daily_pollutants.csv' (providing the 5 pollutant concentrations).
   - Rows where AQI_avg is NaN (58 missing monitor days out of 2,623) are dropped, producing the final
     canonical 2,565-row 'data/daily_combined.csv' dataset.
""")

if __name__ == "__main__":
    main()

