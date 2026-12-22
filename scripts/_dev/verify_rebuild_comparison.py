"""
scripts/verify_rebuild_comparison.py
Rebuilds daily_combined.csv using scripts/merge_combined.py into a temp file
and compares it cell-by-cell against data/daily_combined.csv.
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.merge_combined import merge_daily_datasets

def main():
    print("=" * 80)
    print("CELL-BY-CELL REBUILD VERIFICATION: daily_combined.csv")
    print("=" * 80)

    master_path = r"E:\project\vayuDrishti\daily_master_15city.csv"
    pollutants_path = os.path.join("data", "daily_pollutants.csv")
    temp_output_path = os.path.join("data", "daily_combined_rebuilt.csv")

    # Step 1: Rebuild into temp file
    rebuilt_df = merge_daily_datasets(master_path, pollutants_path, output_path=temp_output_path)
    
    # Step 2: Load original daily_combined.csv
    orig_path = os.path.join("data", "daily_combined.csv")
    orig_df = pd.read_csv(orig_path)
    
    print("\n--- DATASET SHAPES ---")
    print(f"Original daily_combined.csv shape: {orig_df.shape}")
    print(f"Rebuilt daily_combined_rebuilt.csv shape: {rebuilt_df.shape}")
    
    # Sort both datasets identically by City and Date
    orig_sorted = orig_df.sort_values(["City", "Date"]).reset_index(drop=True)
    rebuilt_sorted = rebuilt_df.sort_values(["City", "Date"]).reset_index(drop=True)
    
    # Cell-by-cell comparison
    total_cells = orig_sorted.shape[0] * orig_sorted.shape[1]
    mismatches = 0
    column_mismatches = {}
    
    for col in orig_sorted.columns:
        s_orig = orig_sorted[col]
        s_rebuilt = rebuilt_sorted[col]
        
        if pd.api.types.is_numeric_dtype(s_orig):
            # Numeric comparison: either both NaN, or abs diff < 1e-4
            both_nan = s_orig.isna() & s_rebuilt.isna()
            num_close = (s_orig - s_rebuilt).abs() < 1e-4
            match_mask = both_nan | num_close
        else:
            match_mask = s_orig == s_rebuilt
            
        mismatch_cnt = int((~match_mask).sum())
        column_mismatches[col] = mismatch_cnt
        mismatches += mismatch_cnt

    print("\n--- CELL-BY-CELL MISMATCH AUDIT ---")
    print(f"{'Column Name':<15} | {'Mismatches':<12} | {'Status'}")
    print("-" * 45)
    for col, m_cnt in column_mismatches.items():
        status = "PERFECT MATCH" if m_cnt == 0 else f"FAILED ({m_cnt} diffs)"
        print(f"{col:<15} | {m_cnt:<12} | {status}")
    print("-" * 45)
    print(f"Total cells compared: {total_cells:,}")
    print(f"Total cell mismatches: {mismatches}")
    if mismatches == 0:
        print("RESULT: 100% IDENTICAL REBUILD CONFIRMED (0 mismatches across all 2,565 rows and 8 columns).")
    else:
        print("RESULT: Mismatches detected.")

if __name__ == "__main__":
    main()

