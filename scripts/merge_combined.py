"""
scripts/merge_combined.py
Merges daily CAAQMS AQI (daily_master_15city.csv) with multi-pollutant concentrations
(daily_pollutants.csv) on ['City', 'Date'] to produce data/daily_combined.csv.
"""

import os
import pandas as pd

def merge_daily_datasets(daily_master_path, daily_pollutants_path, output_path=None):
    print("=" * 70)
    print("MERGING DAILY AQI MASTER AND DAILY POLLUTANTS")
    print("=" * 70)
    
    if not os.path.exists(daily_master_path):
        raise FileNotFoundError(f"Missing master file: {daily_master_path}")
    if not os.path.exists(daily_pollutants_path):
        raise FileNotFoundError(f"Missing pollutants file: {daily_pollutants_path}")
        
    df_aqi = pd.read_csv(daily_master_path)
    df_pollutants = pd.read_csv(daily_pollutants_path)
    
    # Standardize column naming
    if "city" in df_aqi.columns: df_aqi = df_aqi.rename(columns={"city": "City"})
    if "date" in df_aqi.columns: df_aqi = df_aqi.rename(columns={"date": "Date"})
    if "AQI" in df_aqi.columns and "AQI_avg" not in df_aqi.columns:
        df_aqi = df_aqi.rename(columns={"AQI": "AQI_avg"})
        
    df_aqi["Date"] = pd.to_datetime(df_aqi["Date"]).dt.strftime("%Y-%m-%d")
    df_pollutants["Date"] = pd.to_datetime(df_pollutants["Date"]).dt.strftime("%Y-%m-%d")
    
    # Inner merge on City and Date
    merged = pd.merge(
        df_aqi[["City", "Date", "AQI_avg"]],
        df_pollutants[["City", "Date", "PM2.5", "PM10", "NO2", "SO2", "CO"]],
        on=["City", "Date"],
        how="inner"
    )
    
    # Drop missing AQI_avg rows (matching data/daily_combined.csv)
    merged = merged.dropna(subset=["AQI_avg"]).reset_index(drop=True)
    merged = merged.sort_values(["City", "Date"]).reset_index(drop=True)
    print(f"Total merged records: {len(merged)}")
    print(f"Unique cities:        {merged['City'].nunique()}")
    print(f"Date range:           {merged['Date'].min()} to {merged['Date'].max()}")
    print("Missing values per column:")
    for col, null_cnt in merged.isna().sum().items():
        print(f"  {col:<10}: {null_cnt}")
        
    if output_path:
        merged.to_csv(output_path, index=False)
        print(f"Saved merged dataset to {output_path}")
        
    return merged

if __name__ == "__main__":
    master_path = os.path.join("data", "daily_master_15city.csv")
    pollutants_path = os.path.join("data", "daily_pollutants.csv")
    
    # Fallback to local files if data/ doesn't have daily_master_15city
    if not os.path.exists(master_path):
        master_path = r"E:\project\vayuDrishti\daily_master_15city.csv"
    if not os.path.exists(pollutants_path):
        pollutants_path = r"E:\project\vayuDrishti\daily_pollutants.csv"
        
    merge_daily_datasets(master_path, pollutants_path)

