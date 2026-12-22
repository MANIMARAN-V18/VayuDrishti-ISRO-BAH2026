import sys
sys.path.append('.')
import pandas as pd
import numpy as np
from cpcb_live_api import fetch_live_cpcb_stations
from district_idw_engine import (
    compute_station_neighbor_anomalies,
    parse_operator
)

df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
print(f"Total live stations fetched: {len(df_stations)}")

# Robust spatial check on PM2.5
robust_res = compute_station_neighbor_anomalies(
    df_stations, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
)
robust_flagged_set = set(r["station"] for r in robust_res["flagged"])
print(f"Spatial outliers flagged: {len(robust_flagged_set)}")

labels = []
for _, s in df_stations.iterrows():
    p25 = s.get("pm25")
    p10 = s.get("pm10")
    st_name = s.get("station", "")
    
    has_25 = p25 is not None and not pd.isna(p25) and float(p25) >= 0
    has_10 = p10 is not None and not pd.isna(p10) and float(p10) > 0
    is_spatial_flagged = st_name in robust_flagged_set
    
    if has_25 and has_10:
        ratio = float(p25) / float(p10)
        if ratio > 1.50 or is_spatial_flagged:
            lbl = "Unverified"
        elif ratio > 1.15:
            lbl = "Caution"
        else:
            lbl = "Passed all checks"
    elif has_25 or has_10:
        if is_spatial_flagged:
            lbl = "Unverified"
        else:
            lbl = "Unchecked (single PM channel)"
    else:
        lbl = "Unchecked (single PM channel)"
        
    labels.append(lbl)

df_stations["qa_label"] = labels
print("\nStation QA Label Distribution across all 441 live stations:")
print(df_stations["qa_label"].value_counts())

