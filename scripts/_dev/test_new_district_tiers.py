import sys
sys.path.append('.')
import pandas as pd
import numpy as np
from cpcb_live_api import fetch_live_cpcb_stations
from district_idw_engine import (
    load_india_districts_geojson,
    extract_all_districts_from_geojson,
    compute_district_value,
    compute_station_neighbor_anomalies,
    parse_operator,
    GEOJSON_BOUNDARY_VINTAGE
)

df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)

robust_res = compute_station_neighbor_anomalies(
    df_stations, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
)
robust_flagged_set = set(r["station"] for r in robust_res["flagged"])

# Classify stations
unverified_set = set()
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
            unverified_set.add(st_name)
    elif is_spatial_flagged:
        unverified_set.add(st_name)

print(f"Total unverified stations excluded: {len(unverified_set)}")

geojson = load_india_districts_geojson()
districts = extract_all_districts_from_geojson(geojson)
print(f"Loaded {len(districts)} districts from {GEOJSON_BOUNDARY_VINTAGE}")

results = []
for d in districts:
    aqi_val, tier, nearest_st, dist_km, st_ts, calc_stns, method = compute_district_value(
        district_dict=d,
        stations_df=df_stations,
        k_nearest=3,
        flagged_station_names=unverified_set
    )
    # If method is NOT Polygon (meaning IDW fallback), force tier to Estimated if it was Measured
    if not method.startswith("Polygon") and tier.startswith("Measured"):
        tier = "Estimated"
        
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

df_res = pd.DataFrame(results)

is_measured = df_res["tier"].str.startswith("Measured")
tier_counts = {
    "Measured": int(is_measured.sum()),
    "Estimated": int((df_res["tier"] == "Estimated").sum()),
    "Low confidence": int((df_res["tier"] == "Low confidence").sum()),
    "No data": int((df_res["tier"] == "No data").sum()),
    "Total Ranked (Measured + Estimated)": int(is_measured.sum() + (df_res["tier"] == "Estimated").sum())
}

print("\n--- 594-District Tier Counts ---")
for k, v in tier_counts.items():
    print(f"  {k:<35}: {v}")

ranked_mask = is_measured | (df_res["tier"] == "Estimated")
df_ranked = df_res[ranked_mask].sort_values("aqi", ascending=False).reset_index(drop=True)

print("\n--- Top 10 Ranked Districts ---")
top10 = df_ranked.head(10)
for idx, r in top10.iterrows():
    print(f"{idx+1:>2}. {r['district']}, {r['state']} | AQI: {r['aqi']} | Tier: {r['tier']} | Method: {r['method']} | Nearest: {r['nearest_station']} ({r['distance_km']} km)")

