import sys
sys.path.append('.')
import pandas as pd
import numpy as np
from shapely.geometry import shape, Point
from cpcb_live_api import fetch_live_cpcb_stations, CPCB_CEILINGS
from district_idw_engine import (
    load_india_districts_geojson,
    extract_all_districts_from_geojson,
    compute_station_neighbor_anomalies,
    parse_operator
)

df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
print(f"Total live stations: {len(df_stations)}")

# Robust spatial check
robust_res = compute_station_neighbor_anomalies(
    df_stations, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
)
robust_flagged_set = set(r["station"] for r in robust_res["flagged"])

threshold = 300.0

# 1. Station-level classification
unverified_stations = []
verified_stations = []

for _, s in df_stations.iterrows():
    p25 = s.get("pm25")
    p10 = s.get("pm10")
    st_name = s.get("station", "")
    has_25 = p25 is not None and not pd.isna(p25) and float(p25) >= 0
    has_10 = p10 is not None and not pd.isna(p10) and float(p10) > 0
    is_spatial = st_name in robust_flagged_set
    
    is_unverified = False
    reason = []
    if is_spatial:
        is_unverified = True
        reason.append("Spatial outlier (|Z|>3 & |diff|>=30)")
    if has_25 and has_10:
        ratio = float(p25) / float(p10)
        if ratio > 1.50:
            is_unverified = True
            reason.append(f"PM channels disagree (ratio {ratio:.2f} > 1.50)")
            
    if is_unverified:
        unverified_stations.append(s)
    else:
        verified_stations.append(s)

print(f"Total stations: {len(df_stations)}")
print(f"Verified stations: {len(verified_stations)}")
print(f"Skipped because Unverified: {len(unverified_stations)}")

# Check individual unverified stations with AQI >= 300
unverified_severe = [s for s in unverified_stations if s.get("aqi") and float(s.get("aqi")) >= threshold]
print(f"Unverified stations with AQI >= {threshold}: {len(unverified_severe)}")

# 2. District evaluation using verified stations
geojson = load_india_districts_geojson()
districts = extract_all_districts_from_geojson(geojson)

df_verified = pd.DataFrame(verified_stations)

qualifying_districts = []

for d in districts:
    geom = d.get("geometry")
    if not geom:
        continue
    try:
        poly = shape(geom)
    except Exception:
        continue
        
    inside = []
    for _, s in df_verified.iterrows():
        pt = Point(float(s["longitude"]), float(s["latitude"]))
        if poly.contains(pt) or poly.intersects(pt):
            inside.append(s)
            
    # "Make alerts use a district median of at least 2 verified stations"
    if len(inside) >= 2:
        pm25_inside = [s for s in inside if s.get("pm25") is not None and not pd.isna(s.get("pm25")) and float(s.get("pm25")) >= 0]
        calc_stations = pm25_inside if pm25_inside else inside
        
        median_aqi = round(float(np.median([float(s["aqi"]) for s in calc_stations])))
        if median_aqi >= threshold:
            qualifying_districts.append({
                "district": d["district"],
                "state": d["state"],
                "median_aqi": median_aqi,
                "station_count": len(calc_stations),
                "total_inside": len(inside),
                "stations": calc_stations
            })

print(f"\n--- Qualifying Districts (>= 2 verified stations, median AQI >= {threshold}) ---")
print(f"Total qualifying districts: {len(qualifying_districts)}")

qualifying_stations = []
for qd in qualifying_districts:
    print(f"\nDistrict: {qd['district']}, {qd['state']} | Median AQI: {qd['median_aqi']} | Verified Stations: {qd['station_count']}")
    for st in qd['stations']:
        qualifying_stations.append(st)
        print(f"   - {st['station']}: AQI = {st['aqi']:.0f} (PM2.5: {st.get('pm25')}, PM10: {st.get('pm10')})")

print(f"\nTotal stations in qualifying districts: {len(qualifying_stations)}")
unique_qualifying_stations = set(s['station'] for s in qualifying_stations)
print(f"Unique stations in qualifying districts: {len(unique_qualifying_stations)}")

