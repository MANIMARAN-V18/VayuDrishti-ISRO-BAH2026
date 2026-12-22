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
    parse_operator,
    GEOJSON_BOUNDARY_VINTAGE
)
from alert_system import is_reading_under_3_hours

threshold = 300.0
df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
print(f"Total live stations: {len(df_stations)}")

# Spatial check
robust_res = compute_station_neighbor_anomalies(
    df_stations, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5
)
robust_flagged_set = set(r["station"] for r in robust_res["flagged"])

# Classify stations
unverified_stations = []
verified_stations = []

for _, s in df_stations.iterrows():
    p25 = s.get("pm25")
    p10 = s.get("pm10")
    st_name = s.get("station", "")
    ts = s.get("timestamp", "")
    
    # Freshness
    fresh = is_reading_under_3_hours(ts)
    
    has_25 = p25 is not None and not pd.isna(p25) and float(p25) >= 0
    has_10 = p10 is not None and not pd.isna(p10) and float(p10) > 0
    is_spatial = st_name in robust_flagged_set
    
    is_unverified = False
    unverified_reason = []
    
    if is_spatial:
        is_unverified = True
        unverified_reason.append("Robust spatial outlier (|Z| > 3.0 & |diff| >= 30)")
    
    if has_25 and has_10:
        ratio = float(p25) / float(p10)
        if ratio > 1.50:
            is_unverified = True
            unverified_reason.append(f"PM channels disagree (ratio {ratio:.2f} > 1.50)")
            
    if is_unverified:
        unverified_stations.append({
            "station": st_name,
            "city": s.get("city", ""),
            "state": s.get("state", ""),
            "aqi": s.get("aqi"),
            "reasons": "; ".join(unverified_reason),
            "fresh": fresh
        })
    else:
        verified_stations.append(s.to_dict())

print(f"Verified stations: {len(verified_stations)}")
print(f"Skipped because Unverified: {len(unverified_stations)}")

# Now evaluate districts with >= 2 verified stations inside polygon
geojson = load_india_districts_geojson()
districts = extract_all_districts_from_geojson(geojson)

df_verified = pd.DataFrame(verified_stations)

qualifying_districts = []
qualifying_stations = []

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
            # check freshness
            if is_reading_under_3_hours(s.get("timestamp")):
                inside.append(s)
                
    if len(inside) >= 2:
        # Check PM2.5 preference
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
            for s in calc_stations:
                qualifying_stations.append({
                    "district": d["district"],
                    "state": d["state"],
                    "station": s["station"],
                    "aqi": s["aqi"],
                    "timestamp": s.get("timestamp")
                })

print(f"\nQualifying districts with >= 2 verified stations and Median AQI >= {threshold}: {len(qualifying_districts)}")
for qd in qualifying_districts:
    print(f"  * {qd['district']}, {qd['state']}: Median AQI = {qd['median_aqi']} ({qd['station_count']} verified stations)")
    for st in qd['stations']:
        print(f"      - {st['station']}: AQI = {st['aqi']}")

print(f"\nTotal stations in qualifying districts: {len(qualifying_stations)}")

# Let's also check individual verified stations with AQI >= 300 regardless of district count:
indiv_severe_verified = [s for s in verified_stations if s.get("aqi") and float(s.get("aqi")) >= threshold and is_reading_under_3_hours(s.get("timestamp"))]
print(f"Individual verified stations with fresh AQI >= {threshold}: {len(indiv_severe_verified)}")

# And individual unverified stations with AQI >= 300:
indiv_severe_unverified = [s for s in unverified_stations if s.get("aqi") and float(s.get("aqi")) >= threshold and s.get("fresh")]
print(f"Individual unverified stations with fresh AQI >= {threshold}: {len(indiv_severe_unverified)}")

