import os
import sys
import json
import numpy as np
import pandas as pd
from shapely.geometry import shape, Point

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import fetch_live_cpcb_stations
from district_idw_engine import (
    load_india_districts_geojson,
    extract_all_districts_from_geojson,
    haversine_distance_km
)

def run_checks():
    df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
    print("=" * 70)
    print("LIVE CPCB STATIONS AUDIT")
    print(f"Status: {status} | Message: {msg}")
    print(f"Valid stations returned: {len(df_stations)}")
    print("=" * 70)
    
    # ---------------------------------------------------------
    # PART 4: NEIGHBOUR CHECK (within 100 km, |diff| > 150 from median)
    # ---------------------------------------------------------
    print("\n--- PART 4: NEIGHBOUR CHECK (100 km radius, |diff| > 150 points) ---")
    st_list = df_stations.to_dict("records")
    flagged = []
    
    for i, s1 in enumerate(st_list):
        lat1, lon1, aqi1 = float(s1["latitude"]), float(s1["longitude"]), float(s1["aqi"])
        neighbors = []
        for j, s2 in enumerate(st_list):
            if i == j:
                continue
            lat2, lon2, aqi2 = float(s2["latitude"]), float(s2["longitude"]), float(s2["aqi"])
            d = haversine_distance_km(lat1, lon1, lat2, lon2)
            if d <= 100.0:
                neighbors.append((d, aqi2, s2["station"], s2["city"]))
        
        if neighbors:
            neighbor_aqis = [n[1] for n in neighbors]
            med_aqi = float(np.median(neighbor_aqis))
            diff = aqi1 - med_aqi
            if abs(diff) > 150:
                flagged.append({
                    "station": s1["station"],
                    "city": s1["city"],
                    "state": s1["state"],
                    "station_aqi": aqi1,
                    "neighbor_count": len(neighbors),
                    "median_neighbor_aqi": med_aqi,
                    "diff": diff,
                    "nearest_neighbor": sorted(neighbors, key=lambda x: x[0])[0]
                })

    print(f"Total stations with neighbors within 100 km: {len([s for s in st_list])}")
    print(f"Total flagged stations (|diff| > 150): {len(flagged)}")
    if flagged:
        print(f"\n{'Station':<35} | {'City':<15} | {'AQI':>5} | {'N_Count':>7} | {'Median_AQI':>10} | {'Diff':>7}")
        print("-" * 90)
        for f in sorted(flagged, key=lambda x: abs(x["diff"]), reverse=True):
            print(f"{f['station'][:35]:<35} | {f['city'][:15]:<15} | {f['station_aqi']:>5.0f} | {f['neighbor_count']:>7d} | {f['median_neighbor_aqi']:>10.1f} | {f['diff']:>+7.1f}")
    else:
        print("No stations differ from the 100 km median by more than 150 points.")

    # ---------------------------------------------------------
    # PART 3: DISTRICT VALUES VIA SHAPELY POINT-IN-POLYGON & IDW
    # ---------------------------------------------------------
    print("\n--- PART 3: DISTRICT SPATIAL COMPUTATION (POLYGON MEAN + IDW) ---")
    geojson_data = load_india_districts_geojson()
    districts = extract_all_districts_from_geojson(geojson_data)
    print(f"Total districts loaded from GeoJSON: {len(districts)}")
    
    # Pre-parse Shapely geometries
    district_shapes = []
    for d in districts:
        try:
            poly = shape(d["geometry"])
            district_shapes.append((d, poly))
        except Exception as e:
            district_shapes.append((d, None))
            
    # Convert stations to Shapely Points
    st_points = []
    for s in st_list:
        p = Point(float(s["longitude"]), float(s["latitude"]))
        st_points.append((s, p))
        
    district_results = []
    
    for d, poly in district_shapes:
        inside_stations = []
        if poly is not None:
            for s, pt in st_points:
                # Check point in polygon
                if poly.contains(pt) or poly.intersects(pt):
                    inside_stations.append(s)
                    
        c_lat, c_lon = d["latitude"], d["longitude"]
        
        if inside_stations:
            # Arithmetic mean of stations inside polygon
            mean_aqi = round(np.mean([float(s["aqi"]) for s in inside_stations]))
            tier = "Measured"
            # Nearest station inside or nearest to centroid
            dists_inside = [(haversine_distance_km(c_lat, c_lon, float(s["latitude"]), float(s["longitude"])), s) for s in inside_stations]
            dists_inside.sort(key=lambda x: x[0])
            nearest_dist, nearest_st = dists_inside[0]
            district_results.append({
                "District": d["district"],
                "State": d["state"],
                "AQI": mean_aqi,
                "Tier": tier,
                "Method": f"Polygon Mean ({len(inside_stations)} stations)",
                "Stations_Inside": len(inside_stations),
                "Nearest_Station": nearest_st["station"],
                "Distance_km": round(nearest_dist, 1),
                "Station_Timestamp": nearest_st.get("timestamp", "N/A")
            })
        else:
            # Fallback to IDW over 3 nearest stations to centroid
            st_dists = []
            for s in st_list:
                dist = haversine_distance_km(c_lat, c_lon, float(s["latitude"]), float(s["longitude"]))
                st_dists.append((dist, s))
            st_dists.sort(key=lambda x: x[0])
            nearest_dist, nearest_st = st_dists[0]
            
            if nearest_dist <= 15.0:
                tier = "Measured"
            elif nearest_dist <= 100.0:
                tier = "Estimated"
            elif nearest_dist <= 250.0:
                tier = "Low confidence"
            else:
                tier = "No data"
                
            if tier == "No data":
                district_results.append({
                    "District": d["district"],
                    "State": d["state"],
                    "AQI": None,
                    "Tier": tier,
                    "Method": "None (>250 km)",
                    "Stations_Inside": 0,
                    "Nearest_Station": nearest_st["station"],
                    "Distance_km": round(nearest_dist, 1),
                    "Station_Timestamp": nearest_st.get("timestamp", "N/A")
                })
            else:
                # 3 nearest IDW
                k_sel = st_dists[:3]
                weights = [1.0 / (max(0.05, k[0]) ** 2) for k in k_sel]
                idw_aqi = round(sum(w * float(k[1]["aqi"]) for w, k in zip(weights, k_sel)) / sum(weights))
                district_results.append({
                    "District": d["district"],
                    "State": d["state"],
                    "AQI": idw_aqi,
                    "Tier": tier,
                    "Method": "IDW (3 nearest)",
                    "Stations_Inside": 0,
                    "Nearest_Station": nearest_st["station"],
                    "Distance_km": round(nearest_dist, 1),
                    "Station_Timestamp": nearest_st.get("timestamp", "N/A")
                })
                
    df_d = pd.DataFrame(district_results)
    tier_counts = df_d["Tier"].value_counts().to_dict()
    print("\nUPDATED 594-DISTRICT TIER COUNTS:")
    for t in ["Measured", "Estimated", "Low confidence", "No data"]:
        print(f"  {t:<15}: {tier_counts.get(t, 0):>3d} districts ({tier_counts.get(t, 0)/len(df_d)*100:>5.1f}%)")
        
    print(f"\nDistricts with stations directly inside polygon: {(df_d['Stations_Inside'] > 0).sum()}")
    print(f"Districts using centroid IDW fallback:           {(df_d['Stations_Inside'] == 0).sum()}")
    
    # Ranking: Rank only Measured and Estimated districts
    df_ranked = df_d[df_d["Tier"].isin(["Measured", "Estimated"])].sort_values("AQI", ascending=False).reset_index(drop=True)
    print(f"\nTotal Ranked Districts (Measured & Estimated only): {len(df_ranked)}")
    print("\nTOP 20 POLLUTED DISTRICTS (Measured & Estimated only):")
    print(f"{'Rank':<5} | {'District':<25} | {'State':<20} | {'AQI':>5} | {'Tier':<10} | {'Method':<20}")
    print("-" * 90)
    for idx, r in df_ranked.head(20).iterrows():
        print(f"{idx+1:<5} | {r['District'][:25]:<25} | {r['State'][:20]:<20} | {r['AQI']:>5.0f} | {r['Tier']:<10} | {r['Method']:<20}")

if __name__ == "__main__":
    run_checks()
