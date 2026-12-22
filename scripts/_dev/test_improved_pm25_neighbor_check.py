import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import fetch_live_cpcb_stations
from district_idw_engine import haversine_distance_km

def analyze_pm25_neighbors():
    df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
    print("=" * 80)
    print("IMPROVED PM2.5 ROBUST NEIGHBOR CHECK (MEDIAN & MAD)")
    print(f"Total valid stations: {len(df_stations)}")
    print("=" * 80)
    
    # 1. Separate stations into those with PM2.5 and those without PM2.5
    has_pm25 = []
    no_pm25 = []
    
    for _, s in df_stations.iterrows():
        p_val = s.get("pm25")
        if p_val is not None and not pd.isna(p_val) and float(p_val) >= 0:
            has_pm25.append(s.to_dict())
        else:
            no_pm25.append(s.to_dict())
            
    print(f"Stations WITH valid PM2.5:    {len(has_pm25)}")
    print(f"Stations WITHOUT valid PM2.5: {len(no_pm25)}")
    
    # 2. For stations with PM2.5, find neighbors within 100 km that also have PM2.5
    results = []
    insufficient = []
    
    for i, s1 in enumerate(has_pm25):
        lat1, lon1, val1 = float(s1["latitude"]), float(s1["longitude"]), float(s1["pm25"])
        neighbors = []
        for j, s2 in enumerate(has_pm25):
            if i == j: continue
            lat2, lon2, val2 = float(s2["latitude"]), float(s2["longitude"]), float(s2["pm25"])
            d = haversine_distance_km(lat1, lon1, lat2, lon2)
            if d <= 100.0:
                neighbors.append((d, val2, s2["station"], s2["city"]))
                
        if len(neighbors) < 5:
            insufficient.append({
                "station": s1["station"],
                "city": s1["city"],
                "state": s1["state"],
                "pm25": val1,
                "neighbor_count": len(neighbors)
            })
        else:
            vals = np.array([n[1] for n in neighbors])
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            
            # Boris Iglewicz & David Hoaglin (1993) modified z-score:
            # M_i = 0.6745 * (x_i - median) / MAD
            # Or standard robust z-score: z = (x_i - median) / (1.4826 * max(MAD, 1.0))
            norm_mad = 1.4826 * max(mad, 1.0)
            z_score = (val1 - med) / norm_mad
            diff = val1 - med
            
            results.append({
                "station": s1["station"],
                "city": s1["city"],
                "state": s1["state"],
                "pm25": val1,
                "neighbor_count": len(neighbors),
                "neighbor_median": med,
                "neighbor_mad": mad,
                "z_score": z_score,
                "diff": diff,
                "station_dict": s1
            })
            
    df_res = pd.DataFrame(results)
    print(f"Stations with >= 5 PM2.5 neighbors: {len(df_res)}")
    print(f"Stations with < 5 PM2.5 neighbors ('insufficient neighbours'): {len(insufficient)}")
    
    # Check outlier thresholds (|z| > 3.0)
    flagged_3 = df_res[df_res["z_score"].abs() > 3.0].sort_values("z_score", key=abs, ascending=False)
    print(f"\nStations flagged with |robust z-score| > 3.0: {len(flagged_3)}")
    
    print("\n" + "=" * 110)
    print(f"{'Station Name':<35} | {'City':<14} | {'PM2.5':>6} | {'N_Count':>7} | {'Median':>7} | {'MAD':>6} | {'Diff':>7} | {'Robust Z':>8}")
    print("-" * 110)
    for _, r in flagged_3.iterrows():
        print(f"{r['station'][:35]:<35} | {r['city'][:14]:<14} | {r['pm25']:>6.1f} | {r['neighbor_count']:>7d} | {r['neighbor_median']:>7.1f} | {r['neighbor_mad']:>6.1f} | {r['diff']:>+7.1f} | {r['z_score']:>+8.2f}")
        
    print("\n" + "=" * 80)
    print(f"STATIONS WITH NO PM2.5 REPORTED ({len(no_pm25)} stations):")
    print(f"{'#':<3} | {'Station Name':<35} | {'City':<15} | {'State':<15} | {'Pollutants Present'}")
    print("-" * 80)
    for idx, s in enumerate(no_pm25, 1):
        raw_p = [k for k in ["pm10", "no2", "so2", "ozone", "nh3"] if s.get(k) is not None and not pd.isna(s.get(k))]
        print(f"{idx:<3} | {s['station'][:35]:<35} | {s['city'][:15]:<15} | {s['state'][:15]:<15} | {','.join(raw_p)}")

if __name__ == "__main__":
    analyze_pm25_neighbors()

