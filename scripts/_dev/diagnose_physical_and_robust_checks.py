import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import fetch_live_cpcb_stations
from district_idw_engine import haversine_distance_km

def parse_operator(station_name):
    """Extracts operator agency (e.g. DPCC, HSPCB, MPCB, BSPCB) from station string."""
    if " - " in station_name:
        parts = station_name.split(" - ")
        return parts[-1].strip()
    return "CPCB / State PCB"

def run_diagnostics():
    df, status, msg = fetch_live_cpcb_stations(limit=3000)
    print("=" * 90)
    print("1. PHYSICAL CONSISTENCY CHECK: PM2.5 / PM10 > 1.15")
    print("=" * 90)
    
    physical_violators = []
    pm10_only_stations = []
    
    for _, s in df.iterrows():
        p25 = s.get("pm25")
        p10 = s.get("pm10")
        st_name = s.get("station", "")
        op = parse_operator(st_name)
        
        has_25 = p25 is not None and not pd.isna(p25) and float(p25) >= 0
        has_10 = p10 is not None and not pd.isna(p10) and float(p10) > 0
        
        if has_25 and has_10:
            val25 = float(p25)
            val10 = float(p10)
            ratio = val25 / val10
            if ratio > 1.15:
                physical_violators.append({
                    "station": st_name,
                    "city": s.get("city"),
                    "state": s.get("state"),
                    "pm25": val25,
                    "pm10": val10,
                    "ratio": ratio,
                    "operator": op,
                    "aqi": float(s.get("aqi", 0))
                })
        elif (not has_25) and has_10:
            pm10_only_stations.append(s.to_dict())

    print(f"Total stations with both PM2.5 and PM10: {sum((pd.notna(r['pm25']) and pd.notna(r['pm10'])) for _, r in df.iterrows())}")
    print(f"Total physical consistency violators (PM2.5 / PM10 > 1.15): {len(physical_violators)}\n")
    
    if physical_violators:
        print(f"{'#':<3} | {'Station Name':<36} | {'City':<14} | {'Operator':<10} | {'PM2.5':>6} | {'PM10':>6} | {'Ratio':>6} | {'AQI':>4}")
        print("-" * 95)
        for idx, v in enumerate(sorted(physical_violators, key=lambda x: x["ratio"], reverse=True), 1):
            print(f"{idx:<3} | {v['station'][:36]:<36} | {v['city'][:14]:<14} | {v['operator']:<10} | {v['pm25']:>6.1f} | {v['pm10']:>6.1f} | {v['ratio']:>6.2f} | {v['aqi']:>4.0f}")
    else:
        print("No stations violated the physical ratio rule (PM2.5 / PM10 <= 1.15 for all stations).")

    print("\n" + "=" * 90)
    print("2. FIXED ROBUST CHECK: |Z| > 3.0 AND |diff| >= 30 µg/m³ (N >= 5)")
    print("=" * 90)
    
    # Filter stations with PM2.5
    stations_with_pm25 = []
    for _, s in df.iterrows():
        p25 = s.get("pm25")
        if p25 is not None and not pd.isna(p25) and float(p25) >= 0:
            stations_with_pm25.append(s.to_dict())
            
    robust_flagged = []
    insufficient = []
    
    for i, s1 in enumerate(stations_with_pm25):
        lat1, lon1, val1 = float(s1["latitude"]), float(s1["longitude"]), float(s1["pm25"])
        neighbors = []
        for j, s2 in enumerate(stations_with_pm25):
            if i == j: continue
            lat2, lon2, val2 = float(s2["latitude"]), float(s2["longitude"]), float(s2["pm25"])
            d = haversine_distance_km(lat1, lon1, lat2, lon2)
            if d <= 100.0:
                neighbors.append((d, val2, s2.get("station", "")))
                
        if len(neighbors) < 5:
            insufficient.append(s1)
        else:
            vals = np.array([n[1] for n in neighbors])
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            norm_mad = 1.4826 * max(mad, 1.0)
            z_score = (val1 - med) / norm_mad
            diff = val1 - med
            
            # Rule: |Z| > 3 AND |diff| >= 30
            if abs(z_score) > 3.0 and abs(diff) >= 30.0:
                robust_flagged.append({
                    "station": s1.get("station"),
                    "city": s1.get("city"),
                    "state": s1.get("state"),
                    "operator": parse_operator(s1.get("station")),
                    "pm25": val1,
                    "neighbors_count": len(neighbors),
                    "neighbor_median": med,
                    "neighbor_mad": mad,
                    "diff": diff,
                    "robust_z": z_score,
                    "aqi": float(s1.get("aqi", 0))
                })

    robust_flagged.sort(key=lambda x: abs(x["robust_z"]), reverse=True)
    print(f"Total stations with >= 5 neighbours: {len(stations_with_pm25) - len(insufficient)}")
    print(f"Total stations flagged with |Z| > 3.0 AND |diff| >= 30 µg/m³: {len(robust_flagged)}\n")
    
    print(f"{'#':<3} | {'Station Name':<35} | {'City':<14} | {'Operator':<10} | {'PM2.5':>6} | {'N':>3} | {'Median':>6} | {'MAD':>5} | {'Diff':>7} | {'Robust Z':>8}")
    print("-" * 105)
    for idx, r in enumerate(robust_flagged, 1):
        print(f"{idx:<3} | {r['station'][:35]:<35} | {r['city'][:14]:<14} | {r['operator']:<10} | {r['pm25']:>6.1f} | {r['neighbors_count']:>3d} | {r['neighbor_median']:>6.1f} | {r['neighbor_mad']:>5.1f} | {r['diff']:>+7.1f} | {r['robust_z']:>+8.2f}")

    print("\n" + "=" * 90)
    print(f"3. STATIONS WITH PM10 ONLY (No PM2.5 reported): {len(pm10_only_stations)} stations")
    print("=" * 90)
    print("Sample of 10 PM10-only stations:")
    for s in pm10_only_stations[:10]:
        print(f"  • {s['station']} ({s['city']}, {s['state']}) — PM10: {s.get('pm10')} µg/m³, AQI: {s.get('aqi')}")

if __name__ == "__main__":
    run_diagnostics()

