import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import fetch_live_cpcb_stations, CPCB_CEILINGS
from district_idw_engine import haversine_distance_km

def get_subindex(p_name, val):
    if val is None or np.isnan(val) or val < 0:
        return None
    val = float(val)
    if p_name == "PM2.5":
        if val <= 30: return val * (50.0 / 30.0)
        elif val <= 60: return 50.0 + (val - 30.0) * (50.0 / 30.0)
        elif val <= 90: return 100.0 + (val - 60.0) * (100.0 / 30.0)
        elif val <= 120: return 200.0 + (val - 90.0) * (100.0 / 30.0)
        elif val <= 250: return 300.0 + (val - 120.0) * (100.0 / 130.0)
        else: return 400.0 + (val - 250.0) * (100.0 / 130.0)
    elif p_name == "PM10":
        if val <= 50: return val * (50.0 / 50.0)
        elif val <= 100: return 50.0 + (val - 50.0) * (50.0 / 50.0)
        elif val <= 250: return 100.0 + (val - 100.0) * (100.0 / 150.0)
        elif val <= 350: return 200.0 + (val - 250.0) * (100.0 / 100.0)
        elif val <= 430: return 300.0 + (val - 350.0) * (100.0 / 80.0)
        else: return 400.0 + (val - 430.0) * (100.0 / 70.0)
    elif p_name == "NO2":
        if val <= 40: return val * (50.0 / 40.0)
        elif val <= 80: return 50.0 + (val - 40.0) * (50.0 / 40.0)
        elif val <= 180: return 100.0 + (val - 80.0) * (100.0 / 100.0)
        elif val <= 280: return 200.0 + (val - 180.0) * (100.0 / 100.0)
        elif val <= 400: return 300.0 + (val - 280.0) * (100.0 / 120.0)
        else: return 400.0 + (val - 400.0) * (100.0 / 1000.0)
    elif p_name == "SO2":
        if val <= 40: return val * (50.0 / 40.0)
        elif val <= 80: return 50.0 + (val - 40.0) * (50.0 / 40.0)
        elif val <= 380: return 100.0 + (val - 80.0) * (100.0 / 300.0)
        elif val <= 800: return 200.0 + (val - 380.0) * (100.0 / 420.0)
        elif val <= 1600: return 300.0 + (val - 800.0) * (100.0 / 800.0)
        else: return 400.0 + (val - 1600.0) * (100.0 / 400.0)
    elif p_name == "O3":
        if val <= 50: return val * (50.0 / 50.0)
        elif val <= 100: return 50.0 + (val - 50.0) * (50.0 / 50.0)
        elif val <= 168: return 100.0 + (val - 100.0) * (100.0 / 68.0)
        elif val <= 208: return 200.0 + (val - 168.0) * (100.0 / 40.0)
        elif val <= 748: return 300.0 + (val - 208.0) * (100.0 / 540.0)
        else: return 400.0 + (val - 748.0) * (100.0 / 252.0)
    elif p_name == "NH3":
        if val <= 200: return val * (50.0 / 200.0)
        elif val <= 400: return 50.0 + (val - 200.0) * (50.0 / 200.0)
        elif val <= 800: return 100.0 + (val - 400.0) * (100.0 / 400.0)
        elif val <= 1200: return 200.0 + (val - 800.0) * (100.0 / 400.0)
        elif val <= 1800: return 300.0 + (val - 1200.0) * (100.0 / 600.0)
        else: return 400.0 + (val - 1800.0) * (100.0 / 600.0)
    return None

def main():
    df_stations, _, _ = fetch_live_cpcb_stations(limit=3000)
    st_list = df_stations.to_dict("records")
    
    # 1. Identify the 66 flagged stations (AQI diff > 150 vs 100 km median)
    flagged = []
    for i, s1 in enumerate(st_list):
        lat1, lon1, aqi1 = float(s1["latitude"]), float(s1["longitude"]), float(s1["aqi"])
        neighbors = []
        for j, s2 in enumerate(st_list):
            if i == j: continue
            lat2, lon2, aqi2 = float(s2["latitude"]), float(s2["longitude"]), float(s2["aqi"])
            d = haversine_distance_km(lat1, lon1, lat2, lon2)
            if d <= 100.0:
                neighbors.append(aqi2)
        if neighbors:
            med = float(np.median(neighbors))
            diff = aqi1 - med
            if abs(diff) > 150:
                flagged.append((abs(diff), diff, med, len(neighbors), s1))
                
    flagged.sort(key=lambda x: x[0], reverse=True)
    
    print(f"Total flagged stations found: {len(flagged)}")
    print("=" * 140)
    header = f"{'#':<3} | {'Station Name':<32} | {'City':<14} | {'State':<14} | {'AQI':>4} | {'PM2.5':>6} | {'PM10':>6} | {'NO2':>5} | {'SO2':>5} | {'O3':>5} | {'NH3':>5} | {'Dominant':<8} | {'Present Pollutants':<25} | {'Last Update'}"
    print(header)
    print("-" * 140)
    
    for idx, (abs_diff, diff, med, n_count, s) in enumerate(flagged, 1):
        st_name = s.get("station", "")[:32]
        city = s.get("city", "")[:14]
        state = s.get("state", "")[:14]
        aqi = round(float(s.get("aqi", 0)))
        
        # Raw values
        pm25 = s.get("pm25")
        pm10 = s.get("pm10")
        no2 = s.get("no2")
        so2 = s.get("so2")
        ozone = s.get("ozone")
        nh3 = s.get("nh3")
        ts = s.get("timestamp", "N/A")
        
        pm25_s = f"{float(pm25):.1f}" if pm25 is not None and not np.isnan(pm25) else "-"
        pm10_s = f"{float(pm10):.1f}" if pm10 is not None and not np.isnan(pm10) else "-"
        no2_s = f"{float(no2):.1f}" if no2 is not None and not np.isnan(no2) else "-"
        so2_s = f"{float(so2):.1f}" if so2 is not None and not np.isnan(so2) else "-"
        o3_s = f"{float(ozone):.1f}" if ozone is not None and not np.isnan(ozone) else "-"
        nh3_s = f"{float(nh3):.1f}" if nh3 is not None and not np.isnan(nh3) else "-"
        
        # Sub-indices and dominant pollutant
        subs = {}
        for p_name, val in [("PM2.5", pm25), ("PM10", pm10), ("NO2", no2), ("SO2", so2), ("O3", ozone), ("NH3", nh3)]:
            sub = get_subindex(p_name, val)
            if sub is not None:
                subs[p_name] = sub
                
        present = list(subs.keys())
        if subs:
            # Dominant pollutant is the one with max subindex
            dom = max(subs.items(), key=lambda x: x[1])[0]
        else:
            dom = "Unknown"
            
        present_str = ",".join(present)
        print(f"{idx:<3} | {st_name:<32} | {city:<14} | {state:<14} | {aqi:>4d} | {pm25_s:>6} | {pm10_s:>6} | {no2_s:>5} | {so2_s:>5} | {o3_s:>5} | {nh3_s:>5} | {dom:<8} | {present_str:<25} | {ts}")

if __name__ == "__main__":
    main()

