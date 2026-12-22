import sys
import os
import json
import numpy as np
import pandas as pd

# Ensure workspace root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Load valid stations from data/cpcb_live_cache.json or re-process from data/cpcb_raw_records.json
from cpcb_live_api import (
    calculate_cpcb_subindex_aqi,
    CPCB_CEILINGS,
    _load_raw_cache,
    _process_records_into_stations
)

def compute_all_subindices(pm25=None, pm10=None, no2=None, so2=None, co=None, nh3=None, ozone=None):
    """Computes individual sub-indices for each pollutant according to CPCB breakpoints."""
    subs = {}
    
    # PM2.5
    if pm25 is not None and not np.isnan(pm25):
        val = float(pm25)
        if 0.0 <= val <= CPCB_CEILINGS["PM2.5"]:
            if val <= 30: ipm25 = val * (50.0 / 30.0)
            elif val <= 60: ipm25 = 50.0 + (val - 30.0) * (50.0 / 30.0)
            elif val <= 90: ipm25 = 100.0 + (val - 60.0) * (100.0 / 30.0)
            elif val <= 120: ipm25 = 200.0 + (val - 90.0) * (100.0 / 30.0)
            elif val <= 250: ipm25 = 300.0 + (val - 120.0) * (100.0 / 130.0)
            elif val <= 380: ipm25 = 400.0 + (val - 250.0) * (100.0 / 130.0)
            else: ipm25 = 500.0
            subs["PM2.5"] = ipm25
            
    # PM10
    if pm10 is not None and not np.isnan(pm10):
        val = float(pm10)
        if 0.0 <= val <= CPCB_CEILINGS["PM10"]:
            if val <= 50: ipm10 = val
            elif val <= 100: ipm10 = val
            elif val <= 250: ipm10 = 100.0 + (val - 100.0) * (100.0 / 150.0)
            elif val <= 350: ipm10 = 200.0 + (val - 250.0) * (100.0 / 100.0)
            elif val <= 430: ipm10 = 300.0 + (val - 350.0) * (100.0 / 80.0)
            elif val <= 500: ipm10 = 400.0 + (val - 430.0) * (100.0 / 70.0)
            else: ipm10 = 500.0
            subs["PM10"] = ipm10

    # NO2
    if no2 is not None and not np.isnan(no2):
        val = float(no2)
        if 0.0 <= val <= CPCB_CEILINGS["NO2"]:
            if val <= 40: ino2 = val * (50.0 / 40.0)
            elif val <= 80: ino2 = 50.0 + (val - 40.0) * (50.0 / 40.0)
            elif val <= 180: ino2 = 100.0 + (val - 80.0) * (100.0 / 100.0)
            elif val <= 280: ino2 = 200.0 + (val - 180.0) * (100.0 / 100.0)
            elif val <= 400: ino2 = 300.0 + (val - 280.0) * (100.0 / 120.0)
            else: ino2 = 400.0 + (val - 400.0) * (100.0 / 100.0)
            subs["NO2"] = ino2

    # SO2
    if so2 is not None and not np.isnan(so2):
        val = float(so2)
        if 0.0 <= val <= CPCB_CEILINGS["SO2"]:
            if val <= 40: iso2 = val * (50.0 / 40.0)
            elif val <= 80: iso2 = 50.0 + (val - 40.0) * (50.0 / 40.0)
            elif val <= 380: iso2 = 100.0 + (val - 80.0) * (100.0 / 300.0)
            elif val <= 800: iso2 = 200.0 + (val - 380.0) * (100.0 / 420.0)
            elif val <= 1600: iso2 = 300.0 + (val - 800.0) * (100.0 / 800.0)
            else: iso2 = 400.0 + (val - 1600.0) * (100.0 / 400.0)
            subs["SO2"] = iso2

    # CO
    if co is not None and not np.isnan(co):
        val = float(co)
        if 0.0 <= val <= CPCB_CEILINGS["CO"]:
            if val <= 1.0: ico = val * (50.0 / 1.0)
            elif val <= 2.0: ico = 50.0 + (val - 1.0) * (50.0 / 1.0)
            elif val <= 10.0: ico = 100.0 + (val - 2.0) * (100.0 / 8.0)
            elif val <= 17.0: ico = 200.0 + (val - 10.0) * (100.0 / 7.0)
            elif val <= 34.0: ico = 300.0 + (val - 17.0) * (100.0 / 17.0)
            else: ico = 400.0 + (val - 34.0) * (100.0 / 16.0)
            subs["CO"] = ico

    # NH3
    if nh3 is not None and not np.isnan(nh3):
        val = float(nh3)
        if 0.0 <= val <= CPCB_CEILINGS["NH3"]:
            if val <= 200: inh3 = val * (50.0 / 200.0)
            elif val <= 400: inh3 = 50.0 + (val - 200.0) * (50.0 / 200.0)
            elif val <= 800: inh3 = 100.0 + (val - 400.0) * (100.0 / 400.0)
            elif val <= 1200: inh3 = 200.0 + (val - 800.0) * (100.0 / 400.0)
            elif val <= 1800: inh3 = 300.0 + (val - 1200.0) * (100.0 / 600.0)
            else: inh3 = 400.0 + (val - 1800.0) * (100.0 / 600.0)
            subs["NH3"] = inh3

    # OZONE
    if ozone is not None and not np.isnan(ozone):
        val = float(ozone)
        if 0.0 <= val <= CPCB_CEILINGS["OZONE"]:
            if val <= 50: io3 = val * (50.0 / 50.0)
            elif val <= 100: io3 = 50.0 + (val - 50.0) * (50.0 / 50.0)
            elif val <= 168: io3 = 100.0 + (val - 100.0) * (100.0 / 68.0)
            elif val <= 208: io3 = 200.0 + (val - 168.0) * (100.0 / 40.0)
            elif val <= 748: io3 = 300.0 + (val - 208.0) * (100.0 / 540.0)
            else: io3 = 400.0 + (val - 748.0) * (100.0 / 252.0)
            subs["OZONE"] = io3

    return subs

def run():
    raw_records, total, next_offset, is_complete, ts = _load_raw_cache()
    valid_stations = _process_records_into_stations(raw_records)
    print(f"Total valid stations loaded: {len(valid_stations)}")

    # 1. Compute sub-index of every pollutant and count dominant pollutant
    dominant_counts = {}
    station_subindices = []

    for st in valid_stations:
        subs = compute_all_subindices(
            pm25=st.get("pm25"),
            pm10=st.get("pm10"),
            no2=st.get("no2"),
            so2=st.get("so2"),
            co=st.get("co"),
            nh3=st.get("nh3"),
            ozone=st.get("ozone")
        )
        if subs:
            # Find dominant pollutant(s)
            max_val = max(subs.values())
            # All pollutants achieving max_val
            top_pollutants = [p for p, v in subs.items() if round(v) == round(max_val)]
            primary = top_pollutants[0]
            dominant_counts[primary] = dominant_counts.get(primary, 0) + 1
            station_subindices.append({
                "station": st["station"],
                "city": st["city"],
                "state": st["state"],
                "subs": subs,
                "overall_aqi": round(max_val),
                "dominant": primary,
                "has_co_dominant": "CO" in top_pollutants,
                "raw_st": st
            })

    print("\n" + "=" * 65)
    print("1. DOMINANT POLLUTANT BREAKDOWN ACROSS ALL 441 VALID STATIONS")
    print("=" * 65)
    for p, count in sorted(dominant_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / len(valid_stations)) * 100.0
        print(f"  - {p:6s}: {count:>3d} stations ({pct:>5.1f}%)")

    co_as_dominant_count = sum(1 for s in station_subindices if s["has_co_dominant"])
    print(f"\nTotal stations where CO is dominant (giving maximum sub-index): {co_as_dominant_count} ({co_as_dominant_count/len(valid_stations)*100:.1f}%)")

    # 2. Rajbansi Nagar (Patna) and Mundka (Delhi) pollutant values and sub-indices
    print("\n" + "=" * 65)
    print("2. SPECIFIC STATIONS: RAJBANSI NAGAR (PATNA) & MUNDKA (DELHI)")
    print("=" * 65)

    target_names = ["Rajbansi Nagar", "Mundka"]
    for s in station_subindices:
        st_name = s["station"]
        if any(t.lower() in st_name.lower() for t in target_names):
            raw = s["raw_st"]
            subs = s["subs"]
            print(f"\nStation: {st_name} | City: {raw['city']}, State: {raw['state']}")
            print(f"Overall CPCB AQI: {s['overall_aqi']} (Dominant: {s['dominant']})")
            print(f"{'Pollutant':<10s} {'Raw Value':<12s} {'Ceiling':<10s} {'Sub-Index':<12s} {'Dominant?'}")
            print("-" * 55)
            for p in ["PM2.5", "PM10", "NO2", "SO2", "CO", "NH3", "OZONE"]:
                raw_k = p.lower().replace(".", "")
                raw_val = raw.get(raw_k)
                ceil = CPCB_CEILINGS.get(p)
                sub_val = subs.get(p)
                raw_str = f"{raw_val:.1f}" if raw_val is not None else "N/A"
                ceil_str = f"{ceil:.0f}" if ceil is not None else "N/A"
                sub_str = f"{sub_val:.1f}" if sub_val is not None else "N/A (Suspect/Missing)"
                is_dom = "YES (MAX)" if sub_val is not None and round(sub_val) == s['overall_aqi'] else ""
                print(f"{p:<10s} {raw_str:<12s} {ceil_str:<10s} {sub_str:<12s} {is_dom}")

    # 3. Recompute AQI with CO excluded
    print("\n" + "=" * 65)
    print("3. RECOMPUTED AQI WITH CO EXCLUDED (PM2.5, PM10, NO2, SO2, O3, NH3 ONLY)")
    print("=" * 65)

    valid_without_co = []
    comparisons = []

    for st in valid_stations:
        raw_p = st["raw_pollutants"]
        subs_with_co = compute_all_subindices(
            pm25=st.get("pm25"), pm10=st.get("pm10"), no2=st.get("no2"),
            so2=st.get("so2"), co=st.get("co"), nh3=st.get("nh3"), ozone=st.get("ozone")
        )
        subs_without_co = compute_all_subindices(
            pm25=st.get("pm25"), pm10=st.get("pm10"), no2=st.get("no2"),
            so2=st.get("so2"), co=None, nh3=st.get("nh3"), ozone=st.get("ozone")
        )

        # CPCB rule for validity: >= 3 pollutants and at least one PM
        has_pm = ("PM2.5" in subs_without_co) or ("PM10" in subs_without_co)
        is_valid_no_co = (len(subs_without_co) >= 3) and has_pm

        aqi_with = round(max(subs_with_co.values())) if subs_with_co else None
        aqi_without = round(max(subs_without_co.values())) if is_valid_no_co else None

        if is_valid_no_co:
            valid_without_co.append(st)

        diff = (aqi_with - aqi_without) if (aqi_with is not None and aqi_without is not None) else None
        comparisons.append({
            "station": st["station"],
            "city": st["city"],
            "state": st["state"],
            "aqi_with_co": aqi_with,
            "aqi_without_co": aqi_without,
            "is_valid_without_co": is_valid_no_co,
            "diff": diff,
            "co_raw": st.get("co"),
            "pm25_raw": st.get("pm25"),
            "pm10_raw": st.get("pm10")
        })

    print(f"Total valid stations WITH CO: {len(valid_stations)}")
    print(f"Total valid stations WITHOUT CO: {len(valid_without_co)} ({(len(valid_without_co)/len(valid_stations))*100:.1f}%)")
    dropped_stations_count = len(valid_stations) - len(valid_without_co)
    print(f"Stations dropped below 3 pollutants when CO excluded: {dropped_stations_count}")

    # Stations changed by more than 50 points
    changed_over_50 = [c for c in comparisons if c["diff"] is not None and abs(c["diff"]) > 50]
    print(f"\nStations where AQI changed by more than 50 points: {len(changed_over_50)} of {len(valid_without_co)} valid stations ({len(changed_over_50)/len(valid_without_co)*100:.1f}%)")

    # Top 10 AQI values WITH CO
    comp_df = pd.DataFrame(comparisons)
    top_with = comp_df.sort_values("aqi_with_co", ascending=False).head(10)
    print("\nTop 10 AQI Stations WITH CO:")
    for i, (_, row) in enumerate(top_with.iterrows(), 1):
        print(f"  {i:2d}. AQI: {row['aqi_with_co']:>3.0f} | Station: {row['station']}, {row['city']} ({row['state']}) [CO raw: {row['co_raw']}, PM2.5: {row['pm25_raw']}]")

    # Top 10 AQI values WITHOUT CO
    top_without = comp_df[comp_df["is_valid_without_co"]].sort_values("aqi_without_co", ascending=False).head(10)
    print("\nTop 10 AQI Stations WITHOUT CO:")
    for i, (_, row) in enumerate(top_without.iterrows(), 1):
        print(f"  {i:2d}. AQI: {row['aqi_without_co']:>3.0f} (was {row['aqi_with_co']:>3.0f} with CO) | Station: {row['station']}, {row['city']} ({row['state']}) [PM2.5: {row['pm25_raw']}, PM10: {row['pm10_raw']}]")


    # 4. Check scale of CO column in data/daily_combined.csv (2024 training data)
    print("\n" + "=" * 65)
    print("4. CO COLUMN IN data/daily_combined.csv (2024 TRAINING DATA)")
    print("=" * 65)

    csv_path = "data/daily_combined.csv"
    if os.path.exists(csv_path):
        df_csv = pd.read_csv(csv_path)
        print(f"Loaded {csv_path} with {len(df_csv)} rows and columns: {list(df_csv.columns)}")
        
        # Check for CO column
        co_col = [c for c in df_csv.columns if c.upper() == "CO" or "CO" in c.upper()]
        if co_col:
            cname = co_col[0]
            co_series = df_csv[cname].dropna()
            print(f"\nCO Column identified: '{cname}' ({len(co_series)} non-null rows)")
            print(f"  - Minimum CO: {co_series.min():.4f}")
            print(f"  - 25th Percentile: {co_series.quantile(0.25):.4f}")
            print(f"  - Median (50th Percentile): {co_series.median():.4f}")
            print(f"  - 75th Percentile: {co_series.quantile(0.75):.4f}")
            print(f"  - Maximum CO: {co_series.max():.4f}")
        else:
            print("No explicit CO column found in daily_combined.csv.")
    else:
        print(f"File {csv_path} does not exist.")

if __name__ == "__main__":
    run()
