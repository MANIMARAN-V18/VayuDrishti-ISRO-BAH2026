import sys
import os
import json
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

# Ensure workspace root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cpcb_live_api import (
    RAW_CACHE_FILE,
    CACHE_FILE,
    CPCB_CEILINGS,
    calculate_cpcb_subindex_aqi,
    _load_raw_cache
)
from district_idw_engine import (
    load_india_districts_geojson,
    extract_all_districts_from_geojson,
    compute_all_districts_telemetry,
    GEOJSON_BOUNDARY_VINTAGE
)

def run_diagnostics():
    raw_records, total, next_offset, is_complete, ts = _load_raw_cache()
    print("=" * 60)
    print("DIAGNOSTIC RUN ON RAW CPCB DATASET")
    print(f"Total raw records loaded: {len(raw_records)}")
    print("=" * 60)

    # 1. Group records by station
    stations_map = {}
    for item in raw_records:
        st_name = item.get("station") or item.get("station_name") or "Unknown Station"
        city = item.get("city") or "Unknown City"
        state = item.get("state") or "Unknown State"
        
        lat_raw = item.get("latitude") or item.get("lat")
        lon_raw = item.get("longitude") or item.get("lon") or item.get("lng")
        try:
            lat = float(lat_raw) if lat_raw is not None else None
            lon = float(lon_raw) if lon_raw is not None else None
        except (ValueError, TypeError):
            lat, lon = None, None

        if st_name not in stations_map:
            stations_map[st_name] = {
                "station": st_name,
                "city": city,
                "state": state,
                "latitude": lat,
                "longitude": lon,
                "timestamp": item.get("last_update") or item.get("updated_date"),
                "pollutants_all": {},
                "pollutants_valid": {},
                "pollutants_suspect": {},
            }

        if stations_map[st_name]["latitude"] is None and lat is not None:
            stations_map[st_name]["latitude"] = lat
            stations_map[st_name]["longitude"] = lon
            
        if item.get("last_update") or item.get("updated_date"):
            stations_map[st_name]["timestamp"] = item.get("last_update") or item.get("updated_date")

        p_id = str(item.get("pollutant_id", "")).upper()
        p_avg_raw = item.get("pollutant_avg") or item.get("avg_value")
        try:
            val = float(p_avg_raw) if p_avg_raw is not None and str(p_avg_raw).strip() not in ["NA", "None", ""] else None
        except (ValueError, TypeError):
            val = None

        if val is not None:
            canonical = None
            if "PM2.5" in p_id or "PM25" in p_id or p_id == "PM2_5":
                canonical = "PM2.5"
            elif "PM10" in p_id:
                canonical = "PM10"
            elif "NO2" in p_id:
                canonical = "NO2"
            elif "SO2" in p_id:
                canonical = "SO2"
            elif "CO" in p_id:
                canonical = "CO"
            elif "NH3" in p_id:
                canonical = "NH3"
            elif "OZONE" in p_id or "O3" in p_id:
                canonical = "OZONE"

            if canonical:
                stations_map[st_name]["pollutants_all"][canonical] = val
                ceiling = CPCB_CEILINGS.get(canonical, 1000.0)
                if val < 0.0 or val > ceiling:
                    stations_map[st_name]["pollutants_suspect"][canonical] = val
                else:
                    stations_map[st_name]["pollutants_valid"][canonical] = val

    # Units mapping
    units_map = {
        "PM2.5": "µg/m³",
        "PM10": "µg/m³",
        "NO2": "µg/m³",
        "SO2": "µg/m³",
        "CO": "mg/m³",
        "OZONE": "µg/m³",
        "NH3": "µg/m³"
    }

    # PART 1: RECONCILIATION OF COUNTS (531 - drops = 441)
    # Let's inspect mutually exclusive drop buckets:
    valid_list = []
    dropped_stations = []

    for st_name, data in stations_map.items():
        all_p = data["pollutants_all"]
        val_p = data["pollutants_valid"]
        sus_p = data["pollutants_suspect"]
        
        has_pm_all = ("PM2.5" in all_p) or ("PM10" in all_p)
        has_pm_val = ("PM2.5" in val_p) or ("PM10" in val_p)

        # Check if coordinates missing
        missing_coords = (data["latitude"] is None or data["longitude"] is None)

        # Drop reasons:
        # We classify into non-overlapping reasons:
        if missing_coords:
            dropped_stations.append((st_name, "Missing Coordinates", data))
        elif len(val_p) < 3:
            # Did it have < 3 even before suspect removal, or did suspect removal drop it below 3?
            if len(all_p) < 3:
                dropped_stations.append((st_name, "Fewer than 3 criteria pollutants reported", data))
            else:
                dropped_stations.append((st_name, "Dropped below 3 pollutants due to suspect values", data))
        elif not has_pm_val:
            # Had >= 3 valid pollutants, but no valid PM
            if not has_pm_all:
                dropped_stations.append((st_name, "No PM2.5 or PM10 sensor reported", data))
            else:
                dropped_stations.append((st_name, "PM sensor value was suspect (exceeded ceiling)", data))
        else:
            # Valid station!
            aqi = calculate_cpcb_subindex_aqi(
                pm25=val_p.get("PM2.5"),
                pm10=val_p.get("PM10"),
                no2=val_p.get("NO2"),
                so2=val_p.get("SO2"),
                co=val_p.get("CO"),
                nh3=val_p.get("NH3"),
                ozone=val_p.get("OZONE")
            )
            if aqi is not None:
                valid_list.append((st_name, aqi, data))
            else:
                dropped_stations.append((st_name, "AQI calculation returned None", data))

    print("\n--- 1. RECONCILIATION OF STATION COUNTS (MUTUALLY EXCLUSIVE) ---")
    print(f"Total Unique Stations in Raw Feed: {len(stations_map)}")
    
    # Bucket count
    bucket_counts = {}
    for _, reason, _ in dropped_stations:
        bucket_counts[reason] = bucket_counts.get(reason, 0) + 1

    total_dropped = len(dropped_stations)
    print(f"Total Dropped Stations: {total_dropped}")
    for reason, count in bucket_counts.items():
        print(f"  - {reason}: {count}")

    print(f"Total Valid Stations: {len(valid_list)}")
    print(f"Arithmetic Check: {len(stations_map)} - {' - '.join(str(c) for c in bucket_counts.values())} = {len(stations_map) - total_dropped} (Matches {len(valid_list)})")

    # PART 2: SUSPECT VALUES ANALYSIS (129 stations)
    print("\n--- 2. SUSPECT VALUE BREAKDOWN ACROSS POLLUTANTS ---")
    suspect_stations = [d for d in stations_map.values() if len(d["pollutants_suspect"]) > 0]
    print(f"Number of stations with at least 1 suspect value: {len(suspect_stations)}")

    # Count per pollutant
    pollutant_suspect_counts = {p: 0 for p in ["PM2.5", "PM10", "NO2", "SO2", "CO", "OZONE", "NH3"]}
    all_suspect_instances = []

    for d in suspect_stations:
        for p, val in d["pollutants_suspect"].items():
            if p in pollutant_suspect_counts:
                pollutant_suspect_counts[p] += 1
            all_suspect_instances.append({
                "station": d["station"],
                "city": d["city"],
                "state": d["state"],
                "pollutant": p,
                "value": val,
                "ceiling": CPCB_CEILINGS.get(p, 1000.0),
                "units": units_map.get(p, "")
            })

    print("Count of stations reporting suspect values by pollutant:")
    for p in ["PM2.5", "PM10", "NO2", "SO2", "CO", "OZONE", "NH3"]:
        label = "O3" if p == "OZONE" else p
        print(f"  - {label:5s}: {pollutant_suspect_counts[p]} stations (Ceiling: {CPCB_CEILINGS.get(p)} {units_map.get(p)})")

    # Top 10 largest suspect values
    # Sort by ratio or raw value
    all_suspect_instances.sort(key=lambda x: x["value"], reverse=True)
    print("\nTop 10 Largest Suspect Values Encountered:")
    for i, inst in enumerate(all_suspect_instances[:10], 1):
        print(f"  {i:2d}. {inst['pollutant']:5s} = {inst['value']:>8.2f} {inst['units']:<6s} (Ceiling: {inst['ceiling']:>6.1f} {inst['units']}) | Station: {inst['station']}, {inst['city']} ({inst['state']})")


    # PART 3: TIMESTAMP AGE FOR 441 VALID STATIONS
    print("\n--- 3. TIMESTAMP ANALYSIS FOR THE 441 VALID STATIONS ---")
    # Current reference time (2026-10-23 22:50 IST)
    # Parse timestamps
    now_ref = datetime(2026, 10, 23, 22, 50, 55)

    valid_df_records = []
    parsed_timestamps = []
    
    for st_name, aqi, data in valid_list:
        ts_str = data.get("timestamp")
        parsed_dt = None
        if ts_str:
            for fmt in [
                "%Y-%m-%d %H:%M:%S",
                "%d-%m-%Y %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d %H:%M",
                "%d-%m-%Y %H:%M"
            ]:
                try:
                    parsed_dt = datetime.strptime(str(ts_str).strip(), fmt)
                    break
                except ValueError:
                    continue
        
        age_hours = (now_ref - parsed_dt).total_seconds() / 3600.0 if parsed_dt else None
        parsed_timestamps.append((st_name, ts_str, parsed_dt, age_hours, data))

    under_3h = [p for p in parsed_timestamps if p[3] is not None and 0 <= p[3] < 3.0]
    over_3h = [p for p in parsed_timestamps if p[3] is not None and p[3] >= 3.0]
    future_or_negative = [p for p in parsed_timestamps if p[3] is not None and p[3] < 0]
    unparseable = [p for p in parsed_timestamps if p[2] is None]

    print(f"Total valid stations evaluated: {len(parsed_timestamps)}")
    print(f"Stations with reading < 3 hours old (as of {now_ref.strftime('%Y-%m-%d %H:%M:%S')} IST): {len(under_3h)}")
    print(f"Stations with reading >= 3 hours old: {len(over_3h)}")
    if future_or_negative:
        print(f"Stations with future/clock-skew timestamps: {len(future_or_negative)}")
    if unparseable:
        print(f"Stations with unparseable timestamps: {len(unparseable)}")

    # Find oldest timestamp
    valid_with_dt = [p for p in parsed_timestamps if p[2] is not None]
    if valid_with_dt:
        valid_with_dt.sort(key=lambda x: x[2])
        oldest = valid_with_dt[0]
        print(f"Oldest timestamp: {oldest[1]} ({oldest[3]:.1f} hours old) at station '{oldest[0]}', {oldest[4]['city']}")
        newest = valid_with_dt[-1]
        print(f"Newest timestamp: {newest[1]} ({newest[3]:.1f} hours old) at station '{newest[0]}', {newest[4]['city']}")


    # PART 4: 594-DISTRICT IDW TIER COUNTS WITH FULL 441 STATIONS
    print("\n--- 4. 594-DISTRICT IDW TIER COUNTS (441 VALID STATIONS) ---")
    geojson_data = load_india_districts_geojson()
    districts_list = extract_all_districts_from_geojson(geojson_data)
    print(f"Districts loaded: {len(districts_list)} ({GEOJSON_BOUNDARY_VINTAGE})")

    # Build DataFrame for valid stations
    valid_stations_rows = []
    for st_name, aqi, data in valid_list:
        valid_stations_rows.append({
            "station": st_name,
            "city": data["city"],
            "state": data["state"],
            "latitude": data["latitude"],
            "longitude": data["longitude"],
            "aqi": aqi,
            "timestamp": data["timestamp"]
        })
    df_valid = pd.DataFrame(valid_stations_rows)

    df_districts, tier_counts = compute_all_districts_telemetry(districts_list, df_valid)
    print(f"IDW Tier Distribution across all {len(districts_list)} districts:")
    for tier in ["Measured", "Estimated", "Low confidence", "No data"]:
        cnt = tier_counts.get(tier, 0)
        pct = (cnt / len(districts_list)) * 100.0
        print(f"  - {tier:<15s}: {cnt:>3d} districts ({pct:>5.1f}%)")
    print(f"Total: {sum(tier_counts.values())} districts")

    # Additional summary of ranked districts
    df_ranked = df_districts[df_districts["AQI"].notna()].sort_values("AQI", ascending=False)
    print(f"Districts with calculated AQI: {len(df_ranked)}")
    print("Top 5 Highest AQI Districts:")
    for i, (_, row) in enumerate(df_ranked.head(5).iterrows(), 1):
        print(f"  {i}. {row['District']}, {row['State']}: AQI {row['AQI']:.0f} [{row['Tier']}] (Nearest: {row['Nearest_Station']}, {row['Distance_km']:.1f} km)")
    print("Top 5 Lowest AQI Districts:")
    for i, (_, row) in enumerate(df_ranked.tail(5).iterrows(), 1):
        print(f"  {i}. {row['District']}, {row['State']}: AQI {row['AQI']:.0f} [{row['Tier']}] (Nearest: {row['Nearest_Station']}, {row['Distance_km']:.1f} km)")
    
    # 4 districts with No data:
    df_nodata = df_districts[df_districts["Tier"] == "No data"]
    if not df_nodata.empty:
        print("\nDistricts with 'No data' tier (>250 km from nearest station):")
        for i, (_, row) in enumerate(df_nodata.iterrows(), 1):
            print(f"  {i}. {row['District']}, {row['State']} (Nearest: {row['Nearest_Station']}, {row['Distance_km']:.1f} km)")

if __name__ == "__main__":
    run_diagnostics()
