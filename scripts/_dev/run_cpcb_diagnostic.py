import sys
import os
import json

# Ensure workspace root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cpcb_live_api import fetch_live_cpcb_stations, _load_raw_cache, _process_records_into_stations

print("=== STARTING LIVE CPCB PAGINATED FETCH ===")
df, status, msg = fetch_live_cpcb_stations(force_refresh=False)
print("STATUS:", status)
print("MESSAGE:", msg)

raw_records, total, next_offset, is_complete, ts = _load_raw_cache()
print(f"Raw Cache Check -> Fetched: {len(raw_records)}, Total: {total}, Next Offset: {next_offset}, Is Complete: {is_complete}")

valid_stations, stats = _process_records_into_stations(raw_records, return_stats=True)
print("\n=== DIAGNOSTIC OUTPUT ===")
print(f"(1) Total records data.gov.in API says exist: {total}")
print(f"(2) Number of records actually fetched: {len(raw_records)}")
print(f"(3) Number of unique stations: {stats.get('unique_stations')}")
print("(4) Stations dropped by each rule:")
print(f"    - Fewer than 3 pollutants: {stats.get('dropped_fewer_than_3')}")
print(f"    - No PM2.5/PM10: {stats.get('dropped_no_pm')}")
print(f"    - Suspect value: {stats.get('stations_with_suspect')} stations reported suspect values ({stats.get('dropped_due_to_suspect')} dropped specifically due to suspect values)")
if stats.get('dropped_missing_coords', 0) > 0:
    print(f"    - Missing coordinates: {stats.get('dropped_missing_coords')}")
print(f"    - Valid stations meeting all rules: {stats.get('valid_stations_count')}")

