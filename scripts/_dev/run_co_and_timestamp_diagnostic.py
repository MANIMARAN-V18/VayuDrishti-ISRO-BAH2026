import sys
import os
import json
import re
import numpy as np
import pandas as pd

# Load raw records directly from disk
raw_cache_path = "data/cpcb_raw_records.json"
if not os.path.exists(raw_cache_path):
    print("Error: data/cpcb_raw_records.json not found.")
    sys.exit(1)

with open(raw_cache_path, "r", encoding="utf-8") as f:
    cache_data = json.load(f)

raw_records = cache_data.get("records", [])
print(f"Loaded {len(raw_records)} raw records from {raw_cache_path}")
print(f"Raw cache metadata: total={cache_data.get('total')}, updated_at='{cache_data.get('updated_at')}'")

# Find all CO records
co_records = []
non_co_records = []
for r in raw_records:
    pid = str(r.get("pollutant_id", "")).upper()
    if pid == "CO" or "CO" in pid:
        co_records.append(r)
    else:
        non_co_records.append(r)

print(f"Total raw pollutant records: {len(raw_records)}")
print(f"Total raw CO records: {len(co_records)}")

# 1. CO distribution across ALL stations reporting CO
station_co_map = {}
for r in co_records:
    st_name = r.get("station") or r.get("station_name")
    val_raw = r.get("pollutant_avg") or r.get("avg_value")
    try:
        val = float(val_raw) if val_raw is not None and str(val_raw).strip() not in ["NA", "None", ""] else None
    except (ValueError, TypeError):
        val = None
    
    if st_name and val is not None:
        station_co_map[st_name] = {
            "station": st_name,
            "city": r.get("city"),
            "state": r.get("state"),
            "co_val": val,
            "raw_record": r
        }

co_vals = [d["co_val"] for d in station_co_map.values()]
co_arr = np.array(co_vals)

print("\n" + "=" * 60)
print("1. CO DISTRIBUTION ACROSS ALL STATIONS REPORTING CO")
print("=" * 60)
print(f"Total unique stations reporting CO: {len(co_arr)}")
print(f"Minimum CO: {np.min(co_arr):.2f}")
print(f"25th Percentile: {np.percentile(co_arr, 25):.2f}")
print(f"50th Percentile (Median): {np.percentile(co_arr, 50):.2f}")
print(f"75th Percentile: {np.percentile(co_arr, 75):.2f}")
print(f"Maximum CO: {np.max(co_arr):.2f}")

below_10 = int(np.sum(co_arr < 10.0))
between_10_50 = int(np.sum((co_arr >= 10.0) & (co_arr <= 50.0)))
above_50 = int(np.sum(co_arr > 50.0))

print(f"\nBin Breakdown:")
print(f"  - Below 10.0 mg/m³: {below_10} stations ({below_10/len(co_arr)*100:.1f}%)")
print(f"  - Between 10.0 and 50.0 mg/m³: {between_10_50} stations ({between_10_50/len(co_arr)*100:.1f}%)")
print(f"  - Above 50.0 mg/m³ (Suspect / Exceeding ceiling): {above_50} stations ({above_50/len(co_arr)*100:.1f}%)")
print(f"  Total sum check: {below_10 + between_10_50 + above_50} == {len(co_arr)}")


# 2. For the 129 suspect-CO stations, count per state and per PCB
print("\n" + "=" * 60)
print("2. BREAKDOWN OF THE 129 SUSPECT-CO STATIONS (> 50 mg/m³)")
print("=" * 60)
suspect_stations = [d for d in station_co_map.values() if d["co_val"] > 50.0]
print(f"Total suspect stations: {len(suspect_stations)}")

# Count per state
state_counts = {}
pcb_counts = {}

# Regex to extract PCB acronyms like UPPCB, DPCC, MPCB, RSPCB, HSPCB, BSPCB, IITM, CPCB, etc.
pcb_pattern = re.compile(r'\b([A-Z]{3,6}(?:-[A-Z]+)?)\b')

for d in suspect_stations:
    st = d["state"] or "Unknown State"
    state_counts[st] = state_counts.get(st, 0) + 1
    
    st_name = d["station"]
    # Look for PCB in station name, typically after hyphen or at end
    # e.g. "Badarpur,Delhi-DPCC", "Thergaon, Pimpri Chinchwad - MPCB", "Anand Vihar, Hapur - UPPCB"
    matches = pcb_pattern.findall(st_name)
    board = "Other / Unspecified"
    if matches:
        # Filter common abbreviations
        candidate_boards = [m for m in matches if any(x in m for x in ["PCB", "PCC", "IITM", "CPCB", "NEERI"])]
        if candidate_boards:
            board = candidate_boards[-1]
        else:
            board = matches[-1]
    
    pcb_counts[board] = pcb_counts.get(board, 0) + 1

print("\nCount by State:")
for st, cnt in sorted(state_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  - {st:<25s}: {cnt:>3d} stations")

print("\nCount by Pollution Control Board / Operator:")
for pcb, cnt in sorted(pcb_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  - {pcb:<25s}: {cnt:>3d} stations")

print(f"\nIs it one network or many?")
if len(state_counts) > 1 or len(pcb_counts) > 1:
    print(f"ANSWER: It is distributed across MANY independent networks and State Boards ({len(state_counts)} states and {len(pcb_counts)} distinct board identifiers).")
else:
    print("ANSWER: It is confined to a single network.")


# 3. Print raw API records and check fields
print("\n" + "=" * 60)
print("3. FULL RAW API RECORDS (SUSPECT VS NORMAL CO)")
print("=" * 60)

# Suspect record:
suspect_example = suspect_stations[0]["raw_record"]
# Normal record:
normal_candidates = [d for d in station_co_map.values() if d["co_val"] <= 10.0]
normal_example = normal_candidates[0]["raw_record"]

print("\n--- SAMPLE SUSPECT CO RAW RECORD ---")
print(json.dumps(suspect_example, indent=2))

print("\n--- SAMPLE NORMAL CO RAW RECORD ---")
print(json.dumps(normal_example, indent=2))

print("\nField analysis:")
all_keys_in_records = set()
for r in raw_records[:100]:
    all_keys_in_records.update(r.keys())
print(f"Keys present in raw records: {sorted(list(all_keys_in_records))}")
has_unit = any("unit" in k.lower() for k in all_keys_in_records)
print(f"Does the record have a unit field? {'YES (' + str([k for k in all_keys_in_records if 'unit' in k.lower()]) + ')' if has_unit else 'NO (No unit or pollutant_unit field is provided by the API endpoint).'}")

print(f"Value fields present: {[k for k in all_keys_in_records if 'val' in k.lower() or 'avg' in k.lower() or 'min' in k.lower() or 'max' in k.lower() or 'pollutant' in k.lower()]}")
print(f"In cpcb_live_api.py, we read: pollutant_avg (fallback to avg_value).")


# 4. Confirm timestamp provenance
print("\n" + "=" * 60)
print("4. TIMESTAMP PROVENANCE CONFIRMATION")
print("=" * 60)
# Check timestamp field names in raw records
ts_keys = [k for k in all_keys_in_records if "time" in k.lower() or "date" in k.lower() or "update" in k.lower()]
print(f"Timestamp / date keys in raw API records: {ts_keys}")

# Sample timestamps directly from raw records
raw_timestamps = set()
for r in raw_records:
    for k in ts_keys:
        if r.get(k):
            raw_timestamps.add(f"{k} = '{r.get(k)}'")

print("Sample raw values for timestamp fields across records:")
for t in sorted(list(raw_timestamps))[:10]:
    print(f"  {t}")

print("\nCode provenance check:")
print("In cpcb_live_api.py:")
print("  item.get('last_update') or item.get('updated_date')")
print(f"Script run time was: {cache_data.get('updated_at')}")
print("API record last_update values were:")
sample_updates = set(r.get('last_update') for r in raw_records if r.get('last_update'))
for su in sample_updates:
    print(f"  API last_update: '{su}'")

