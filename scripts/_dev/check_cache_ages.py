import sys
sys.path.append('.')
import pandas as pd
from datetime import datetime
from cpcb_live_api import fetch_live_cpcb_stations
from alert_system import parse_station_datetime

df_stations, _, _ = fetch_live_cpcb_stations(limit=3000)
timestamps = [parse_station_datetime(s.get("timestamp")) for _, s in df_stations.iterrows()]
valid_ts = [t for t in timestamps if t]
print("Now:", datetime.now())
if valid_ts:
    print("Latest timestamp in cache:", max(valid_ts))
    print("Oldest timestamp in cache:", min(valid_ts))
    ages = [(datetime.now() - t).total_seconds() / 3600.0 for t in valid_ts]
    print(f"Min age: {min(ages):.1f} hours, Max age: {max(ages):.1f} hours")
    print(f"Stations with age < 3h: {sum(1 for a in ages if a < 3.0)}")
    print(f"Stations with age < 24h: {sum(1 for a in ages if a < 24.0)}")

