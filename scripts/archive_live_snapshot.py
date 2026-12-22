import os
import sys
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# Add repository root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import fetch_live_cpcb_stations

ARCHIVE_PATH = os.path.join("data", "live_archive.csv")

def archive_snapshot():
    """
    Appends the latest live CPCB stations reading to data/live_archive.csv
    with an ISO timestamp.
    """
    os.makedirs("data", exist_ok=True)
    snapshot_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{snapshot_time}] Archiving live CPCB station snapshot...")

    df_stations, status, msg = fetch_live_cpcb_stations(limit=3000)
    if df_stations is None or df_stations.empty:
        print(f"[{snapshot_time}] No live stations fetched: {msg}")
        return False

    records = []
    for _, row in df_stations.iterrows():
        records.append({
            "snapshot_timestamp": snapshot_time,
            "station": row.get("station"),
            "city": row.get("city"),
            "state": row.get("state"),
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "aqi": row.get("aqi"),
            "pm25": row.get("pm25"),
            "pm10": row.get("pm10"),
            "no2": row.get("no2"),
            "so2": row.get("so2"),
            "co": row.get("co"),
            "nh3": row.get("nh3"),
            "ozone": row.get("ozone"),
            "station_timestamp": row.get("timestamp"),
            "source": row.get("source", "Live CPCB Station")
        })

    df_archive = pd.DataFrame(records)
    file_exists = os.path.exists(ARCHIVE_PATH)

    if file_exists:
        df_archive.to_csv(ARCHIVE_PATH, mode="a", header=False, index=False)
    else:
        df_archive.to_csv(ARCHIVE_PATH, mode="w", header=True, index=False)

    print(f"[{snapshot_time}] Successfully appended {len(df_archive)} station readings to {ARCHIVE_PATH}.")
    return True

if __name__ == "__main__":
    archive_snapshot()

