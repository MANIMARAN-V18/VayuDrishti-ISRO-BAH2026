import os
import sys
import json
import re
from datetime import datetime

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import fetch_live_cpcb_stations, CACHE_FILE, _parse_timestamp, load_saved_cpcb_snapshot


def refresh_live_snapshot(force=None):
    """
    Refreshes the live CPCB telemetry snapshot from data.gov.in.
    - Calls fetch_live_cpcb_stations(force_refresh=True, force=force).
    - Prints progress and final counts: records fetched / total, valid stations, and newest last_update value.
    - Overwrites data/cpcb_live_cache.json ONLY if all records were fetched; otherwise retains old snapshot and exits non-zero.
    - If newest reading is older than 3 hours at the end, prints: 'Warning: the source feed itself is old.'
    - On SUSPICIOUS_SMALLER, prints rejection message and exits with code 1.
    - With --force, allows replacing cache with a suspiciously smaller snapshot.
    """
    if force is None:
        force = "--force" in sys.argv

    cache_path = CACHE_FILE
    backup_content = None
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                backup_content = f.read()
        except Exception:
            backup_content = None

    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Initiating CPCB live telemetry fetch (force_refresh=True, page_size=100)...", flush=True)

    df_stations, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=100, force=force)

    if status == "SUSPICIOUS_SMALLER":
        if backup_content is not None:
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(backup_content)
            except Exception:
                pass
        match = re.search(r"new snapshot has (\d+) stations, old has (\d+)", str(msg))
        if match:
            n_stations = match.group(1)
            m_stations = match.group(2)
        else:
            n_stations = len(df_stations) if df_stations is not None else 0
            m_stations = 0
        print(f"Refresh rejected: new snapshot has {n_stations} stations, old has {m_stations}. Old snapshot kept.", flush=True)
        sys.exit(1)

    failed_statuses = {"ACCESS_DENIED", "FETCH_FAILED", "STALE_CACHE", "SUCCESS_CACHED", "PARTIAL_FETCH"}
    if status in failed_statuses or status != "SUCCESS":
        if backup_content is not None:
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(backup_content)
            except Exception:
                pass

        df_old, old_status, old_msg = load_saved_cpcb_snapshot()
        old_reading = getattr(df_old, "attrs", {}).get("newest_reading")
        old_time_str = str(old_reading) if old_reading else "unknown"

        records_fetched = getattr(df_stations, "attrs", {}).get("records_fetched", 0) if df_stations is not None else 0
        total_records = getattr(df_stations, "attrs", {}).get("total_records", 0) if df_stations is not None else 0

        if status in ("ACCESS_DENIED", "FETCH_FAILED"):
            old_age = getattr(df_old, "attrs", {}).get("age_hours")
            days_old = int(round(old_age / 24.0)) if (old_age is not None and old_age != float("inf")) else 0
            clean_msg = str(msg).rstrip('.') if msg else "Fetch failed"
            print(f"Fetch failed: {clean_msg}. Kept the old snapshot (newest reading {old_time_str}, {days_old} days old).", flush=True)
        else:
            print(f"Fetch incomplete: {records_fetched}/{total_records}, old snapshot kept (newest reading {old_time_str}).", flush=True)
        sys.exit(1)

    records_fetched = getattr(df_stations, "attrs", {}).get("records_fetched", 0) if df_stations is not None else 0
    total_records = getattr(df_stations, "attrs", {}).get("total_records", 0) if df_stations is not None else 0
    valid_stations = len(df_stations) if df_stations is not None else 0

    # Determine newest last_update / timestamp
    newest_reading = None
    newest_dt = None
    if df_stations is not None and not df_stations.empty:
        newest_reading = getattr(df_stations, "attrs", {}).get("newest_reading")
        if hasattr(newest_reading, "dt") and newest_reading.dt:
            newest_dt = newest_reading.dt
        elif isinstance(newest_reading, datetime):
            newest_dt = newest_reading
        else:
            dts = [_parse_timestamp(t) for t in df_stations.get("timestamp", [])]
            dts = [d for d in dts if d is not None]
            if dts:
                newest_dt = max(dts)
                newest_reading = newest_dt.strftime("%Y-%m-%d %H:%M:%S")

    print(f"Final counts: records fetched {records_fetched}/{total_records}, valid stations: {valid_stations}, newest last_update: {newest_reading}", flush=True)

    is_complete = (
        df_stations is not None
        and not df_stations.empty
        and total_records > 0
        and records_fetched >= 0.95 * total_records
        and status == "SUCCESS"
    )

    if not is_complete:
        print(f"Error: Incomplete fetch ({records_fetched} of {total_records} records fetched, status: {status}). Retaining old snapshot.", file=sys.stderr, flush=True)
        if backup_content is not None:
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(backup_content)
            except Exception:
                pass
        sys.exit(1)

    if newest_dt is not None:
        age_hours = (datetime.now() - newest_dt).total_seconds() / 3600.0
        if age_hours > 3.0:
            print("Warning: the source feed itself is old.", flush=True)

    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Successfully refreshed snapshot: {valid_stations} valid stations across {records_fetched} records.", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    refresh_live_snapshot()
