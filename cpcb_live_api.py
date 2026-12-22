import os
import json
import time
import tempfile
import urllib.request
import urllib.parse
import urllib.error
import http.client
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

DATA_GOV_RESOURCE_ID = "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
CACHE_FILE = os.path.join("data", "cpcb_live_cache.json")
RAW_CACHE_FILE = os.path.join("data", "cpcb_raw_records.json")
CACHE_TTL_SECONDS = 900  # 15 minutes TTL for processed stations
RAW_CACHE_TTL_SECONDS = 86400  # 24 hours TTL for raw records resume cache

# CPCB Maximum concentration thresholds (suspect sensor ceiling)
CPCB_CEILINGS = {
    "PM2.5": 500.0,
    "PM10": 1000.0,
    "NO2": 500.0,
    "SO2": 2000.0,
    "CO": 50.0,
    "NH3": 2400.0,
    "OZONE": 1000.0
}

def get_api_key():
    """Retrieves the data.gov.in API key from environment variables."""
    return os.getenv("DATA_GOV_IN_API_KEY", "").strip()

def calculate_cpcb_subindex_aqi(pm25=None, pm10=None, no2=None, so2=None, co=None, nh3=None, ozone=None):
    """
    Calculates CPCB National Air Quality Index (NAQI) sub-indices and overall AQI.
    Strict CPCB NAQI rules:
    1. Overall AQI requires at least THREE valid pollutants.
    2. At least one must be PM2.5 or PM10.
    3. Any negative concentration or value exceeding the top CPCB ceiling is suspect/rejected.
    4. AQI is the maximum of the valid sub-indices.
    5. Returns None if requirements are not met (never returns a default placeholder).
    """
    valid_subs = {}

    # 1. PM2.5
    if pm25 is not None and not np.isnan(pm25):
        try:
            val = float(pm25)
            if 0.0 <= val <= CPCB_CEILINGS["PM2.5"]:
                if val <= 30: ipm25 = val * (50.0 / 30.0)
                elif val <= 60: ipm25 = 50.0 + (val - 30.0) * (50.0 / 30.0)
                elif val <= 90: ipm25 = 100.0 + (val - 60.0) * (100.0 / 30.0)
                elif val <= 120: ipm25 = 200.0 + (val - 90.0) * (100.0 / 30.0)
                elif val <= 250: ipm25 = 300.0 + (val - 120.0) * (100.0 / 130.0)
                elif val <= 380: ipm25 = 400.0 + (val - 250.0) * (100.0 / 130.0)
                else: ipm25 = 500.0
                valid_subs["pm25"] = ipm25
        except (ValueError, TypeError):
            pass

    # 2. PM10
    if pm10 is not None and not np.isnan(pm10):
        try:
            val = float(pm10)
            if 0.0 <= val <= CPCB_CEILINGS["PM10"]:
                if val <= 50: ipm10 = val
                elif val <= 100: ipm10 = val
                elif val <= 250: ipm10 = 100.0 + (val - 100.0) * (100.0 / 150.0)
                elif val <= 350: ipm10 = 200.0 + (val - 250.0) * (100.0 / 100.0)
                elif val <= 430: ipm10 = 300.0 + (val - 350.0) * (100.0 / 80.0)
                elif val <= 500: ipm10 = 400.0 + (val - 430.0) * (100.0 / 70.0)
                else: ipm10 = 500.0
                valid_subs["pm10"] = ipm10
        except (ValueError, TypeError):
            pass

    # 3. NO2
    if no2 is not None and not np.isnan(no2):
        try:
            val = float(no2)
            if 0.0 <= val <= CPCB_CEILINGS["NO2"]:
                if val <= 40: ino2 = val * (50.0 / 40.0)
                elif val <= 80: ino2 = 50.0 + (val - 40.0) * (50.0 / 40.0)
                elif val <= 180: ino2 = 100.0 + (val - 80.0) * (100.0 / 100.0)
                elif val <= 280: ino2 = 200.0 + (val - 180.0) * (100.0 / 100.0)
                elif val <= 400: ino2 = 300.0 + (val - 280.0) * (100.0 / 120.0)
                else: ino2 = 400.0 + (val - 400.0) * (100.0 / 100.0)
                valid_subs["no2"] = ino2
        except (ValueError, TypeError):
            pass

    # 4. SO2
    if so2 is not None and not np.isnan(so2):
        try:
            val = float(so2)
            if 0.0 <= val <= CPCB_CEILINGS["SO2"]:
                if val <= 40: iso2 = val * (50.0 / 40.0)
                elif val <= 80: iso2 = 50.0 + (val - 40.0) * (50.0 / 40.0)
                elif val <= 380: iso2 = 100.0 + (val - 80.0) * (100.0 / 300.0)
                elif val <= 800: iso2 = 200.0 + (val - 380.0) * (100.0 / 420.0)
                elif val <= 1600: iso2 = 300.0 + (val - 800.0) * (100.0 / 800.0)
                else: iso2 = 400.0 + (val - 1600.0) * (100.0 / 400.0)
                valid_subs["so2"] = iso2
        except (ValueError, TypeError):
            pass

    # 5. CO
    # CO excluded: unit unverified in the data.gov.in feed
    # Ambient CO in live data.gov.in feed has unverified units (ranges 2-133, median 39,
    # 10x-50x higher than ambient mg/m3), which causes severe artificial saturation if treated as mg/m3.
    # Excluded from instant AQI evaluation per CPCB rules until units are officially standardized.

    # 6. NH3
    if nh3 is not None and not np.isnan(nh3):
        try:
            val = float(nh3)
            if 0.0 <= val <= CPCB_CEILINGS["NH3"]:
                if val <= 200: inh3 = val * (50.0 / 200.0)
                elif val <= 400: inh3 = 50.0 + (val - 200.0) * (50.0 / 200.0)
                elif val <= 800: inh3 = 100.0 + (val - 400.0) * (100.0 / 400.0)
                elif val <= 1200: inh3 = 200.0 + (val - 800.0) * (100.0 / 400.0)
                elif val <= 1800: inh3 = 300.0 + (val - 1200.0) * (100.0 / 600.0)
                else: inh3 = 400.0 + (val - 1800.0) * (100.0 / 600.0)
                valid_subs["nh3"] = inh3
        except (ValueError, TypeError):
            pass

    # 7. OZONE
    if ozone is not None and not np.isnan(ozone):
        try:
            val = float(ozone)
            if 0.0 <= val <= CPCB_CEILINGS["OZONE"]:
                if val <= 50: io3 = val * (50.0 / 50.0)
                elif val <= 100: io3 = 50.0 + (val - 50.0) * (50.0 / 50.0)
                elif val <= 168: io3 = 100.0 + (val - 100.0) * (100.0 / 68.0)
                elif val <= 208: io3 = 200.0 + (val - 168.0) * (100.0 / 40.0)
                elif val <= 748: io3 = 300.0 + (val - 208.0) * (100.0 / 540.0)
                else: io3 = 400.0 + (val - 748.0) * (100.0 / 252.0)
                valid_subs["ozone"] = io3
        except (ValueError, TypeError):
            pass

    # CPCB Rule Check: minimum 3 pollutants, at least one PM
    has_pm = ("pm25" in valid_subs) or ("pm10" in valid_subs)
    if len(valid_subs) >= 3 and has_pm:
        return round(float(max(valid_subs.values())))
    return None

def _process_records_into_stations(raw_records, return_stats=False):
    """
    Groups raw pollutant records by station after all records are fetched,
    and applies strict CPCB NAQI rules:
      - 3+ valid criteria pollutants
      - At least one PM (PM2.5 or PM10)
      - Discards suspect values (negative or exceeding top CPCB breakpoint ceiling)
      - Valid geographical coordinates required
    """
    stations_map = {}
    for item in raw_records:
        st_name = item.get("station") or item.get("station_name") or "Unknown Station"
        city = item.get("city") or "Unknown City"
        state = item.get("state") or "Unknown State"
        
        # Latitude and longitude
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
                "timestamp": item.get("last_update") or item.get("updated_date") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "pm25": None,
                "pm10": None,
                "no2": None,
                "so2": None,
                "co": None,
                "nh3": None,
                "ozone": None,
                "aqi": None,
                "raw_pollutants": {},
                "suspect_pollutants": {},
                "source": "Live CPCB Station (data.gov.in)"
            }

        # Keep valid coordinates if found in any pollutant row for this station
        if stations_map[st_name]["latitude"] is None and lat is not None:
            stations_map[st_name]["latitude"] = lat
            stations_map[st_name]["longitude"] = lon

        # Parse pollutant value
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
                stations_map[st_name]["pm25"] = val
            elif "PM10" in p_id:
                canonical = "PM10"
                stations_map[st_name]["pm10"] = val
            elif "NO2" in p_id:
                canonical = "NO2"
                stations_map[st_name]["no2"] = val
            elif "SO2" in p_id:
                canonical = "SO2"
                stations_map[st_name]["so2"] = val
            elif "CO" in p_id:
                canonical = "CO"
                stations_map[st_name]["co"] = val
            elif "NH3" in p_id:
                canonical = "NH3"
                stations_map[st_name]["nh3"] = val
            elif "OZONE" in p_id or "O3" in p_id:
                canonical = "OZONE"
                stations_map[st_name]["ozone"] = val
            elif "AQI" in p_id:
                stations_map[st_name]["aqi"] = val

            if canonical:
                stations_map[st_name]["raw_pollutants"][canonical] = val
                ceiling = CPCB_CEILINGS.get(canonical, 1000.0)
                if val < 0.0 or val > ceiling:
                    stations_map[st_name]["suspect_pollutants"][canonical] = val

    # Diagnostic rule tracking
    dropped_fewer_than_3 = 0
    dropped_no_pm = 0
    stations_with_suspect = 0
    dropped_due_to_suspect = 0
    dropped_missing_coords = 0
    valid_stations = []

    for st_name, d in stations_map.items():
        suspects = d["suspect_pollutants"]
        raw_p = d["raw_pollutants"]
        has_suspect = len(suspects) > 0
        if has_suspect:
            stations_with_suspect += 1

        calc_aqi = calculate_cpcb_subindex_aqi(
            pm25=d["pm25"], pm10=d["pm10"], no2=d["no2"],
            so2=d["so2"], co=d["co"], nh3=d["nh3"], ozone=d["ozone"]
        )
        d["aqi"] = calc_aqi
        d["aqi_label"] = "Instant AQI (hourly reading, CO excluded)"

        # Evaluate validity criteria
        # CO excluded: unit unverified in the data.gov.in feed
        valid_keys = [k for k in raw_p.keys() if k != "CO" and k not in suspects]
        has_valid_pm = ("PM2.5" in valid_keys) or ("PM10" in valid_keys)

        raw_had_3_and_pm = (len([k for k in raw_p.keys() if k != "CO"]) >= 3) and (("PM2.5" in raw_p) or ("PM10" in raw_p))
        valid_has_3_and_pm = (len(valid_keys) >= 3) and has_valid_pm

        if len(valid_keys) < 3:
            dropped_fewer_than_3 += 1
            if has_suspect and raw_had_3_and_pm and not valid_has_3_and_pm:
                dropped_due_to_suspect += 1
        elif not has_valid_pm:
            dropped_no_pm += 1
            if has_suspect and (("PM2.5" in suspects) or ("PM10" in suspects)):
                dropped_due_to_suspect += 1
        elif d["latitude"] is None or d["longitude"] is None:
            dropped_missing_coords += 1
        elif d["aqi"] is not None:
            valid_stations.append(d)

    stats = {
        "total_records": len(raw_records),
        "unique_stations": len(stations_map),
        "dropped_fewer_than_3": dropped_fewer_than_3,
        "dropped_no_pm": dropped_no_pm,
        "stations_with_suspect": stations_with_suspect,
        "dropped_due_to_suspect": dropped_due_to_suspect,
        "dropped_missing_coords": dropped_missing_coords,
        "valid_stations_count": len(valid_stations)
    }

    if return_stats:
        return valid_stations, stats
    return valid_stations

def _load_raw_cache():
    """Loads raw records from local disk file (no database server) to resume previous runs."""
    if os.path.exists(RAW_CACHE_FILE):
        try:
            with open(RAW_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                ts = data.get("timestamp", 0)
                if (time.time() - ts) < RAW_CACHE_TTL_SECONDS:
                    return (
                        data.get("records", []),
                        data.get("total", None),
                        data.get("next_offset", 0),
                        data.get("is_complete", False),
                        ts
                    )
        except Exception:
            pass
    return [], None, 0, False, 0

def _save_raw_cache(raw_records, total, next_offset, is_complete):
    """Caches raw records in a local file so a failed or throttled run can resume."""
    try:
        os.makedirs("data", exist_ok=True)
        with open(RAW_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": time.time(),
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total": total,
                "records_fetched": len(raw_records),
                "next_offset": next_offset,
                "is_complete": is_complete,
                "records": raw_records
            }, f)
    except Exception:
        pass

class TimestampStr(str):
    def __new__(cls, val, dt=None):
        s = super().__new__(cls, str(val) if val is not None else "")
        s.dt = dt
        return s

    def __rsub__(self, other):
        if isinstance(other, datetime) and self.dt:
            return other - self.dt
        return NotImplemented

    def strftime(self, fmt):
        return self.dt.strftime(fmt) if self.dt else str(self)


def _parse_timestamp(val):
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (datetime, pd.Timestamp)):
        return val.to_pydatetime() if hasattr(val, "to_pydatetime") else val
    val_str = str(val).strip()
    for fmt in ("%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(val_str, fmt)
        except ValueError:
            pass
    try:
        dt = pd.to_datetime(val_str, format="mixed")
        return dt.to_pydatetime() if hasattr(dt, "to_pydatetime") else dt
    except Exception:
        return None


def load_saved_cpcb_snapshot():
    """
    Dashboard path (no network on page load):
    Loads the saved snapshot from CACHE_FILE.
    Computes newest_reading (max station timestamp in data), age_hours (now minus newest_reading),
    and status 'FRESH' (< 3 h), 'STALE' (3-24 h), or 'OLD' (> 24 h).
    Never labels an old snapshot 'SUCCESS_CACHED' or 'Live sync'.
    """
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                cached = json.load(f)
            cached_time = cached.get("timestamp", 0)
            records = cached.get("records", [])
            total_rec = cached.get("total_records", len(records))
            fetched_rec = cached.get("records_fetched", len(records))
            updated_at_str = cached.get("updated_at") or (
                datetime.fromtimestamp(cached_time).strftime("%Y-%m-%d %H:%M:%S") if cached_time else None
            )

            if records:
                df = pd.DataFrame(records)
                dts = []
                for r in records:
                    ts_val = r.get("timestamp") or r.get("last_update") or r.get("updated_date")
                    parsed = _parse_timestamp(ts_val)
                    if parsed is not None:
                        dts.append(parsed)

                now = datetime.now()
                if dts:
                    newest_dt = max(dts)
                    newest_reading = TimestampStr(newest_dt.strftime("%Y-%m-%d %H:%M:%S"), newest_dt)
                    age_hours = max(0.0, (now - newest_dt).total_seconds() / 3600.0)
                elif cached_time:
                    newest_dt = datetime.fromtimestamp(cached_time)
                    newest_reading = TimestampStr(newest_dt.strftime("%Y-%m-%d %H:%M:%S"), newest_dt)
                    age_hours = max(0.0, (now - newest_dt).total_seconds() / 3600.0)
                else:
                    newest_dt = None
                    newest_reading = None
                    age_hours = float("inf")

                if age_hours < 3.0:
                    status = "FRESH"
                    msg = f"Saved snapshot (FRESH): latest reading {newest_reading} ({age_hours:.1f}h ago). Loaded {len(df)} stations."
                elif age_hours <= 24.0:
                    status = "STALE"
                    msg = f"Saved snapshot (STALE): latest reading {newest_reading} ({age_hours:.1f}h ago). Loaded {len(df)} stations."
                else:
                    status = "OLD"
                    days_old = age_hours / 24.0
                    day_unit = "day" if f"{days_old:.0f}" == "1" else "days"
                    msg = f"Saved snapshot (OLD): latest reading {newest_reading} ({days_old:.0f} {day_unit} old). Loaded {len(df)} stations."

                df.attrs["newest_reading"] = newest_reading
                df.attrs["age_hours"] = age_hours
                df.attrs["status"] = status
                df.attrs["records_fetched"] = fetched_rec
                df.attrs["total_records"] = total_rec
                df.attrs["is_cached"] = True
                df.attrs["cached_at"] = updated_at_str

                return df, status, msg
        except Exception:
            pass

    df_empty = pd.DataFrame()
    df_empty.attrs["newest_reading"] = None
    df_empty.attrs["age_hours"] = float("inf")
    df_empty.attrs["status"] = "OLD"
    df_empty.attrs["records_fetched"] = 0
    df_empty.attrs["total_records"] = 0
    df_empty.attrs["is_cached"] = True
    df_empty.attrs["cached_at"] = None
    return df_empty, "OLD", "No saved CPCB snapshot available."


get_saved_cpcb_snapshot = load_saved_cpcb_snapshot
load_cpcb_saved_snapshot = load_saved_cpcb_snapshot


def _load_cache():
    """Loads cached processed stations from local disk if available and fresh."""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                cached = json.load(f)
                cached_time = cached.get("timestamp", 0)
                records = cached.get("records", [])
                total_rec = cached.get("total_records", len(records))
                fetched_rec = cached.get("records_fetched", len(records))
                updated_at_str = cached.get("updated_at") or (datetime.fromtimestamp(cached_time).strftime("%Y-%m-%d %H:%M:%S") if cached_time else None)
                if records:
                    df = pd.DataFrame(records)
                    dts = []
                    for r in records:
                        ts_val = r.get("timestamp") or r.get("last_update") or r.get("updated_date")
                        parsed = _parse_timestamp(ts_val)
                        if parsed is not None:
                            dts.append(parsed)
                    now = datetime.now()
                    if dts:
                        newest_dt = max(dts)
                        newest_reading = TimestampStr(newest_dt.strftime("%Y-%m-%d %H:%M:%S"), newest_dt)
                        age_hours = max(0.0, (now - newest_dt).total_seconds() / 3600.0)
                    elif cached_time:
                        newest_dt = datetime.fromtimestamp(cached_time)
                        newest_reading = TimestampStr(newest_dt.strftime("%Y-%m-%d %H:%M:%S"), newest_dt)
                        age_hours = max(0.0, (now - newest_dt).total_seconds() / 3600.0)
                    else:
                        newest_reading = None
                        age_hours = float("inf")

                    status = "FRESH" if age_hours < 3.0 else ("STALE" if age_hours <= 24.0 else "OLD")
                    df.attrs["records_fetched"] = fetched_rec
                    df.attrs["total_records"] = total_rec
                    df.attrs["is_cached"] = True
                    df.attrs["cached_at"] = updated_at_str
                    df.attrs["newest_reading"] = newest_reading
                    df.attrs["age_hours"] = age_hours
                    df.attrs["status"] = status

                    if (time.time() - cached_time < CACHE_TTL_SECONDS) and (age_hours < 3.0):
                        return df, "SUCCESS_CACHED", f"Loaded {fetched_rec:,} of {total_rec:,} records ({len(df)} stations from local cache)."
                    else:
                        return df, "STALE_CACHE", f"Stale cache available (from {updated_at_str}, newest reading {newest_reading})."
        except Exception:
            pass
    return None, None, None

def _save_cache(station_records, records_fetched=None, total_records=None, is_complete=True, force=False):
    """
    Saves aggregated station records to disk atomically.
    Writes to a temp file in the same folder and replaces CACHE_FILE
    only when is_complete is True.
    If len(station_records) < 0.80 * old_station_count and not force,
    does NOT replace CACHE_FILE and returns (False, "SUSPICIOUS_SMALLER", msg).
    """
    if not is_complete:
        return False, "INCOMPLETE", "Snapshot is incomplete; cache not saved."

    # Suspicious smaller protection on disk cache:
    if not force and os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                old_cache = json.load(f)
                old_records = old_cache.get("records", [])
                old_station_count = len(old_records)
                if old_station_count > 0 and len(station_records) < 0.80 * old_station_count:
                    msg = f"new snapshot has {len(station_records)} stations, old has {old_station_count}; old snapshot kept"
                    return False, "SUSPICIOUS_SMALLER", msg
        except Exception:
            pass

    try:
        cache_dir = os.path.dirname(os.path.abspath(CACHE_FILE))
        os.makedirs(cache_dir, exist_ok=True)
        fd, temp_file_path = tempfile.mkstemp(dir=cache_dir, prefix="cpcb_cache_", suffix=".tmp")
        try:
            with open(fd, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": time.time(),
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "records_fetched": records_fetched or len(station_records),
                    "total_records": total_records or len(station_records),
                    "records": station_records
                }, f, indent=2)
            os.replace(temp_file_path, CACHE_FILE)
            return True, "SUCCESS", "Cache saved successfully."
        except Exception:
            if os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                except Exception:
                    pass
            raise
    except Exception as e:
        return False, "ERROR", str(e)


def fetch_live_cpcb_stations(limit=None, force_refresh=False, page_size=100, force=False):
    """
    Pulls live CPCB station data across India from data.gov.in API.
    Resource: 'Real-time Air Quality Index from Various Locations'
    Resource ID: 3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69

    - Resumes from data/cpcb_raw_records.json if a previous fetch was interrupted.
    - Paginates with configurable page_size (default 100) and offset stepping by len(recs) until offset reaches total.
    - Automatically adapts to smaller page size if API returns fewer records than requested.
    - Falls back to page_size=10 if first request with page_size > 10 fails or returns 0 records.
    - HTTP 401 or 403 stops immediately without retrying (status ACCESS_DENIED).
    - Up to 5 attempts per offset on HTTP 429 backoff (15s, 30s, 60s, 120s, 240s, or Retry-After capped at 300s).
    - Other HTTP errors (5xx/etc.) and exceptions retry up to 5 times per offset (3s, 6s, 12s, 24s, 48s), then fail with FETCH_FAILED.
    - Delay of about 1 second between normal requests.
    - Groups records by station ID after all records are fetched, and then applies CPCB NAQI rules.
    - Returns records_fetched / total (e.g. '3,682 of 3,682') so the app never hides partial data.
    """
    # If local processed cache exists, serve immediately for fast startup only if fresh
    if not force_refresh:
        df_cached, c_status, c_msg = _load_cache()
        if df_cached is not None and not df_cached.empty:
            if c_status == "SUCCESS_CACHED":
                return df_cached, "SUCCESS_CACHED", c_msg

    raw_records, cached_total, next_offset, is_complete, ts = _load_raw_cache()

    # If complete and fresh, serve directly
    if is_complete and not force_refresh and (time.time() - ts < CACHE_TTL_SECONDS) and raw_records:
        valid_stations, stats = _process_records_into_stations(raw_records, return_stats=True)
        df_res = pd.DataFrame(valid_stations)
        tot_cnt = cached_total or len(raw_records)
        df_res.attrs["records_fetched"] = len(raw_records)
        df_res.attrs["total_records"] = tot_cnt
        df_res.attrs["diagnostic_stats"] = stats
        df_res.attrs["is_cached"] = True
        df_res.attrs["cached_at"] = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else None
        state_cnt = df_res["state"].nunique() if ("state" in df_res.columns and not df_res.empty) else 0
        msg = f"Live sync: {len(raw_records):,} of {tot_cnt:,} records fetched (complete cache, {len(df_res)} valid continuous stations across {state_cnt} states from data.gov.in). Instant AQI (hourly reading, CO excluded)."
        return df_res, "SUCCESS", msg

    api_key = get_api_key()
    if not api_key:
        if raw_records:
            valid_stations, stats = _process_records_into_stations(raw_records, return_stats=True)
            df_res = pd.DataFrame(valid_stations)
            tot_cnt = cached_total or len(raw_records)
            df_res.attrs["records_fetched"] = len(raw_records)
            df_res.attrs["total_records"] = tot_cnt
            df_res.attrs["diagnostic_stats"] = stats
            df_res.attrs["is_cached"] = True
            df_res.attrs["is_complete"] = is_complete
            df_res.attrs["cached_at"] = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else None
            if not is_complete:
                status_tag = "PARTIAL_FETCH"
            elif ts and time.time() - ts < CACHE_TTL_SECONDS:
                status_tag = "SUCCESS"
            else:
                status_tag = "STALE_CACHE"
            return df_res, status_tag, f"Using cached raw records ({len(raw_records):,} of {tot_cnt:,} records, missing API key)."
        return None, "API_KEY_MISSING", "No data.gov.in API key provided."

    initial_total = cached_total if (not force_refresh and cached_total) else None
    max_total = cached_total if (not force_refresh and cached_total) else None
    restarts = 0
    total_drop_occurred = False

    while restarts <= 2:
        attempt_initial_total = None
        all_raw_records = list(raw_records) if (not force_refresh and raw_records and restarts == 0) else []
        current_offset = next_offset if (not force_refresh and all_raw_records and restarts == 0) else 0
        total = max_total if (not force_refresh and max_total and restarts == 0) else (cached_total if (not force_refresh and cached_total and restarts == 0) else None)

        current_page_size = int(page_size) if page_size and page_size > 0 else 10
        if restarts == 0:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Using API page_size={current_page_size}", flush=True)

        is_first_request = True
        consecutive_429 = 0
        consecutive_other_errors = 0
        short_page_retries = 0
        SHORT_PAGE_DELAYS = [5, 10, 20]
        RETRY_DELAYS_429 = [15, 30, 60, 120, 240]
        OTHER_ERROR_DELAYS = [3, 6, 12, 24, 48]

        conn = http.client.HTTPSConnection("api.data.gov.in", timeout=15)
        restart_triggered = False

        while True:
            # Stop condition: offset reached total
            if total is not None and current_offset >= total:
                break

            # Stop condition only if an explicit small test limit was requested (e.g. unit tests)
            if limit is not None and limit < 100 and current_offset >= limit:
                break

            params = {
                "api-key": api_key,
                "format": "json",
                "limit": str(current_page_size),
                "offset": str(current_offset)
            }
            query_string = urllib.parse.urlencode(params)

            try:
                conn.request("GET", f"/resource/{DATA_GOV_RESOURCE_ID}?{query_string}", headers={'User-Agent': 'VayuDrishti/1.0'})
                res = conn.getresponse()
                status_code = res.status

                if status_code == 200:
                    body = res.read().decode('utf-8')
                    data = json.loads(body)

                    # Requirement 3b & B3k: Update total and completeness rules
                    new_total = data.get("total")
                    if new_total is not None:
                        try:
                            new_total = int(new_total)
                            if initial_total is None:
                                initial_total = new_total
                                max_total = new_total
                                total = new_total
                                attempt_initial_total = new_total
                            elif attempt_initial_total is None:
                                attempt_initial_total = new_total
                                if max_total is None or new_total > max_total:
                                    max_total = new_total
                                total = max_total
                                if restarts >= 2 and initial_total is not None and new_total < 0.95 * initial_total:
                                    total_drop_occurred = True
                                    msg = f"dataset changed during fetch (total {initial_total} to {new_total})"
                                    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
                                    valid_stations, stats = _process_records_into_stations(all_raw_records, return_stats=True)
                                    df_res = pd.DataFrame(valid_stations)
                                    df_res.attrs["records_fetched"] = len(all_raw_records)
                                    df_res.attrs["total_records"] = max_total or initial_total
                                    df_res.attrs["diagnostic_stats"] = stats
                                    df_res.attrs["is_complete"] = False
                                    df_res.attrs["is_cached"] = False
                                    return df_res, "PARTIAL_FETCH", msg
                            else:
                                is_drop = (
                                    (attempt_initial_total is not None and new_total < 0.95 * attempt_initial_total)
                                    or (initial_total is not None and new_total < 0.95 * initial_total)
                                )
                                if is_drop:
                                    total_drop_occurred = True
                                    ref_initial = attempt_initial_total if (attempt_initial_total is not None and new_total < 0.95 * attempt_initial_total) else initial_total
                                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Total records dropped from {ref_initial} to {new_total} (>5% drop).", flush=True)
                                    if restarts < 2:
                                        restarts += 1
                                        print(f"[{datetime.now().strftime('%H:%M:%S')}] Waiting 120 seconds before restarting fetch from offset 0 (restart {restarts}/2)...", flush=True)
                                        time.sleep(120)
                                        restart_triggered = True
                                        break
                                    else:
                                        msg = f"dataset changed during fetch (total {initial_total} to {new_total})"
                                        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
                                        valid_stations, stats = _process_records_into_stations(all_raw_records, return_stats=True)
                                        df_res = pd.DataFrame(valid_stations)
                                        df_res.attrs["records_fetched"] = len(all_raw_records)
                                        df_res.attrs["total_records"] = max_total or initial_total
                                        df_res.attrs["diagnostic_stats"] = stats
                                        df_res.attrs["is_complete"] = False
                                        df_res.attrs["is_cached"] = False
                                        return df_res, "PARTIAL_FETCH", msg
                                elif new_total > total:
                                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Total records changed from {total} to {new_total}; continuing to offset {new_total}", flush=True)
                                    max_total = max(max_total, new_total)
                                    total = max_total
                        except (ValueError, TypeError):
                            pass

                    recs = data.get("records", [])

                    # Requirement 3: If very first request with page_size > 10 returns 0 records, retry with page_size=10
                    if is_first_request and current_page_size > 10 and not recs:
                        is_first_request = False
                        current_page_size = 10
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] First request with page_size > 10 returned 0 records; retrying with page_size={current_page_size}", flush=True)
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] API page_size changed to {current_page_size}", flush=True)
                        conn = http.client.HTTPSConnection("api.data.gov.in", timeout=15)
                        continue

                    # If first request with page_size > 10 returns records but fewer than page_size (e.g. API caps at 10)
                    if is_first_request and current_page_size > 10 and len(recs) > 0 and len(recs) < current_page_size:
                        current_page_size = len(recs)
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] API page_size changed to {current_page_size}", flush=True)

                    is_first_request = False

                    # Requirement 3a: Empty or short page before reaching total (current_offset + len(recs) < total)
                    if len(recs) < current_page_size and (total is not None and current_offset + len(recs) < total):
                        if short_page_retries < 3:
                            sleep_time = SHORT_PAGE_DELAYS[short_page_retries]
                            short_page_retries += 1
                            page_type = "Empty page" if not recs else f"Short page ({len(recs)}/{current_page_size} records)"
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] {page_type} at offset {current_offset} (attempt {short_page_retries}/3). Retrying in {sleep_time}s...", flush=True)
                            time.sleep(sleep_time)
                            conn = http.client.HTTPSConnection("api.data.gov.in", timeout=15)
                            continue
                        else:
                            msg = f"Fetch incomplete: stopped at offset {current_offset}, {len(all_raw_records)} of {total} records fetched."
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
                            valid_stations, stats = _process_records_into_stations(all_raw_records, return_stats=True)
                            df_res = pd.DataFrame(valid_stations)
                            df_res.attrs["records_fetched"] = len(all_raw_records)
                            df_res.attrs["total_records"] = total if total else len(all_raw_records)
                            df_res.attrs["diagnostic_stats"] = stats
                            df_res.attrs["is_complete"] = False
                            df_res.attrs["is_cached"] = False
                            return df_res, "PARTIAL_FETCH", msg

                    # Full page or final page reached: reset retry counter
                    short_page_retries = 0
                    all_raw_records.extend(recs)
                    consecutive_429 = 0
                    consecutive_other_errors = 0

                    current_offset += len(recs)

                    # Cache raw records immediately after every page so an interrupted run can resume
                    # Raw cache is never marked complete unless current_offset >= max_total and len(all_raw_records) >= 0.95 * max_total and not total_drop_occurred
                    is_raw_complete = bool(not total_drop_occurred and max_total is not None and max_total > 0 and current_offset >= max_total and len(all_raw_records) >= 0.95 * max_total)
                    _save_raw_cache(all_raw_records, max_total or total, current_offset, is_complete=is_raw_complete)
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Fetched offset {current_offset}/{total} (raw records: {len(all_raw_records)})", flush=True)

                    if total is not None and current_offset >= total:
                        break

                    # Delay of about 1 second between requests per instructions
                    time.sleep(1.0)

                elif status_code == 429:
                    consecutive_429 += 1
                    if consecutive_429 > 5:
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] data.gov.in 429 Rate Limit exceeded (5 attempts). Falling back to cached snapshot...", flush=True)
                        break

                    retry_after = res.getheader("Retry-After") if hasattr(res, "getheader") else None
                    if retry_after is None and hasattr(res, "headers") and res.headers:
                        retry_after = res.headers.get("Retry-After")
                    sleep_time = None
                    if retry_after:
                        try:
                            sleep_time = float(retry_after)
                        except (ValueError, TypeError):
                            sleep_time = None
                    if sleep_time is None:
                        sleep_time = RETRY_DELAYS_429[consecutive_429 - 1]

                    sleep_time = min(300.0, max(0.0, sleep_time))

                    print(f"[{datetime.now().strftime('%H:%M:%S')}] data.gov.in 429 Rate Limit at offset {current_offset} (attempt {consecutive_429}/5). Retrying in {sleep_time:.1f}s...", flush=True)
                    time.sleep(sleep_time)
                    conn = http.client.HTTPSConnection("api.data.gov.in", timeout=15)
                    continue

                elif status_code in (401, 403):
                    msg = f"data.gov.in refused the request (HTTP {status_code}). Check the API key and the network. Not retrying."
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
                    return None, "ACCESS_DENIED", msg

                else:
                    # Requirement 3: If very first request with page_size > 10 fails with a non-429 error, retry with page_size=10
                    if is_first_request and current_page_size > 10:
                        is_first_request = False
                        current_page_size = 10
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] First request with page_size > 10 failed with HTTP {status_code}; retrying with page_size={current_page_size}", flush=True)
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] API page_size changed to {current_page_size}", flush=True)
                        conn = http.client.HTTPSConnection("api.data.gov.in", timeout=15)
                        continue

                    consecutive_other_errors += 1
                    if consecutive_other_errors <= 5:
                        sleep_time = OTHER_ERROR_DELAYS[consecutive_other_errors - 1]
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] HTTP {status_code} at offset {current_offset} (attempt {consecutive_other_errors}/5). Retrying in {sleep_time}s...", flush=True)
                        time.sleep(sleep_time)

                    if consecutive_other_errors >= 5:
                        msg = f"Live fetch failed after 5 attempts at offset {current_offset} (HTTP {status_code})."
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
                        return None, "FETCH_FAILED", msg

                    conn = http.client.HTTPSConnection("api.data.gov.in", timeout=15)
                    continue

            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as e:
                if is_first_request and current_page_size > 10:
                    is_first_request = False
                    current_page_size = 10
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] First request with page_size > 10 failed with exception {type(e).__name__}; retrying with page_size={current_page_size}", flush=True)
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] API page_size changed to {current_page_size}", flush=True)
                    conn = http.client.HTTPSConnection("api.data.gov.in", timeout=15)
                    continue

                consecutive_other_errors += 1
                if consecutive_other_errors <= 5:
                    sleep_time = OTHER_ERROR_DELAYS[consecutive_other_errors - 1]
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Connection exception at offset {current_offset} (attempt {consecutive_other_errors}/5): {type(e).__name__}. Retrying in {sleep_time}s...", flush=True)
                    time.sleep(sleep_time)

                if consecutive_other_errors >= 5:
                    msg = f"Live fetch failed after 5 connection attempts at offset {current_offset}: {type(e).__name__}."
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
                    return None, "FETCH_FAILED", msg

                conn = http.client.HTTPSConnection("api.data.gov.in", timeout=15)
                continue

        if restart_triggered:
            continue
        break

    # Completeness condition:
    # Complete means records fetched >= 0.95 * max_total, never of the latest (smaller) total.
    is_complete = bool(not total_drop_occurred and max_total is not None and max_total > 0 and current_offset >= max_total and len(all_raw_records) >= 0.95 * max_total)

    # If the live fetch was interrupted, rate-limited, or incomplete, fall back or return PARTIAL_FETCH
    if not is_complete:
        if consecutive_429 > 5:
            df_cached, c_status, c_msg = _load_cache()
            if df_cached is not None and not df_cached.empty and (len(df_cached) >= len(all_raw_records) / 10):
                cached_ts = df_cached.attrs.get("cached_at") or "snapshot"
                tot_cnt = df_cached.attrs.get("total_records") or len(df_cached)
                rec_cnt = df_cached.attrs.get("records_fetched") or len(df_cached)
                status_tag = "SUCCESS_CACHED" if c_status == "SUCCESS_CACHED" else "STALE_CACHE"
                msg = f"Live sync rate-limited (HTTP 429). Displaying cached snapshot with {rec_cnt:,} of {tot_cnt:,} records ({len(df_cached)} stations from {cached_ts}). Instant AQI (hourly reading, CO excluded)."
                return df_cached, status_tag, msg

        valid_stations, stats = _process_records_into_stations(all_raw_records, return_stats=True)
        df_res = pd.DataFrame(valid_stations)
        tot_cnt = max_total if max_total else (total if total else len(all_raw_records))
        df_res.attrs["records_fetched"] = len(all_raw_records)
        df_res.attrs["total_records"] = tot_cnt
        df_res.attrs["diagnostic_stats"] = stats
        df_res.attrs["is_complete"] = False
        df_res.attrs["is_cached"] = False
        return df_res, "PARTIAL_FETCH", f"Partial fetch: {len(all_raw_records)} of {tot_cnt} records (stopped at offset {current_offset})."

    if not all_raw_records:
        df_cached, c_status, c_msg = _load_cache()
        if df_cached is not None and not df_cached.empty:
            cached_ts = df_cached.attrs.get("cached_at") or "snapshot"
            tot_cnt = df_cached.attrs.get("total_records") or len(df_cached)
            rec_cnt = df_cached.attrs.get("records_fetched") or len(df_cached)
            status_tag = "SUCCESS_CACHED" if c_status == "SUCCESS_CACHED" else "STALE_CACHE"
            if consecutive_429 > 0:
                msg = f"Live sync rate-limited (HTTP 429). Displaying cached snapshot with {rec_cnt:,} of {tot_cnt:,} records ({len(df_cached)} stations from {cached_ts}). Instant AQI (hourly reading, CO excluded)."
            else:
                msg = f"No live records returned. Displaying cached snapshot with {rec_cnt:,} of {tot_cnt:,} records ({len(df_cached)} stations from {cached_ts}). Instant AQI (hourly reading, CO excluded)."
            return df_cached, status_tag, msg
        return None, "NO_RECORDS", "data.gov.in returned 0 records."

    # Group records by station ID after all records are fetched, and then apply CPCB rules
    valid_stations, stats = _process_records_into_stations(all_raw_records, return_stats=True)
    tot_display = max_total if max_total else (total if total else len(all_raw_records))

    df_res = pd.DataFrame(valid_stations)
    df_res.attrs["records_fetched"] = len(all_raw_records)
    df_res.attrs["total_records"] = tot_display
    df_res.attrs["diagnostic_stats"] = stats
    df_res.attrs["is_complete"] = True
    df_res.attrs["is_cached"] = False
    df_res.attrs["cached_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    save_res = _save_cache(valid_stations, records_fetched=len(all_raw_records), total_records=tot_display, is_complete=True, force=force)
    if isinstance(save_res, tuple) and len(save_res) == 3:
        saved, save_status, save_msg = save_res
        if not saved and save_status == "SUSPICIOUS_SMALLER":
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Cache update rejected: {save_msg}", flush=True)
            return df_res, "SUSPICIOUS_SMALLER", save_msg

    state_cnt = df_res["state"].nunique() if ("state" in df_res.columns and not df_res.empty) else 0
    msg = f"Live sync: {len(all_raw_records):,} of {tot_display:,} records fetched (complete, {len(df_res)} valid continuous stations across {state_cnt} states from data.gov.in). Instant AQI (hourly reading, CO excluded)."
    return df_res, "SUCCESS", msg
