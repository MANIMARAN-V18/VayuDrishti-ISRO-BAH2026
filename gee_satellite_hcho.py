import os
import json
import time
import datetime
import numpy as np
from dotenv import load_dotenv

load_dotenv()

CACHE_FILE = os.path.join("data", "gee_hcho_cache.json")
CACHE_TTL_SECONDS = 21600  # 6 hours TTL
AVOGADRO_CM2_FACTOR = 6.022e19  # 1 mol/m^2 = 6.022e19 molecules/cm^2

_GEE_INITIALIZED = False

def init_gee():
    """Initializes Google Earth Engine with authenticated project."""
    global _GEE_INITIALIZED
    if _GEE_INITIALIZED:
        return True, "Earth Engine already initialized."

    try:
        import ee
        project_id = os.getenv("GEE_PROJECT_ID", "").strip()
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
        _GEE_INITIALIZED = True
        return True, "Earth Engine successfully initialized."
    except Exception as e:
        return False, f"GEE Initialization failed: {str(e)}"

def sanitize_geometry(geom):
    """
    Sanitizes GeoJSON geometry to ensure all linear rings have at least 4 coordinates,
    preventing Earth Engine MultiPolygon LinearRing validation errors.
    """
    if not geom or "type" not in geom:
        return None

    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        clean_rings = [ring for ring in coords if len(ring) >= 4]
        if not clean_rings:
            return None
        return {"type": "Polygon", "coordinates": clean_rings}
    elif gtype == "MultiPolygon":
        clean_polys = []
        for poly in coords:
            clean_rings = [ring for ring in poly if len(ring) >= 4]
            if clean_rings:
                clean_polys.append(clean_rings)
        if not clean_polys:
            return None
        return {"type": "MultiPolygon", "coordinates": clean_polys}
    return geom

def load_hcho_cache():
    """Loads 6-hour cached HCHO satellite telemetry if present and fresh."""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                ts = data.get("timestamp", 0)
                if (time.time() - ts) < CACHE_TTL_SECONDS:
                    return data.get("districts_hcho", {}), data.get("date_window", "")
        except Exception:
            pass
    return None, None

def load_hcho_cache_any_age():
    """Reads CACHE_FILE like load_hcho_cache but ignores TTL and returns (districts_hcho, date_window, age_days)."""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                ts = data.get("timestamp", 0)
                age_days = (time.time() - ts) / 86400.0 if ts else 0.0
                return data.get("districts_hcho", {}), data.get("date_window", ""), age_days
        except Exception:
            pass
    return None, None, None

def hcho_band(hcho_mol):
    """
    Categorizes Sentinel-5P HCHO column density into display bands.
    Thresholds in mol/m²: >= 3.0e-4 Very High, >= 2.0e-4 High, >= 1.2e-4 Moderate, else Low.
    Returns 'No Data' if hcho_mol is None or NaN.
    Bands are for display only, not a validated risk scale.
    """
    if hcho_mol is None or (isinstance(hcho_mol, float) and np.isnan(hcho_mol)):
        return "No Data"
    try:
        val = float(hcho_mol)
        if np.isnan(val):
            return "No Data"
    except (ValueError, TypeError):
        return "No Data"
    if val >= 3.0e-4:
        return "Very High"
    elif val >= 2.0e-4:
        return "High"
    elif val >= 1.2e-4:
        return "Moderate"
    else:
        return "Low"

def save_hcho_cache(districts_hcho, date_window):
    """Saves HCHO satellite results to disk cache with 6-hour TTL."""
    try:
        os.makedirs("data", exist_ok=True)
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": time.time(),
                "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "date_window": date_window,
                "label": "Sentinel-5P satellite, 14-day mean",
                "districts_hcho": districts_hcho
            }, f, indent=2)
    except Exception:
        pass

def fetch_all_districts_hcho_sentinel5p(districts_list, batch_size=200, force_refresh=False):
    """
    Queries Sentinel-5P Level-3 HCHO tropospheric column density across all district polygons.
    - ImageCollection: 'COPERNICUS/S5P/OFFL/L3_HCHO'
    - Band: 'tropospheric_HCHO_column_number_density' (mol/m^2)
    - 14-day temporal mean
    - reduceRegions with ee.Reducer.mean() at scale 5566 in batches of ~200 districts
    - Caches results for 6 hours
    - If a district returns null, displays 'Not available (no valid pass)' without filling in placeholders.
    """
    if not force_refresh:
        cached_res, cached_win = load_hcho_cache()
        if cached_res:
            return cached_res, cached_win, "Loaded from 6-hour Sentinel-5P GEE cache."
        else:
            cached_res, cached_win, age_days = load_hcho_cache_any_age()
            if cached_res:
                day_unit = "day" if f"{age_days:.0f}" == "1" else "days"
                return cached_res, cached_win, f"Cached, {age_days:.0f} {day_unit} old"

    ok, msg = init_gee()
    if not ok:
        return {}, "", msg

    import ee

    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=14)
    date_str_start = start_date.strftime("%Y-%m-%d")
    date_str_end = end_date.strftime("%Y-%m-%d")
    date_window = f"{date_str_start} to {date_str_end}"

    hcho_collection = (
        ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_HCHO")
        .select("tropospheric_HCHO_column_number_density")
        .filterDate(date_str_start, date_str_end)
    )
    mean_img = hcho_collection.mean()

    results = {}
    total_districts = len(districts_list)

    # Process in batches of ~200 districts
    for i in range(0, total_districts, batch_size):
        chunk = districts_list[i : i + batch_size]
        ee_features = []
        for d in chunk:
            key = f"{d['district']}_{d['state']}"
            clean_geom = sanitize_geometry(d.get("geometry"))
            if clean_geom:
                try:
                    geom = ee.Geometry(clean_geom)
                    ee_features.append(ee.Feature(geom, {
                        "district_key": key,
                        "district": d["district"],
                        "state": d["state"]
                    }))
                except Exception:
                    pass

        if not ee_features:
            continue

        try:
            fc = ee.FeatureCollection(ee_features)
            reduced = mean_img.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.mean(),
                scale=5566
            ).getInfo()

            for feat in reduced.get("features", []):
                props = feat.get("properties", {})
                d_key = props.get("district_key")
                raw_mean = props.get("mean")

                if raw_mean is not None and not np.isnan(raw_mean):
                    val_mol = float(raw_mean)
                    val_molec = val_mol * AVOGADRO_CM2_FACTOR
                    results[d_key] = {
                        "district": props.get("district"),
                        "state": props.get("state"),
                        "hcho_mol_m2": val_mol,
                        "hcho_molec_cm2": val_molec,
                        "formatted": f"{val_mol:.3e} mol/m² ({val_molec:.2e} molec/cm²)",
                        "date_window": date_window,
                        "label": "Sentinel-5P satellite, 14-day mean",
                        "status": "Available"
                    }
                else:
                    results[d_key] = {
                        "district": props.get("district"),
                        "state": props.get("state"),
                        "hcho_mol_m2": None,
                        "hcho_molec_cm2": None,
                        "formatted": "Not available (no valid pass)",
                        "date_window": date_window,
                        "label": "Sentinel-5P satellite, 14-day mean",
                        "status": "Not available (no valid pass)"
                    }
        except Exception as e:
            continue

    # Fill any missing districts explicitly with null / 'Not available (no valid pass)'
    for d in districts_list:
        key = f"{d['district']}_{d['state']}"
        if key not in results:
            results[key] = {
                "district": d["district"],
                "state": d["state"],
                "hcho_mol_m2": None,
                "hcho_molec_cm2": None,
                "formatted": "Not available (no valid pass)",
                "date_window": date_window,
                "label": "Sentinel-5P satellite, 14-day mean",
                "status": "Not available (no valid pass)"
            }

    save_hcho_cache(results, date_window)
    return results, date_window, f"Computed Sentinel-5P 14-day HCHO across {len(results)} districts."

def get_hcho_values_for_check_cities():
    """
    Directly queries Earth Engine for Delhi, Mumbai, and Chennai so they can be
    verified against Earth Engine Code Editor.
    """
    ok, msg = init_gee()
    if not ok:
        return {"error": msg}

    import ee

    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=14)
    date_str_start = start_date.strftime("%Y-%m-%d")
    date_str_end = end_date.strftime("%Y-%m-%d")
    date_window = f"{date_str_start} to {date_str_end}"

    mean_img = (
        ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_HCHO")
        .select("tropospheric_HCHO_column_number_density")
        .filterDate(date_str_start, date_str_end)
        .mean()
    )

    points = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([77.2090, 28.6139]), {"name": "Delhi"}),
        ee.Feature(ee.Geometry.Point([72.8777, 19.0760]), {"name": "Mumbai"}),
        ee.Feature(ee.Geometry.Point([80.2707, 13.0827]), {"name": "Chennai"})
    ])

    reduced = mean_img.reduceRegions(collection=points, reducer=ee.Reducer.mean(), scale=5566).getInfo()
    output = {}
    for feat in reduced.get("features", []):
        props = feat.get("properties", {})
        city = props.get("name")
        val_mol = props.get("mean")
        if val_mol is not None:
            val_molec = val_mol * AVOGADRO_CM2_FACTOR
            output[city] = {
                "mol_m2": val_mol,
                "molecules_cm2": val_molec,
                "formatted": f"{val_mol:.6e} mol/m² ({val_molec:.3e} molecules/cm²)",
                "date_window": date_window,
                "label": "Sentinel-5P satellite, 14-day mean"
            }
        else:
            output[city] = {
                "mol_m2": None,
                "molecules_cm2": None,
                "formatted": "Not available (no valid pass)",
                "date_window": date_window,
                "label": "Sentinel-5P satellite, 14-day mean"
            }
    return output

def get_gee_status():
    """Returns Earth Engine connection status, pipeline label, and 14-day date window."""
    ok, msg = init_gee()
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=14)
    date_window = f"{start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
    if ok:
        return True, "Connected: Google Earth Engine (Sentinel-5P L3 HCHO)", date_window
    return False, f"GEE Offline: {msg}", "N/A"

def get_s5p_hcho_tile_url():
    """Generates an interactive Google Earth Engine XYZ tile layer URL for Folium maps."""
    ok, _ = init_gee()
    if not ok:
        return None, "Earth Engine not initialized"
    try:
        import ee
        end_date = datetime.date.today()
        start_date = end_date - datetime.timedelta(days=14)
        mean_img = (
            ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_HCHO")
            .select("tropospheric_HCHO_column_number_density")
            .filterDate(start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
            .mean()
        )
        vis_params = {
            'min': 0.0,
            'max': 0.0003,
            'palette': ['black', 'blue', 'purple', 'cyan', 'green', 'yellow', 'red']
        }
        map_id_dict = mean_img.getMapId(vis_params)
        return map_id_dict['tile_fetcher'].url_format, "Sentinel-5P HCHO Tile Layer Active"
    except Exception as e:
        return None, f"Failed to get tile URL: {str(e)}"

def get_district_hcho_sentinel5p(district_name, state_name=None):
    """
    Retrieves Sentinel-5P 14-day mean HCHO for a specific district from cache.
    If no valid pass is available, returns 'Not available (no valid pass)' without filling placeholders.
    """
    res = None
    cached_res, cached_win = load_hcho_cache()
    age_days = None
    cache_status = "Fresh cache"
    if not cached_res:
        cached_res, cached_win, age_days = load_hcho_cache_any_age()
        if age_days is not None:
            day_unit = "day" if f"{age_days:.0f}" == "1" else "days"
            cache_status = f"Cached, {age_days:.0f} {day_unit} old"
        else:
            cache_status = "Not available (no valid pass)"

    if cached_res:
        key = f"{district_name}_{state_name}" if state_name else district_name
        if key in cached_res:
            res = dict(cached_res[key])
        else:
            for k, v in cached_res.items():
                if v.get("district", "").lower() == district_name.lower():
                    res = dict(v)
                    break

    if res is not None:
        res["cache_status"] = cache_status
    else:
        end_date = datetime.date.today()
        start_date = end_date - datetime.timedelta(days=14)
        date_window = cached_win or f"{start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
        res = {
            "district": district_name,
            "state": state_name or "India",
            "hcho_mol_m2": None,
            "hcho_molec_cm2": None,
            "formatted": "Not available (no valid pass)",
            "date_window": date_window,
            "label": "Sentinel-5P satellite, 14-day mean",
            "status": "Not available (no valid pass)",
            "cache_status": "Not available (no valid pass)"
        }

    molec_cm2 = res.get("hcho_molec_cm2")
    # Display bands only (not a validated risk scale).
    if molec_cm2 is not None and not np.isnan(molec_cm2):
        density = round(float(molec_cm2) / 1e15, 2)
        res["hcho_density"] = density
        res["level"] = "Low" if density < 5.0 else ("Moderate" if density < 10.0 else "High")
    else:
        res["hcho_density"] = None
        res["level"] = "Not available"
    return res

