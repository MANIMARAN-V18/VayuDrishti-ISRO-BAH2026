import os
import json
import math
import re
import numpy as np
import pandas as pd
from shapely.geometry import shape, Point
from shapely.ops import nearest_points

LOCAL_GEOJSON_PATH = "data/india_districts_simplified.geojson"
ORIGINAL_GEOJSON_PATH = "data/india_districts.geojson"

# Boundary vintage: Census 2001 (593 districts)
GEOJSON_BOUNDARY_VINTAGE = "Census of India 2001 (593 Districts)"

def haversine_distance_km(lat1, lon1, lat2, lon2):
    """Calculates great-circle distance between two points on Earth in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c

def _polygon_centroid(coords):
    """Computes geometric centroid and planar area of a closed polygon ring."""
    x = [c[0] for c in coords]
    y = [c[1] for c in coords]
    n = len(coords)
    if n < 3:
        return float(np.mean(y)), float(np.mean(x)), 0.0
    a = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n - 1):
        cross = (x[i] * y[i+1] - x[i+1] * y[i])
        a += cross
        cx += (x[i] + x[i+1]) * cross
        cy += (y[i] + y[i+1]) * cross
    a *= 0.5
    if abs(a) < 1e-9:
        return float(np.mean(y)), float(np.mean(x)), 0.0
    cx /= (6.0 * a)
    cy /= (6.0 * a)
    return float(cy), float(cx), abs(a)

def compute_geometry_centroid(geom):
    """
    Computes true area-weighted geometric centroid from Polygon or MultiPolygon geometry.
    """
    if not geom or "type" not in geom:
        return 20.5937, 78.9629

    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if not coords:
        return 20.5937, 78.9629

    if gtype == "Polygon":
        lat, lon, _ = _polygon_centroid(coords[0])
        return lat, lon
    elif gtype == "MultiPolygon":
        total_a = 0.0
        weighted_lat = 0.0
        weighted_lon = 0.0
        for poly in coords:
            if poly and len(poly) > 0:
                lat, lon, a = _polygon_centroid(poly[0])
                total_a += a
                weighted_lat += lat * a
                weighted_lon += lon * a
        if total_a > 1e-9:
            return float(weighted_lat / total_a), float(weighted_lon / total_a)
        # Fallback to exterior ring of first polygon
        return _polygon_centroid(coords[0][0])[:2]
    return 20.5937, 78.9629

def load_india_districts_geojson():
    """Loads India Districts GeoJSON from local repository."""
    for p in [LOCAL_GEOJSON_PATH, ORIGINAL_GEOJSON_PATH]:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
    return None

def extract_all_districts_from_geojson(geojson_data):
    """
    Extracts all district centroid coordinates and metadata dynamically from GeoJSON polygons.
    No hardcoded district lists.
    """
    if not geojson_data or "features" not in geojson_data:
        return []

    districts = []
    for f in geojson_data["features"]:
        props = f.get("properties", {})
        d_name = props.get("NAME_2") or props.get("district") or props.get("DISTRICT") or "Unknown District"
        s_name = props.get("NAME_1") or props.get("st_nm") or props.get("STATE") or "Unknown State"
        
        geom = f.get("geometry", {})
        lat, lon = compute_geometry_centroid(geom)
        
        district_name = str(d_name).strip()
        if district_name.lower() == "data not available":
            continue
        if district_name.lower() == "sidhi":
            district_name = "Sidhi (2001 boundary, includes Singrauli)"
            
        districts.append({
            "district": district_name,
            "state": str(s_name).strip(),
            "latitude": lat,
            "longitude": lon,
            "feature_id": props.get("ID_2") or props.get("id"),
            "geometry": geom
        })
    return districts

def compute_district_idw_aqi(district_lat, district_lon, stations_df, k_nearest=3):
    """
    Computes Inverse-Distance-Weighted (IDW) AQI with weight 1/d^2 over the 3 nearest live stations.
    Strict distance tiers:
      - Measured: at least one station outside the Unverified tier lies inside the district polygon
      - Estimated: IDW from the 3 nearest stations, nearest <= 100 km
      - Low confidence: nearest station 100 to 250 km away
      - No data: no station within 250 km

    Returns:
      (aqi_val, tier, nearest_station_name, nearest_distance_km, nearest_timestamp, k_stations_list)
    """
    if stations_df is None or stations_df.empty:
        return None, "No data", "No live stations available", None, "N/A", []

    valid_stations = stations_df.dropna(subset=["latitude", "longitude", "aqi"]).copy()
    if valid_stations.empty:
        return None, "No data", "No stations with valid coordinates & AQI", None, "N/A", []

    distances = []
    for _, row in valid_stations.iterrows():
        try:
            st_lat = float(row["latitude"])
            st_lon = float(row["longitude"])
            dist = haversine_distance_km(district_lat, district_lon, st_lat, st_lon)
            distances.append({
                "station": str(row.get("station", "CPCB Station")),
                "city": str(row.get("city", "")),
                "state": str(row.get("state", "")),
                "distance_km": dist,
                "aqi": float(row["aqi"]),
                "timestamp": str(row.get("timestamp", "N/A"))
            })
        except Exception:
            continue

    if not distances:
        return None, "No data", "No valid stations found", None, "N/A", []

    # Sort stations ascending by distance
    distances.sort(key=lambda x: x["distance_km"])
    nearest = distances[0]
    nearest_dist = nearest["distance_km"]
    nearest_station = nearest["station"]
    nearest_ts = nearest["timestamp"]

    # Tier Determination
    # Rule: Everything from IDW is "Estimated" (or Low confidence / No data).
    # "Measured" = at least one verified station inside the district polygon; everything from IDW = "Estimated".
    if nearest_dist <= 100.0:
        tier = "Estimated"
    elif nearest_dist <= 250.0:
        tier = "Low confidence"
    else:
        # Beyond 250 km -> No data, value None
        return None, "No data", nearest_station, nearest_dist, nearest_ts, []

    # Calculate 1/d^2 IDW over k_nearest stations
    selected_k = distances[:k_nearest]
    weights = []
    weighted_aqis = []
    for item in selected_k:
        d = max(0.05, item["distance_km"])
        w = 1.0 / (d ** 2)
        weights.append(w)
        weighted_aqis.append(w * item["aqi"])

    sum_w = sum(weights)
    if sum_w > 0:
        idw_aqi = round(sum(weighted_aqis) / sum_w)
        return idw_aqi, tier, nearest_station, nearest_dist, nearest_ts, selected_k

    return None, "No data", nearest_station, nearest_dist, nearest_ts, []

def parse_operator(station_name):
    """Extracts operator agency (e.g. DPCC, HSPCB, MPCB, BSPCB, IITM, WBPCB) from station string."""
    if not station_name:
        return "Unknown"
    if " - " in station_name:
        parts = station_name.split(" - ")
        return parts[-1].strip()
    if "-" in station_name:
        parts = station_name.split("-")
        return parts[-1].strip()
    return "CPCB / State PCB"

def compute_physical_consistency_anomalies(stations_df, caution_threshold=1.15, unverified_threshold=1.50):
    """
    Physical Consistency Check with Two-Tier Classification:
      - Ratio 1.15 to 1.50: 'Caution' (Kept in district values).
      - Ratio above 1.50: 'Unverified' (Excluded from district values).
      - Ratio <= 1.15: 'Verified'.
      - Stations with PM10 only (no PM2.5) are identified and returned separately.
      
    Returns:
      dict with:
        'unverified': list of stations with PM2.5 / PM10 > unverified_threshold (excluded from district values)
        'caution': list of stations with caution_threshold < PM2.5 / PM10 <= unverified_threshold (kept in district values)
        'violators': backward-compatible alias to 'unverified'
        'all_flagged': union of caution and unverified stations
        'pm10_only': list of stations reporting PM10 but no PM2.5
    """
    if stations_df is None or stations_df.empty:
        return {"unverified": [], "caution": [], "violators": [], "all_flagged": [], "pm10_only": []}

    valid_stations = stations_df.dropna(subset=["latitude", "longitude", "aqi"]).copy()
    unverified = []
    caution = []
    pm10_only = []

    for _, s in valid_stations.iterrows():
        p25 = s.get("pm25")
        p10 = s.get("pm10")
        st_name = s.get("station", "")
        op = parse_operator(st_name)

        has_25 = p25 is not None and not pd.isna(p25) and float(p25) >= 0
        has_10 = p10 is not None and not pd.isna(p10) and float(p10) > 0

        if has_25 and has_10:
            val25 = float(p25)
            val10 = float(p10)
            ratio = val25 / val10
            entry = {
                "station": st_name,
                "city": s.get("city", ""),
                "state": s.get("state", ""),
                "pm25": val25,
                "pm10": val10,
                "ratio": ratio,
                "operator": op,
                "aqi": float(s.get("aqi", 0)),
                "timestamp": s.get("timestamp", "N/A")
            }
            if ratio > unverified_threshold:
                entry["level"] = "Unverified"
                entry["reason"] = f"PM channels disagree (Ratio {ratio:.2f} > {unverified_threshold})"
                unverified.append(entry)
            elif ratio > caution_threshold:
                entry["level"] = "Caution"
                entry["reason"] = f"Caution (Ratio {ratio:.2f} in [{caution_threshold}, {unverified_threshold}])"
                caution.append(entry)
        elif (not has_25) and has_10:
            pm10_only.append({
                "station": st_name,
                "city": s.get("city", ""),
                "state": s.get("state", ""),
                "pm10": float(p10),
                "operator": op,
                "aqi": float(s.get("aqi", 0)),
                "label": "AQI from PM10 only, may underestimate",
                "timestamp": s.get("timestamp", "N/A")
            })

    unverified.sort(key=lambda x: x["ratio"], reverse=True)
    caution.sort(key=lambda x: x["ratio"], reverse=True)
    return {
        "unverified": unverified,
        "caution": caution,
        "violators": unverified,  # Excluded set
        "all_flagged": unverified + caution,
        "pm10_only": pm10_only
    }

def classify_station_qa_label(station_dict_or_row, robust_flagged_set=None):
    """
    Classifies a continuous station into one of 4 strict CPCB QA categories:
      1. 'Passed all checks': Both PM channels consistent (ratio <= 1.15), no spatial flag.
      2. 'Unchecked (single PM channel)': Only PM10 or only PM2.5 reported.
      3. 'Caution': Both PM channels present, ratio in (1.15, 1.50], no spatial flag.
      4. 'Unverified': Ratio > 1.50 (PM channels disagree) OR robust spatial flag (|Z| > 3.0 & |diff| >= 30 µg/m³).
    """
    s = station_dict_or_row
    p25 = s.get("pm25")
    p10 = s.get("pm10")
    st_name = s.get("station", "")
    has_25 = p25 is not None and not pd.isna(p25) and float(p25) >= 0
    has_10 = p10 is not None and not pd.isna(p10) and float(p10) > 0
    
    spatial_flag = (robust_flagged_set is not None) and (st_name in robust_flagged_set)

    if has_25 and has_10:
        ratio = float(p25) / float(p10)
        if ratio > 1.50 or spatial_flag:
            return "Unverified"
        elif ratio > 1.15:
            return "Caution"
        else:
            return "Passed all checks"
    else:
        if spatial_flag:
            return "Unverified"
        return "Unchecked (single PM channel)"

def compute_all_station_qa_labels(stations_df, robust_flagged_set=None):
    """
    Evaluates every live station and attaches its 4-tier QA label and verification status.
    Returns:
      df_stations with 'qa_label' and 'is_verified' columns, and a summary counts dict.
    """
    if stations_df is None or stations_df.empty:
        return stations_df, {}
        
    df = stations_df.copy()
    labels = []
    is_verified = []
    for _, row in df.iterrows():
        lbl = classify_station_qa_label(row, robust_flagged_set=robust_flagged_set)
        labels.append(lbl)
        is_verified.append(lbl != "Unverified")
        
    df["qa_label"] = labels
    df["is_verified"] = is_verified
    counts = df["qa_label"].value_counts().to_dict()
    return df, counts

STATE_NAME_ALIASES = {
    "telangana": "andhra pradesh",
    "andhra pradesh": "andhra pradesh",
    "uttarakhand": "uttaranchal",
    "uttaranchal": "uttaranchal",
    "odisha": "orissa",
    "orissa": "orissa",
    "ladakh": "jammu and kashmir",
    "jammu and kashmir": "jammu and kashmir",
}

_INDIA_DISTRICTS_CACHE = None
_INDIA_DISTRICT_KEYS_CACHE = None
_ASSIGNMENT_CACHE = {}
LAST_OVERRIDE_TARGETS_NOT_FOUND = []

DISTRICT_SPELLING_VARIANTS = {
    "ahmadabad": "ahmedabad",
    "ahmedabad": "ahmedabad",
    "gurgaon": "gurugram",
    "gurugram": "gurugram",
    "rangareddy": "rangareddi",
    "rangareddi": "rangareddi",
    "sonepat": "sonipat",
    "sonipat": "sonipat",
    "belgaum": "belagavi",
    "belagavi": "belagavi",
    "chamarajanagar": "chamrajnagar",
    "chamrajnagar": "chamrajnagar",
    "bangalore": "bengaluru",
    "bengaluru": "bengaluru",
    "mysore": "mysuru",
    "mysuru": "mysuru",
    "mangalore": "mangaluru",
    "mangaluru": "mangaluru",
    "bellary": "ballari",
    "ballari": "ballari",
    "bijapur": "vijayapura",
    "vijayapura": "vijayapura",
    "gulbarga": "kalaburagi",
    "kalaburagi": "kalaburagi",
    "shimoga": "shivamogga",
    "shivamogga": "shivamogga",
    "tumkur": "tumakuru",
    "tumakuru": "tumakuru",
    "allahabad": "prayagraj",
    "prayagraj": "prayagraj",
    "faizabad": "ayodhya",
    "ayodhya": "ayodhya",
    "hoshangabad": "narmadapuram",
    "narmadapuram": "narmadapuram",
    "pondicherry": "puducherry",
    "puducherry": "puducherry",
    "yamunanagar": "yamuna nagar",
    "yamuna nagar": "yamuna nagar",
    "mehsana": "mahesana",
    "mahesana": "mahesana",
    "kutch": "kachchh",
    "kachchh": "kachchh",
    "dohad": "dahod",
    "dahod": "dahod",
    "panch mahal": "panchmahals",
    "panchmahals": "panchmahals",
    "banas kantha": "banaskantha",
    "banaskantha": "banaskantha",
    "sabar kantha": "sabarkantha",
    "sabarkantha": "sabarkantha",
    "purnia": "purnea",
    "purnea": "purnea",
    "monghyr": "munger",
    "munger": "munger",
    "balasore": "baleshwar",
    "baleshwar": "baleshwar",
    "keonjhar": "kendujhar",
    "kendujhar": "kendujhar",
    "thiruvananthapuram": "thiruvananthapuram",
    "trivandrum": "thiruvananthapuram",
    "kozhikode": "kozhikode",
    "calicut": "kozhikode",
    "thrissur": "thrissur",
    "trichur": "thrissur",
    "kollam": "kollam",
    "quilon": "kollam",
    "palakkad": "palakkad",
    "palghat": "palakkad",
    "kannur": "kannur",
    "cannanore": "kannur",
}

# Explicit station-to-district overrides (exact station name -> (district, state) in 2001 boundary file)
STATION_DISTRICT_OVERRIDES = {
    "MD University, Rohtak - HSPCB": ("Rohtak", "Haryana"),
    "Chhoti Gwaltoli, Indore - MPPCB": ("Indore", "Madhya Pradesh"),
    "Kasarvadavali, Thane - MPCB": ("Thane", "Maharashtra"),
    "Upvan Fort, Thane - MPCB": ("Thane", "Maharashtra"),
    "Manali, Chennai - CPCB": ("Chennai", "Tamil Nadu"),
    "Manali Village, Chennai - TNPCB": ("Chennai", "Tamil Nadu"),
    "Perungudi, Chennai - TNPCB": ("Chennai", "Tamil Nadu"),
    "Kodungaiyur, Chennai - TNPCB": ("Chennai", "Tamil Nadu"),
    "Vasundhara, Ghaziabad - UPPCB": ("Ghaziabad", "Uttar Pradesh"),
    "Indirapuram, Ghaziabad - UPPCB": ("Ghaziabad", "Uttar Pradesh"),
    "Nagar Nigam, Prayagraj - UPPCB": ("Allahabad", "Uttar Pradesh"),
    "Motilal Nehru NIT, Prayagraj - UPPCB": ("Allahabad", "Uttar Pradesh"),
    "Rabindra Bharati University, Kolkata - WBPCB": ("Kolkata", "West Bengal"),
    "Jadavpur, Kolkata - WBPCB": ("Kolkata", "West Bengal"),
    "Bidhannagar, Kolkata - WBPCB": ("Kolkata", "West Bengal"),
    "Mariam Nagar, Purnia - BSPCB": ("Purnia", "Bihar"),
    "Khunmoh, Srinagar - JKPCC": ("Srinagar", "Jammu and Kashmir"),
    "Rajbagh, Srinagar - JKPCC": ("Srinagar", "Jammu and Kashmir"),
    "Vijay Nagar, Sangli - MPCB": ("Sangli", "Maharashtra"),
}


def _canon_district_name(name):
    s = str(name or "").strip().lower()
    s = re.sub(r"\s*\([^)]*\)", "", s)
    s = " ".join(s.split())
    return DISTRICT_SPELLING_VARIANTS.get(s, s)


def normalize_state_name(state_name):
    """Lower-cases, collapses extra spaces, and maps Census 2001 / current state aliases."""
    norm = " ".join(str(state_name or "").strip().lower().split())
    return STATE_NAME_ALIASES.get(norm, norm)


def _get_cached_india_districts():
    global _INDIA_DISTRICTS_CACHE, _INDIA_DISTRICT_KEYS_CACHE
    if _INDIA_DISTRICTS_CACHE is None:
        geojson_data = load_india_districts_geojson()
        _INDIA_DISTRICTS_CACHE = extract_all_districts_from_geojson(geojson_data)
        _INDIA_DISTRICT_KEYS_CACHE = {
            (str(d.get("district", "")).strip(), str(d.get("state", "")).strip())
            for d in _INDIA_DISTRICTS_CACHE
        }
    return _INDIA_DISTRICTS_CACHE, _INDIA_DISTRICT_KEYS_CACHE


def assign_station_districts(districts_list, stations_df, overrides=None, override_not_found_out=None):
    """
    Pure function assigning each station to at most one district polygon, independent of district order:
      0. Explicit STATION_DISTRICT_OVERRIDES checked first (if matching polygon exists).
      1. A station is assigned to at most one district.
      2. If exactly one polygon contains the point, use it.
      3. If several polygons match (contains or intersects), filter to those matching station state
         (via STATE_NAME_ALIASES). If >1 remain, pick the polygon where the point is deepest inside.
      4. If the matched polygon belongs to a different state than the station and a polygon of the
         station's own state is within 10 km, use the nearest own-state polygon; otherwise keep the
         original assignment and record the station in state_mismatch_kept.
      5. Stations matching no polygon map to None (preserving IDW fallback).
    Returns:
      (station_to_district_dict, state_mismatch_kept_list)
    """
    global LAST_OVERRIDE_TARGETS_NOT_FOUND
    LAST_OVERRIDE_TARGETS_NOT_FOUND = []
    if stations_df is None or stations_df.empty or not districts_list:
        return {}, []

    override_map = STATION_DISTRICT_OVERRIDES if overrides is None else overrides

    # Sort districts deterministically so result never depends on input order
    sorted_districts = sorted(
        districts_list,
        key=lambda d: (str(d.get("district", "")).strip().lower(), str(d.get("state", "")).strip().lower()),
    )
    poly_items = []
    for d in sorted_districts:
        geom = d.get("geometry")
        if not geom:
            continue
        try:
            poly = shape(geom)
            poly_items.append((str(d.get("district", "")).strip(), str(d.get("state", "")).strip(), poly))
        except Exception:
            continue

    valid_stations = stations_df.dropna(subset=["latitude", "longitude"]).copy()
    station_to_district = {}
    state_mismatch_kept = []

    for _, row in valid_stations.iterrows():
        st_name = str(row.get("station", "")).strip()
        st_state = str(row.get("state", "") or "").strip()

        # Rule 0: explicit station override table
        if st_name in override_map:
            ov_dist, ov_state = override_map[st_name]
            ov_d_canon = _canon_district_name(ov_dist)
            ov_s_norm = normalize_state_name(ov_state)
            ov_matches = [
                (dn, sn)
                for dn, sn, _ in poly_items
                if _canon_district_name(dn) == ov_d_canon and normalize_state_name(sn) == ov_s_norm
            ]
            if ov_matches:
                station_to_district[st_name] = ov_matches[0]
                continue
            LAST_OVERRIDE_TARGETS_NOT_FOUND.append(st_name)
            if override_not_found_out is not None:
                override_not_found_out.append(st_name)

        try:
            pt = Point(float(row["longitude"]), float(row["latitude"]))
        except Exception:
            continue

        contains_matches = []
        intersects_matches = []
        for dn, sn, poly in poly_items:
            if poly.contains(pt):
                contains_matches.append((dn, sn, poly))
                intersects_matches.append((dn, sn, poly))
            elif poly.intersects(pt):
                intersects_matches.append((dn, sn, poly))

        if not intersects_matches:
            station_to_district[st_name] = None
            continue

        # Rule 2: exactly one polygon contains the point
        if len(contains_matches) == 1:
            chosen = contains_matches[0]
        else:
            # Rule 3: several polygons match -> filter by normalized state alias, then deepest inside
            st_norm = normalize_state_name(st_state)
            state_matched = [m for m in intersects_matches if st_norm and normalize_state_name(m[1]) == st_norm]
            pool = state_matched if state_matched else intersects_matches
            if len(pool) == 1:
                chosen = pool[0]
            else:
                def _sort_key(item):
                    dn, sn, p = item
                    depth = p.boundary.distance(pt) if p.contains(pt) else 0.0
                    return (-depth, dn.lower(), sn.lower())
                chosen = min(pool, key=_sort_key)

        # Rule 4: if matched polygon's state differs from station's state, check own-state polygons within 10 km
        st_norm = normalize_state_name(st_state)
        if st_norm and normalize_state_name(chosen[1]) != st_norm:
            own_state_polys = [(dn, sn, p) for dn, sn, p in poly_items if normalize_state_name(sn) == st_norm]
            best_own = None
            best_km = float("inf")
            for dn, sn, p in own_state_polys:
                minx, miny, maxx, maxy = p.bounds
                if pt.x < minx - 0.25 or pt.x > maxx + 0.25 or pt.y < miny - 0.25 or pt.y > maxy + 0.25:
                    continue
                _, p_near = nearest_points(pt, p)
                km = haversine_distance_km(pt.y, pt.x, p_near.y, p_near.x)
                if km <= 10.0:
                    if km < best_km or (km == best_km and (dn.lower(), sn.lower()) < (best_own[0].lower(), best_own[1].lower())):
                        best_km = km
                        best_own = (dn, sn, p)
            if best_own is not None:
                chosen = best_own
            else:
                state_mismatch_kept.append({
                    "station": st_name,
                    "station_state": st_state,
                    "district": chosen[0],
                    "district_state": chosen[1],
                })

        station_to_district[st_name] = (chosen[0], chosen[1])

    return station_to_district, state_mismatch_kept


def _get_cached_station_assignments(districts_list, valid_stations):
    """Caches assign_station_districts across per-district calls for the same snapshot & districts."""
    d_sig = tuple(sorted((str(d.get("district", "")), str(d.get("state", ""))) for d in districts_list))
    s_sig = tuple(
        (str(r.get("station", "")), str(r.get("state", "")), float(r["latitude"]), float(r["longitude"]))
        for _, r in valid_stations.iterrows()
    )
    cache_key = (hash(d_sig), hash(s_sig))
    if cache_key not in _ASSIGNMENT_CACHE:
        if len(_ASSIGNMENT_CACHE) > 8:
            _ASSIGNMENT_CACHE.clear()
        _ASSIGNMENT_CACHE[cache_key] = assign_station_districts(districts_list, valid_stations)[0]
    return _ASSIGNMENT_CACHE[cache_key]


def compute_district_value(
    district_dict,
    stations_df,
    k_nearest=3,
    flagged_station_names=None,
    station_assignments=None,
    all_districts=None,
):
    """
    Computes district AQI value following strict spatial hierarchy:
      1. Point-in-polygon check (Shapely) via assign_station_districts (at most 1 district per station):
         - Excludes anomalous flagged stations from calculation until verified.
         - If >= 1 unflagged live stations lie inside the district polygon:
             Prefers stations that have PM2.5 over PM10-only stations.
             District value is the MEDIAN of inside stations.
             Tier label: 'Measured (1 station)' if exactly 1 unflagged station, or 'Measured (n stations)'.
      2. If 0 unflagged stations lie inside the polygon, fallback to IDW (weight 1/d^2) over the 3 nearest
         unflagged stations to the district centroid:
           - Measured: at least one station outside the Unverified tier lies inside the district polygon
           - Estimated: IDW from the 3 nearest stations, nearest <= 100 km
           - Low confidence: nearest station 100 to 250 km away
           - No data: no station within 250 km

    Returns:
      (aqi_val, tier, nearest_station_name, nearest_distance_km, nearest_timestamp, stations_list, method)
    """
    c_lat = district_dict.get("latitude", 20.5937)
    c_lon = district_dict.get("longitude", 78.9629)
    geom = district_dict.get("geometry")

    if stations_df is None or stations_df.empty:
        return None, "No data", "No live stations available", None, "N/A", [], "None"

    valid_stations = stations_df.dropna(subset=["latitude", "longitude", "aqi"]).copy()
    if valid_stations.empty:
        return None, "No data", "No stations with valid coordinates & AQI", None, "N/A", [], "None"

    flagged_set = set(flagged_station_names) if flagged_station_names else set()

    # 1. Point-in-polygon assignment (at most 1 district per station)
    target_key = (str(district_dict.get("district", "")).strip(), str(district_dict.get("state", "")).strip())
    if station_assignments is None:
        if all_districts is not None:
            districts_pool = all_districts
        else:
            india_districts, india_keys = _get_cached_india_districts()
            districts_pool = india_districts if target_key in india_keys else [district_dict]
        station_assignments = _get_cached_station_assignments(districts_pool, valid_stations)

    inside_stations = [
        s.to_dict()
        for _, s in valid_stations.iterrows()
        if station_assignments.get(str(s.get("station", "")).strip()) == target_key
    ]

    # Filter out flagged stations
    unflagged_inside = [s for s in inside_stations if s.get("station") not in flagged_set]

    if unflagged_inside:
        n_st = len(unflagged_inside)
        
        # Rule: Prefer stations that have PM2.5 in district aggregation
        pm25_inside = [
            s for s in unflagged_inside
            if s.get("pm25") is not None and not pd.isna(s.get("pm25")) and float(s.get("pm25")) >= 0
        ]
        pm10_inside = [
            s for s in unflagged_inside
            if s.get("pm10") is not None and not pd.isna(s.get("pm10")) and float(s.get("pm10")) >= 0
        ]
        
        if pm25_inside:
            calc_stations = pm25_inside
            n_calc = len(calc_stations)
            method = (
                f"Polygon Median ({n_calc} PM2.5 station{'s' if n_calc > 1 else ''})"
                if n_calc == n_st
                else f"Polygon Median ({n_calc} PM2.5 station{'s' if n_calc > 1 else ''}, {n_st - n_calc} PM10-only skipped)"
            )
            tier = "Measured (1 station)" if n_st == 1 else f"Measured ({n_st} stations)"
        elif pm10_inside:
            calc_stations = pm10_inside
            n_calc = len(calc_stations)
            method = f"Polygon Median ({n_st} PM10-only station{'s' if n_st > 1 else ''})"
            tier = "Measured (PM10 only)" if n_st == 1 else f"Measured (PM10 only, {n_st} stations)"
        else:
            calc_stations = unflagged_inside
            n_calc = len(calc_stations)
            method = f"Polygon Median ({n_st} station{'s' if n_st > 1 else ''})"
            tier = "Measured (1 station)" if n_st == 1 else f"Measured ({n_st} stations)"

        median_aqi = round(float(np.median([float(s["aqi"]) for s in calc_stations])))
        
        # Format stations used for Measured districts
        st_used_names = [s.get("station", "CPCB Station") for s in calc_stations]
        stations_used_str = "; ".join(st_used_names)
        
        dists_inside = [
            (haversine_distance_km(c_lat, c_lon, float(s["latitude"]), float(s["longitude"])), s)
            for s in calc_stations
        ]
        dists_inside.sort(key=lambda x: x[0])
        nearest_dist, nearest_st = dists_inside[0]
        return (
            median_aqi,
            tier,
            stations_used_str,
            round(nearest_dist, 1),
            nearest_st.get("timestamp", "N/A"),
            calc_stations,
            method
        )

    # 2. Centroid IDW Fallback (using unflagged stations if available)
    unflagged_df = valid_stations[~valid_stations["station"].isin(flagged_set)]
    fallback_df = unflagged_df if not unflagged_df.empty else valid_stations
    
    aqi_val, tier, nearest_st, dist_km, st_ts, nearby = compute_district_idw_aqi(
        c_lat, c_lon, fallback_df, k_nearest=k_nearest
    )
    method = "IDW (3 nearest)" if tier != "No data" else "None (>250 km)"
    return aqi_val, tier, nearest_st, round(dist_km, 1) if dist_km is not None else None, st_ts, nearby, method

def compute_all_districts_telemetry(districts_list, stations_df, flagged_station_names=None):
    """
    Computes spatial AQI and tiers for every district in the geometry collection:
      - Point-in-polygon check (Shapely):
          Excludes anomalous flagged stations until verified.
          If >= 1 unflagged stations inside: District AQI = Median of inside stations.
          Tier: 'Measured (1 station)' or 'Measured (n stations)'.
      - If 0 stations inside:
          Fallback to IDW (weight 1/d^2) over the 3 nearest unflagged stations to centroid.

    Returns:
      df_districts: DataFrame containing every district with AQI, Tier, nearest station, distance, timestamp.
      tier_counts: dict of count of Measured / Estimated / Low confidence / No data districts.
    """
    valid_for_assign = stations_df.dropna(subset=["latitude", "longitude", "aqi"]) if (stations_df is not None and not stations_df.empty) else stations_df
    precomputed_assignments = assign_station_districts(districts_list, valid_for_assign)[0] if (valid_for_assign is not None and not valid_for_assign.empty) else {}
    rows = []
    for d in districts_list:
        aqi_val, tier, nearest_st, dist_km, st_ts, nearby, method = compute_district_value(
            district_dict=d,
            stations_df=stations_df,
            k_nearest=3,
            flagged_station_names=flagged_station_names,
            station_assignments=precomputed_assignments,
        )
        rows.append({
            "District": d["district"],
            "State": d["state"],
            "Latitude": d["latitude"],
            "Longitude": d["longitude"],
            "AQI": aqi_val,
            "Tier": tier,
            "Method": method,
            "Stations_Inside": len(nearby) if "Polygon" in method else 0,
            "Stations_Used": nearest_st if tier.startswith("Measured") else f"Nearest: {nearest_st} ({dist_km} km)",
            "Nearest_Station": nearest_st,
            "Distance_km": dist_km,
            "Station_Timestamp": st_ts,
            "Nearby_Stations": nearby
        })

    df = pd.DataFrame(rows)
    # Tier grouping counts
    is_measured = df["Tier"].str.startswith("Measured")
    tier_counts = {
        "Measured": int(is_measured.sum()),
        "Estimated": int((df["Tier"] == "Estimated").sum()),
        "Low confidence": int((df["Tier"] == "Low confidence").sum()),
        "No data": int((df["Tier"] == "No data").sum())
    }
    return df, tier_counts

def compute_station_neighbor_anomalies(stations_df, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5):
    """
    Robust Spatial Consistency Check:
      - Compares PM2.5 concentrations (instead of compound AQI).
      - Separates stations with no PM2.5.
      - Requires at least min_neighbors (default 5) within radius_km. Stations with fewer are marked 'insufficient neighbours'.
      - Uses robust z-score: Z = (x - median) / (1.4826 * max(MAD, 1.0)).
      - Flags stations only if |Z| > z_threshold (default 3.0) AND |x - median| >= min_diff (default 30.0 µg/m³).

    Returns:
      dict with:
        'flagged': list of anomalous stations
        'insufficient': list of stations with < min_neighbors
        'no_pm25': list of stations reporting no PM2.5
        'all_evaluated': list of evaluated stations with robust z-scores
    """
    if stations_df is None or stations_df.empty:
        return {"flagged": [], "insufficient": [], "no_pm25": [], "all_evaluated": []}

    valid_stations = stations_df.dropna(subset=["latitude", "longitude", "aqi"]).copy()
    
    has_pm25 = []
    no_pm25 = []
    for _, s in valid_stations.iterrows():
        p_val = s.get("pm25")
        if p_val is not None and not pd.isna(p_val) and float(p_val) >= 0:
            has_pm25.append(s.to_dict())
        else:
            no_pm25.append(s.to_dict())

    flagged = []
    insufficient = []
    all_evaluated = []

    for i, s1 in enumerate(has_pm25):
        lat1, lon1, val1 = float(s1["latitude"]), float(s1["longitude"]), float(s1["pm25"])
        neighbors = []
        for j, s2 in enumerate(has_pm25):
            if i == j: continue
            lat2, lon2, val2 = float(s2["latitude"]), float(s2["longitude"]), float(s2["pm25"])
            d = haversine_distance_km(lat1, lon1, lat2, lon2)
            if d <= radius_km:
                neighbors.append((d, val2, s2.get("station", ""), s2.get("city", "")))

        if len(neighbors) < min_neighbors:
            insufficient.append({
                "station": s1.get("station", ""),
                "city": s1.get("city", ""),
                "state": s1.get("state", ""),
                "pm25": val1,
                "neighbor_count": len(neighbors)
            })
        else:
            vals = np.array([n[1] for n in neighbors])
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            norm_mad = 1.4826 * max(mad, 1.0)
            z_score = (val1 - med) / norm_mad
            diff = val1 - med

            eval_entry = {
                "station": s1.get("station", ""),
                "city": s1.get("city", ""),
                "state": s1.get("state", ""),
                "operator": parse_operator(s1.get("station", "")),
                "station_aqi": float(s1.get("aqi", 0)),
                "pm25": val1,
                "neighbor_count": len(neighbors),
                "neighbor_median_pm25": med,
                "neighbor_mad_pm25": mad,
                "diff_pm25": diff,
                "robust_z": z_score,
                "nearest_neighbor": sorted(neighbors, key=lambda x: x[0])[0]
            }
            all_evaluated.append(eval_entry)

            if abs(z_score) > z_threshold and abs(diff) >= min_diff:
                flagged.append(eval_entry)

    flagged.sort(key=lambda x: abs(x["robust_z"]), reverse=True)
    return {
        "flagged": flagged,
        "insufficient": insufficient,
        "no_pm25": no_pm25,
        "all_evaluated": all_evaluated
    }
