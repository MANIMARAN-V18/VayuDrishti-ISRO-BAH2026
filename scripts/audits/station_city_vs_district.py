"""Read-only audit: stations whose city name points to a different district than assigned.

Reads data/cpcb_live_cache.json via load_saved_cpcb_snapshot() and assigns stations
with assign_station_districts(). Never modifies any file or database and never uses
the network.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import Point, shape
from shapely.ops import nearest_points

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import alert_system
from cpcb_live_api import load_saved_cpcb_snapshot
from district_idw_engine import (
    DISTRICT_SPELLING_VARIANTS,
    STATION_DISTRICT_OVERRIDES,
    assign_station_districts,
    compute_district_value,
    extract_all_districts_from_geojson,
    haversine_distance_km,
    load_india_districts_geojson,
    normalize_state_name,
)

# Spelling / rename variants (canonicalized lowercase)
CITY_DISTRICT_VARIANTS = DISTRICT_SPELLING_VARIANTS


def canon_name(name: str) -> str:
    s = str(name or "").strip().lower()
    # Strip parenthetical notes like " (2001 boundary, includes ...)"
    s = re.sub(r"\s*\([^)]*\)", "", s)
    s = " ".join(s.split())
    return CITY_DISTRICT_VARIANTS.get(s, s)


def names_match(city_raw: str, dist_raw: str) -> bool:
    c = canon_name(city_raw)
    d = canon_name(dist_raw)
    if not c or not d:
        return False
    if c == d:
        return True
    # Also check word-boundary containment (e.g., "Delhi" in "New Delhi" or vice versa)
    return bool(re.search(rf"\b{re.escape(c)}\b", d))


def dist_to_poly_km(pt: Point, poly) -> float:
    if poly.contains(pt) or poly.intersects(pt):
        return 0.0
    _, p_near = nearest_points(pt, poly)
    return haversine_distance_km(pt.y, pt.x, p_near.y, p_near.x)


def main() -> None:
    df_live, status, msg = load_saved_cpcb_snapshot()
    if df_live is None or df_live.empty:
        print(f"Failed to load snapshot: {status} - {msg}")
        return

    geojson = load_india_districts_geojson()
    districts = extract_all_districts_from_geojson(geojson)
    override_not_found = []
    station_to_district_no_ov, _ = assign_station_districts(districts, df_live, overrides={})
    station_to_district, _ = assign_station_districts(
        districts, df_live, override_not_found_out=override_not_found
    )
    print(f"STATION_DISTRICT_OVERRIDES count: {len(STATION_DISTRICT_OVERRIDES)}")
    print(f"override target not found: {override_not_found}")

    # Index district polygons by normalized state
    polys_by_state = {}
    for d in districts:
        geom = d.get("geometry")
        if not geom:
            continue
        try:
            poly = shape(geom)
        except Exception:
            continue
        st_norm = normalize_state_name(d.get("state", ""))
        polys_by_state.setdefault(st_norm, []).append((d["district"], d["state"], poly))

    print("=== 1. SPELLING VARIANTS USED ===")
    for k, v in sorted(CITY_DISTRICT_VARIANTS.items()):
        if k != v:
            print(f"  {k} -> {v}")

    print("\n=== 2. STATIONS WHOSE CITY POINTS TO ANOTHER SAME-STATE DISTRICT ===")
    mismatches = []
    specific_targets = {
        "MD University, Rohtak - HSPCB",
        "Vijay Nagar, Sangli - MPCB",
        "Chandkheda, Ahmedabad - IITM",
    }
    specific_rows = {}

    for _, row in df_live.iterrows():
        st_name = str(row.get("station", "")).strip()
        city = str(row.get("city", "") or "").strip()
        st_state = str(row.get("state", "") or "").strip()
        lat = row.get("latitude")
        lon = row.get("longitude")
        assigned = station_to_district.get(st_name)
        assigned_dist = assigned[0] if assigned else None
        assigned_state = assigned[1] if assigned else None

        st_norm = normalize_state_name(st_state)
        city_canon = canon_name(city)

        candidates = []
        if lat is not None and lon is not None and city_canon:
            pt = Point(float(lon), float(lat))
            for cand_dist, cand_state, cand_poly in polys_by_state.get(st_norm, []):
                if assigned_dist and cand_dist == assigned_dist:
                    continue
                if names_match(city, cand_dist):
                    km = dist_to_poly_km(pt, cand_poly)
                    candidates.append((cand_dist, cand_state, km))
            candidates.sort(key=lambda x: x[2])

        assigned_matches = bool(assigned_dist and names_match(city, assigned_dist))

        if st_name in specific_targets:
            specific_rows[st_name] = {
                "station": st_name,
                "city": city,
                "state": st_state,
                "assigned": f"{assigned_dist} ({assigned_state})" if assigned else "None",
                "assigned_matches_city": assigned_matches,
                "candidates": candidates,
            }

        if not assigned_matches and candidates:
            best_cand, best_cand_state, best_km = candidates[0]
            mismatches.append({
                "station": st_name,
                "city": city,
                "state": st_state,
                "assigned_dist": assigned_dist,
                "assigned_state": assigned_state,
                "candidate_dist": best_cand,
                "candidate_state": best_cand_state,
                "distance_km": best_km,
            })

    print(f"Total stations in snapshot: {len(df_live)}")
    print(f"Stations with city pointing to another same-state district: {len(mismatches)}")
    for m in mismatches:
        print(
            f"  - {m['station']} | city={m['city']} | state={m['state']} | "
            f"assigned={m['assigned_dist']} ({m['assigned_state']}) -> "
            f"candidate={m['candidate_dist']} ({m['candidate_state']}) | "
            f"dist_to_candidate={m['distance_km']:.2f} km"
        )

    print("\n=== 3. SPECIFIC STATIONS ===")
    for target in [
        "MD University, Rohtak - HSPCB",
        "Vijay Nagar, Sangli - MPCB",
        "Chandkheda, Ahmedabad - IITM",
    ]:
        info = specific_rows.get(target)
        print(f"  {target}: {info}")

    print("\n=== 4. STATIONS MOVED & DISTRICT/TIER IMPACT ===")
    moved = []
    for st_n in sorted(set(station_to_district_no_ov) | set(station_to_district)):
        old_d = station_to_district_no_ov.get(st_n)
        new_d = station_to_district.get(st_n)
        if old_d != new_d:
            moved.append((st_n, old_d, new_d))
    print(f"Stations moved by overrides: {len(moved)}")
    for st_n, old_d, new_d in moved:
        print(f"  - {st_n}: {old_d} -> {new_d}")

    target_names = {
        "Rohtak", "Jhajjar", "Kolkata", "Thane", "Greater Bombay",
        "Ghaziabad", "Gautam Buddha Nagar", "Chennai", "Thiruvallur",
        "Srinagar", "Bagdam", "Sangli", "Kolhapur",
    }
    tiers_after = {"Measured": 0, "Estimated": 0, "Low confidence": 0, "No data": 0}
    print("\n=== 5. TARGET DISTRICT VALUES (AFTER OVERRIDES) ===")
    for d in districts:
        aqi_v, tier_v, _, _, _, _, _ = compute_district_value(d, df_live, all_districts=districts)
        tkey = "Measured" if tier_v.startswith("Measured") else tier_v
        tiers_after[tkey] = tiers_after.get(tkey, 0) + 1
        if d["district"] in target_names:
            print(f"  {d['district']} ({d['state']}): AQI={aqi_v}, tier={tier_v}")
    print(f"Tier counts (after): {tiers_after} (total={sum(tiers_after.values())})")

    print("\n=== 6. ALERT & WATCH LIST AT NEWEST SNAPSHOT TIME (THRESHOLD 300) ===")
    valid_dts = [
        alert_system.parse_station_datetime(ts)
        for ts in df_live.get("timestamp", [])
    ]
    valid_dts = [dt for dt in valid_dts if dt is not None]
    newest_dt = max(valid_dts) if valid_dts else None
    print(f"Newest reading time: {newest_dt}")

    alerts_after, watch_after = alert_system.evaluate_alert_candidates(
        df_live, districts, flagged_station_names=None, ref_time=newest_dt, threshold=300.0
    )
    print(f"Alerts ({len(alerts_after)}):")
    for a in alerts_after:
        print(f"  - {a['district']} ({a['state']}): median_aqi={a['median_aqi']}, stations={a['station_count']}")
    print(f"Watch ({len(watch_after)}):")
    for w in watch_after:
        print(f"  - {w['district']} ({w['state']}): aqi={w['aqi']}, station={w['station']}")


if __name__ == "__main__":
    main()
