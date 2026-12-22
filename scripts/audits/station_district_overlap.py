"""
Read-only audit of CPCB station-to-district polygon assignment (Before vs. After B3r)
using the app's own snapshot loader, boundary GeoJSON, QA flagging, and compute_district_value.
Prints findings to stdout only (no output files, no network).
"""

import os
import sys
import numpy as np
import pandas as pd
from shapely.geometry import Point, shape

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cpcb_live_api import load_saved_cpcb_snapshot
from district_idw_engine import (
    assign_station_districts,
    compute_all_districts_telemetry,
    compute_district_idw_aqi,
    compute_district_value,
    compute_physical_consistency_anomalies,
    compute_station_neighbor_anomalies,
    extract_all_districts_from_geojson,
    load_india_districts_geojson,
)

TARGET_DISTRICTS = ["Delhi", "Jhajjar", "Gurgaon", "Ahmadabad", "Gandhinagar"]


def _legacy_raw_polygon_matches(districts, valid_stations):
    """Legacy raw poly.contains(pt) or poly.intersects(pt) check (before B3r)."""
    station_to_dists = {str(row["station"]).strip(): [] for _, row in valid_stations.iterrows()}
    dist_to_stations = {}
    for d in districts:
        key = (d["district"], d["state"])
        dist_to_stations[key] = []
        geom = d.get("geometry")
        if not geom:
            continue
        try:
            poly = shape(geom)
        except Exception:
            continue
        for _, row in valid_stations.iterrows():
            pt = Point(float(row["longitude"]), float(row["latitude"]))
            if poly.contains(pt) or poly.intersects(pt):
                st_name = str(row["station"]).strip()
                station_to_dists[st_name].append(key)
                dist_to_stations[key].append(row.to_dict())
    return station_to_dists, dist_to_stations


def _legacy_district_summary(d, dist_to_stations, valid_stations, flagged_set):
    key = (d["district"], d["state"])
    inside = [s for s in dist_to_stations.get(key, []) if s.get("station") not in flagged_set]
    if inside:
        pm25_in = [s for s in inside if s.get("pm25") is not None and not pd.isna(s.get("pm25")) and float(s.get("pm25")) >= 0]
        calc = pm25_in if pm25_in else inside
        aqi_val = round(float(np.median([float(s["aqi"]) for s in calc])))
        return aqi_val, "Measured", len(inside), len(calc)
    unflagged_df = valid_stations[~valid_stations["station"].isin(flagged_set)]
    aqi_val, tier, _, _, _, _ = compute_district_idw_aqi(d["latitude"], d["longitude"], unflagged_df, k_nearest=3)
    return aqi_val, tier, 0, 0


def main():
    df_live, status, msg = load_saved_cpcb_snapshot()
    print(f"Snapshot status: {status} | {msg}")
    if df_live is None or df_live.empty:
        print("No saved snapshot records found.")
        return

    districts = extract_all_districts_from_geojson(load_india_districts_geojson())
    phys_diag = compute_physical_consistency_anomalies(df_live, caution_threshold=1.15, unverified_threshold=1.50)
    phys_unverified = {v["station"] for v in phys_diag.get("unverified", [])}
    neighbor_diag = compute_station_neighbor_anomalies(df_live, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5)
    robust_flagged = {r["station"] for r in neighbor_diag.get("flagged", [])}
    flagged_set = phys_unverified | robust_flagged

    valid_stations = df_live.dropna(subset=["latitude", "longitude", "aqi"]).copy()

    # BEFORE (legacy)
    old_st_to_dists, old_dist_to_stns = _legacy_raw_polygon_matches(districts, valid_stations)
    before_tiers = {"Measured": 0, "Estimated": 0, "Low confidence": 0, "No data": 0}
    before_targets = {}
    for d in districts:
        aqi_v, t_lbl, n_in, n_calc = _legacy_district_summary(d, old_dist_to_stns, valid_stations, flagged_set)
        before_tiers[t_lbl] += 1
        if d["district"] in TARGET_DISTRICTS:
            before_targets[d["district"]] = (aqi_v, t_lbl, n_in, n_calc)

    # AFTER (assign_station_districts + compute_all_districts_telemetry)
    new_st_to_dist, mismatch_kept = assign_station_districts(districts, valid_stations)
    df_after, after_tiers = compute_all_districts_telemetry(districts, df_live, flagged_station_names=flagged_set)
    after_targets = {}
    for d in districts:
        if d["district"] in TARGET_DISTRICTS:
            row_a = df_after[(df_after["District"] == d["district"]) & (df_after["State"] == d["state"])].iloc[0]
            aqi_v, tier_s, _, _, _, calc_s, _ = compute_district_value(
                d, df_live, k_nearest=3, flagged_station_names=flagged_set, station_assignments=new_st_to_dist
            )
            after_targets[d["district"]] = (aqi_v, row_a["Tier"], row_a["Stations_Inside"], len(calc_s))

    # Changed stations
    changed = []
    for st_name in sorted(old_st_to_dists):
        old_d = old_st_to_dists[st_name]
        new_d = new_st_to_dist.get(st_name)
        if len(old_d) == 0 and new_d is None:
            continue
        if len(old_d) == 1 and old_d[0] == new_d:
            continue
        changed.append((st_name, old_d, new_d))

    print(f"\n=== CHANGED STATIONS ({len(changed)}) ===")
    for st_name, old_d, new_d in changed:
        print(f"  - {st_name}: {old_d} -> {new_d}")

    print("\n=== TARGET DISTRICTS: BEFORE vs AFTER ===")
    for dn in TARGET_DISTRICTS:
        b = before_targets.get(dn)
        a = after_targets.get(dn)
        print(f"  {dn:12s} | BEFORE: AQI={b[0]}, n_inside={b[2]}, calc={b[3]} | AFTER: AQI={a[0]}, tier={a[1]}, calc={a[3]}")

    print("\n=== TIER COUNTS (TOTAL 594): BEFORE vs AFTER ===")
    print(f"  BEFORE: {before_tiers} (sum={sum(before_tiers.values())})")
    print(f"  AFTER : {after_tiers} (sum={sum(after_tiers.values())})")

    print(f"\n=== STATE MISMATCH KEPT ({len(mismatch_kept)}) ===")
    for item in mismatch_kept:
        print(f"  - {item}")


if __name__ == "__main__":
    main()
