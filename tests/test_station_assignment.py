import os
import sys
import unittest
import pandas as pd
from shapely.geometry import Polygon, mapping

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from district_idw_engine import assign_station_districts, compute_district_value


def _box(lon_min, lat_min, lon_max, lat_max):
    return mapping(Polygon([
        (lon_min, lat_min),
        (lon_max, lat_min),
        (lon_max, lat_max),
        (lon_min, lat_max),
        (lon_min, lat_min),
    ]))


class TestStationAssignment(unittest.TestCase):
    def test_border_station_assigned_to_exactly_one_district_deepest_inside(self):
        # Overlapping polygons in the same state: station is at (77.15, 28.50)
        # District A: [77.0, 77.2] -> distance to boundary = 0.05
        # District B: [77.1, 77.5] -> distance to boundary = 0.05 on left, let's make A deeper (0.10 vs 0.05)
        districts = [
            {"district": "DistA", "state": "StateX", "latitude": 28.5, "longitude": 77.1, "geometry": _box(77.0, 28.4, 77.3, 28.6)},
            {"district": "DistB", "state": "StateX", "latitude": 28.5, "longitude": 77.3, "geometry": _box(77.1, 28.4, 77.5, 28.6)},
        ]
        # Point at (77.12, 28.50): inside DistA by 0.12 (x=77.0..77.3), inside DistB by 0.02 (x=77.1..77.5)
        df = pd.DataFrame([
            {"station": "Border_Stn", "state": "StateX", "latitude": 28.50, "longitude": 77.12, "aqi": 150.0, "pm25": 60.0}
        ])
        assigned, kept = assign_station_districts(districts, df)
        self.assertEqual(assigned["Border_Stn"], ("DistA", "StateX"))
        self.assertEqual(kept, [])

        # Verify compute_district_value assigns it to DistA only, not DistB
        aqi_a, tier_a, _, _, _, _, _ = compute_district_value(districts[0], df, all_districts=districts)
        aqi_b, tier_b, _, _, _, _, _ = compute_district_value(districts[1], df, all_districts=districts)
        self.assertEqual(aqi_a, 150)
        self.assertEqual(tier_a, "Measured (1 station)")
        self.assertEqual(tier_b, "Estimated")

    def test_haryana_station_inside_delhi_within_10km_moves_to_haryana(self):
        # Delhi polygon: [77.00, 77.20] x [28.40, 28.70]
        # Haryana polygon: [76.80, 76.98] x [28.40, 28.70] (about 2 km west of 77.00)
        districts = [
            {"district": "Delhi", "state": "Delhi", "latitude": 28.55, "longitude": 77.10, "geometry": _box(77.00, 28.40, 77.20, 28.70)},
            {"district": "Gurgaon", "state": "Haryana", "latitude": 28.55, "longitude": 76.89, "geometry": _box(76.80, 28.40, 76.98, 28.70)},
        ]
        # Station at (77.01, 28.55) is inside Delhi polygon, ~2.9 km from Gurgaon polygon
        df_near = pd.DataFrame([
            {"station": "Teri_Mock - HSPCB", "state": "Haryana", "latitude": 28.55, "longitude": 77.01, "aqi": 310.0, "pm25": 133.0}
        ])
        assigned, kept = assign_station_districts(districts, df_near)
        self.assertEqual(assigned["Teri_Mock - HSPCB"], ("Gurgaon", "Haryana"))
        self.assertEqual(kept, [])

        # Station at (77.19, 28.55) is > 20 km from Gurgaon polygon -> kept in Delhi & logged in state_mismatch_kept
        df_far = pd.DataFrame([
            {"station": "Far_HSPCB", "state": "Haryana", "latitude": 28.55, "longitude": 77.19, "aqi": 310.0, "pm25": 133.0}
        ])
        assigned_far, kept_far = assign_station_districts(districts, df_far)
        self.assertEqual(assigned_far["Far_HSPCB"], ("Delhi", "Delhi"))
        self.assertEqual(len(kept_far), 1)
        self.assertEqual(kept_far[0]["station"], "Far_HSPCB")

    def test_state_aliases_telangana_uttarakhand_odisha(self):
        districts = [
            {"district": "Hyderabad", "state": "Andhra Pradesh", "latitude": 17.38, "longitude": 78.48, "geometry": _box(78.30, 17.20, 78.60, 17.50)},
            {"district": "Dehradun", "state": "Uttaranchal", "latitude": 30.31, "longitude": 78.03, "geometry": _box(77.90, 30.20, 78.20, 30.45)},
            {"district": "Cuttack", "state": "Orissa", "latitude": 20.46, "longitude": 85.88, "geometry": _box(85.70, 20.30, 86.05, 20.60)},
        ]
        df = pd.DataFrame([
            {"station": "Hyd_Stn", "state": "Telangana", "latitude": 17.38, "longitude": 78.48, "aqi": 120.0},
            {"station": "Dehra_Stn", "state": "Uttarakhand", "latitude": 30.31, "longitude": 78.03, "aqi": 90.0},
            {"station": "Cuttack_Stn", "state": "Odisha", "latitude": 20.46, "longitude": 85.88, "aqi": 110.0},
        ])
        assigned, kept = assign_station_districts(districts, df)
        self.assertEqual(assigned["Hyd_Stn"], ("Hyderabad", "Andhra Pradesh"))
        self.assertEqual(assigned["Dehra_Stn"], ("Dehradun", "Uttaranchal"))
        self.assertEqual(assigned["Cuttack_Stn"], ("Cuttack", "Orissa"))
        self.assertEqual(kept, [])

    def test_station_with_no_polygon_unchanged_and_idw_fallback_preserved(self):
        districts = [
            {"district": "DistA", "state": "StateX", "latitude": 28.50, "longitude": 77.10, "geometry": _box(77.00, 28.40, 77.20, 28.60)},
        ]
        df = pd.DataFrame([
            {"station": "Outside_Stn", "state": "StateX", "latitude": 28.50, "longitude": 77.30, "aqi": 140.0}
        ])
        assigned, kept = assign_station_districts(districts, df)
        self.assertIsNone(assigned["Outside_Stn"])
        self.assertEqual(kept, [])

        aqi_val, tier, nearest_st, _, _, _, method = compute_district_value(districts[0], df, all_districts=districts)
        self.assertEqual(aqi_val, 140)
        self.assertEqual(tier, "Estimated")
        self.assertEqual(nearest_st, "Outside_Stn")
        self.assertIn("IDW", method)

    def test_district_order_independence(self):
        d1 = {"district": "Alpha", "state": "StateX", "latitude": 28.5, "longitude": 77.1, "geometry": _box(77.0, 28.4, 77.3, 28.6)}
        d2 = {"district": "Beta", "state": "StateX", "latitude": 28.5, "longitude": 77.3, "geometry": _box(77.1, 28.4, 77.5, 28.6)}
        d3 = {"district": "Gamma", "state": "StateY", "latitude": 28.5, "longitude": 76.9, "geometry": _box(76.8, 28.4, 76.99, 28.6)}

        df = pd.DataFrame([
            {"station": "S1", "state": "StateX", "latitude": 28.50, "longitude": 77.20, "aqi": 100.0},
            {"station": "S2", "state": "StateY", "latitude": 28.50, "longitude": 77.01, "aqi": 200.0},
            {"station": "S3", "state": "StateX", "latitude": 28.50, "longitude": 77.80, "aqi": 150.0},
        ])
        res_fwd, kept_fwd = assign_station_districts([d1, d2, d3], df)
        res_rev, kept_rev = assign_station_districts([d3, d2, d1], df)
        self.assertEqual(res_fwd, res_rev)
        self.assertEqual(kept_fwd, kept_rev)
