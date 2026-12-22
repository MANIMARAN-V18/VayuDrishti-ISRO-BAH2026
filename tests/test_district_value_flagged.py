import os
import sys
import ast
import unittest
import pandas as pd

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from district_idw_engine import compute_district_value, haversine_distance_km
import app


class TestDistrictValueFlagged(unittest.TestCase):
    def test_near_flagged_station_ignored_and_tier_low_confidence(self):
        """
        Test 5(a): A near flagged station plus far passed stations:
        compute_district_value with the flagged set gives tier 'Low confidence'
        and ignores the flagged station.
        """
        # Centroid for Adilabad
        district = {
            "district": "Adilabad",
            "state": "Telangana",
            "latitude": 19.2543,
            "longitude": 78.9662,
            "geometry": None
        }

        # Mock stations matching real-world coordinates and readings
        stations_data = [
            {
                "station": "MIDC Khutala, Chandrapur - MPCB",
                "city": "Chandrapur",
                "state": "Maharashtra",
                "latitude": 19.9775302,
                "longitude": 79.2337086,
                "aqi": 385.0,
                "pm25": 231.0,
                "pm10": 125.0,
                "timestamp": "25-11-2026 14:00:00"
            },
            {
                "station": "Sneh Nagar, Nanded - MPCB",
                "city": "Nanded",
                "state": "Maharashtra",
                "latitude": 19.173852,
                "longitude": 77.296291,
                "aqi": 163.0,
                "pm25": 62.0,
                "pm10": 126.0,
                "timestamp": "25-11-2026 14:00:00"
            },
            {
                "station": "Kompally Municipal Office, Hyderabad - TSPCB",
                "city": "Hyderabad",
                "state": "Telangana",
                "latitude": 17.5385,
                "longitude": 78.4878,
                "aqi": 66.0,
                "pm25": 24.0,
                "pm10": 66.0,
                "timestamp": "25-11-2026 14:00:00"
            },
            {
                "station": "Ashta Vinayak Nagar, Hingoli - MPCB",
                "city": "Hingoli",
                "state": "Maharashtra",
                "latitude": 19.7214,
                "longitude": 77.1472,
                "aqi": 110.0,
                "pm25": None,
                "pm10": 110.0,
                "timestamp": "25-11-2026 14:00:00"
            }
        ]
        df_stations = pd.DataFrame(stations_data)
        flagged_set = {"MIDC Khutala, Chandrapur - MPCB"}

        # 1. With flagged set: Khutala is excluded -> nearest is Nanded (~175 km) -> Low confidence (100-250 km)
        aqi_val, tier, nearest_st, dist_km, st_ts, calc_stns, method = compute_district_value(
            district_dict=district,
            stations_df=df_stations,
            k_nearest=3,
            flagged_station_names=flagged_set
        )

        self.assertEqual(tier, "Low confidence")
        self.assertEqual(nearest_st, "Sneh Nagar, Nanded - MPCB")
        self.assertGreater(dist_km, 100.0)
        self.assertLessEqual(dist_km, 250.0)
        self.assertAlmostEqual(dist_km, 175.6, delta=1.5)
        # Khutala must not be used in calculation
        used_names = [s.get("station") for s in calc_stns]
        self.assertNotIn("MIDC Khutala, Chandrapur - MPCB", used_names)
        self.assertEqual(aqi_val, 117)

        # 2. Control comparison: without flagged set, Khutala is used -> nearest is Khutala (~85 km) -> Estimated (<=100 km)
        aqi_raw, tier_raw, near_raw, dist_raw, _, calc_raw, _ = compute_district_value(
            district_dict=district,
            stations_df=df_stations,
            k_nearest=3,
            flagged_station_names=None
        )
        self.assertEqual(tier_raw, "Estimated")
        self.assertEqual(near_raw, "MIDC Khutala, Chandrapur - MPCB")
        self.assertLessEqual(dist_raw, 100.0)
        self.assertAlmostEqual(dist_raw, 85.2, delta=1.5)
        self.assertIn("MIDC Khutala, Chandrapur - MPCB", [s.get("station") for s in calc_raw])
        self.assertEqual(aqi_raw, 306)

    def test_all_compute_district_value_calls_in_app_pass_flagged_keyword(self):
        """
        Test 5(b): AST-based test verifying that every call to compute_district_value
        in app.py explicitly passes the keyword argument 'flagged_station_names'.
        """
        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
        with open(app_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename="app.py")

        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                if func_name == "compute_district_value":
                    calls.append(node)

        self.assertGreaterEqual(len(calls), 5, f"Expected at least 5 calls to compute_district_value in app.py, found {len(calls)}")

        for call_node in calls:
            kw_names = [kw.arg for kw in call_node.keywords]
            self.assertIn(
                "flagged_station_names",
                kw_names,
                f"compute_district_value call at line {call_node.lineno} in app.py does not pass 'flagged_station_names' keyword argument!"
            )

    def test_get_flagged_station_names_cached_helper(self):
        """
        Verifies that get_flagged_station_names detects unverified stations (ratio > 1.50).
        """
        mock_df = pd.DataFrame([
            {
                "station": "Valid_Station_1",
                "city": "C1",
                "state": "S1",
                "latitude": 28.5,
                "longitude": 77.2,
                "aqi": 100.0,
                "pm25": 50.0,
                "pm10": 100.0
            },
            {
                "station": "Bad_Station_Unverified",
                "city": "C2",
                "state": "S2",
                "latitude": 28.6,
                "longitude": 77.3,
                "aqi": 350.0,
                "pm25": 200.0,
                "pm10": 100.0  # ratio = 2.0 > 1.50 -> Unverified
            }
        ])

        flagged = app.get_flagged_station_names(mock_df)
        self.assertIsInstance(flagged, tuple)
        self.assertIn("Bad_Station_Unverified", flagged)
        self.assertNotIn("Valid_Station_1", flagged)


if __name__ == "__main__":
    unittest.main()
