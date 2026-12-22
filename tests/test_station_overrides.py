import unittest
import pandas as pd

import district_idw_engine as die


def _square_polygon(lon_min, lat_min, lon_max, lat_max):
    return {
        "type": "Polygon",
        "coordinates": [[
            [lon_min, lat_min],
            [lon_max, lat_min],
            [lon_max, lat_max],
            [lon_min, lat_max],
            [lon_min, lat_min],
        ]],
    }


class TestStationOverrides(unittest.TestCase):
    def test_override_moves_station_to_named_polygon_only(self):
        districts = [
            {"district": "Jhajjar", "state": "Haryana", "geometry": _square_polygon(76.5, 28.5, 77.0, 29.0)},
            {"district": "Rohtak", "state": "Haryana", "geometry": _square_polygon(76.0, 29.0, 76.5, 29.5)},
        ]
        # Point sits inside Jhajjar, but override maps it to Rohtak
        df = pd.DataFrame([
            {"station": "MD University, Rohtak - HSPCB", "state": "Haryana", "latitude": 28.75, "longitude": 76.75},
        ])
        not_found = []
        s2d, _ = die.assign_station_districts(districts, df, override_not_found_out=not_found)
        self.assertEqual(s2d["MD University, Rohtak - HSPCB"], ("Rohtak", "Haryana"))
        self.assertEqual(not_found, [])

    def test_override_with_missing_polygon_is_ignored_and_listed(self):
        districts = [
            {"district": "Jhajjar", "state": "Haryana", "geometry": _square_polygon(76.5, 28.5, 77.0, 29.0)},
        ]
        df = pd.DataFrame([
            {"station": "MD University, Rohtak - HSPCB", "state": "Haryana", "latitude": 28.75, "longitude": 76.75},
        ])
        not_found = []
        s2d, _ = die.assign_station_districts(districts, df, override_not_found_out=not_found)
        # Rohtak polygon missing -> override ignored, falls back to B3r (Jhajjar)
        self.assertEqual(s2d["MD University, Rohtak - HSPCB"], ("Jhajjar", "Haryana"))
        self.assertIn("MD University, Rohtak - HSPCB", not_found)
        self.assertIn("MD University, Rohtak - HSPCB", die.LAST_OVERRIDE_TARGETS_NOT_FOUND)

    def test_station_without_override_keeps_b3r_behaviour(self):
        districts = [
            {"district": "Jhajjar", "state": "Haryana", "geometry": _square_polygon(76.5, 28.5, 77.0, 29.0)},
            {"district": "Rohtak", "state": "Haryana", "geometry": _square_polygon(76.0, 29.0, 76.5, 29.5)},
        ]
        df = pd.DataFrame([
            {"station": "Regular Station - HSPCB", "state": "Haryana", "latitude": 28.75, "longitude": 76.75},
        ])
        s2d, _ = die.assign_station_districts(districts, df)
        self.assertEqual(s2d["Regular Station - HSPCB"], ("Jhajjar", "Haryana"))

    def test_district_order_independence_with_overrides(self):
        districts_a = [
            {"district": "Jhajjar", "state": "Haryana", "geometry": _square_polygon(76.5, 28.5, 77.0, 29.0)},
            {"district": "Rohtak", "state": "Haryana", "geometry": _square_polygon(76.0, 29.0, 76.5, 29.5)},
            {"district": "Allahabad", "state": "Uttar Pradesh", "geometry": _square_polygon(81.5, 25.0, 82.0, 25.5)},
        ]
        districts_b = list(reversed(districts_a))
        df = pd.DataFrame([
            {"station": "MD University, Rohtak - HSPCB", "state": "Haryana", "latitude": 28.75, "longitude": 76.75},
            {"station": "Nagar Nigam, Prayagraj - UPPCB", "state": "Uttar Pradesh", "latitude": 24.8, "longitude": 81.2},
            {"station": "Regular Station - HSPCB", "state": "Haryana", "latitude": 28.75, "longitude": 76.75},
        ])
        s2d_a, kept_a = die.assign_station_districts(districts_a, df)
        s2d_b, kept_b = die.assign_station_districts(districts_b, df)
        self.assertEqual(s2d_a, s2d_b)
        self.assertEqual(kept_a, kept_b)

    def test_override_table_excludes_hyderabad_and_dabuna(self):
        for st_name, target in die.STATION_DISTRICT_OVERRIDES.items():
            self.assertNotIn("hyderabad", st_name.lower())
            self.assertNotIn("hyderabad", target[0].lower())
            self.assertNotIn("dabuna", st_name.lower())


if __name__ == "__main__":
    unittest.main()
