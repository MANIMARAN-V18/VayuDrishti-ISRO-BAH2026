import json
import unittest

import pandas as pd

from station_district_map import STATION_DISTRICT, ground_city_for_district


class TestStationDistrictMap(unittest.TestCase):
    def test_all_15_cities_in_dict_and_daily_combined(self):
        df = pd.read_csv("data/daily_combined.csv", usecols=["City"])
        csv_cities = set(df["City"].dropna().astype(str).str.strip().unique())
        self.assertEqual(len(STATION_DISTRICT), 15)
        self.assertEqual(set(STATION_DISTRICT.keys()), csv_cities)

    def test_each_state_district_exists_in_geojson(self):
        with open("data/india_districts_simplified.geojson", "r", encoding="utf-8") as f:
            geo = json.load(f)
        pairs = {
            (
                str(feat.get("properties", {}).get("NAME_1", "")).strip(),
                str(feat.get("properties", {}).get("NAME_2", "")).strip(),
            )
            for feat in geo.get("features", [])
        }
        for city, pair in STATION_DISTRICT.items():
            self.assertIn(pair, pairs, f"{city} -> {pair} missing from geojson")

    def test_ground_city_for_district_cases(self):
        self.assertIsNone(ground_city_for_district("New Delhi", "Delhi"))
        self.assertIsNone(ground_city_for_district("Visakhapatnam", "Andhra Pradesh"))
        self.assertEqual(ground_city_for_district("East", "Delhi"), "Delhi")
        self.assertEqual(ground_city_for_district("Pondicherry", "Puducherry"), "Puducherry")
        self.assertEqual(ground_city_for_district("Kancheepuram", "Tamil Nadu"), "Chennai")
        self.assertEqual(ground_city_for_district("Rangareddi", "Andhra Pradesh"), "Hyderabad")
        self.assertIsNone(ground_city_for_district("Chennai", "Tamil Nadu"))


if __name__ == "__main__":
    unittest.main()
