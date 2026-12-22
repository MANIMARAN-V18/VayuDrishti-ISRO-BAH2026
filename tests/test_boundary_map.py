import unittest

from district_idw_engine import (
    extract_all_districts_from_geojson,
    load_india_districts_geojson,
)


class TestBoundaryMap(unittest.TestCase):
    def test_district_list_has_593_entries_and_excludes_data_not_available(self):
        geojson_data = load_india_districts_geojson()
        self.assertIsNotNone(geojson_data)
        self.assertEqual(len(geojson_data.get("features", [])), 594)

        districts = extract_all_districts_from_geojson(geojson_data)
        self.assertEqual(len(districts), 593)

        names_lower = [str(d.get("district", "")).strip().lower() for d in districts]
        self.assertNotIn("data not available", names_lower)


if __name__ == "__main__":
    unittest.main()
