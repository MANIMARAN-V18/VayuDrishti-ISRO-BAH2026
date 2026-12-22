import unittest
from unittest.mock import patch
from gee_satellite_hcho import get_district_hcho_sentinel5p, hcho_band

class TestHCHOStaleCache(unittest.TestCase):
    @patch("gee_satellite_hcho.load_hcho_cache")
    @patch("gee_satellite_hcho.load_hcho_cache_any_age")
    def test_stale_cache_returns_value_and_days_old(self, mock_any_age, mock_fresh_cache):
        # (a) a stale cache file with one district returns its value and a cache_status containing "days old"
        mock_fresh_cache.return_value = (None, None)
        mock_stale_data = {
            "Agra_Uttar Pradesh": {
                "district": "Agra",
                "state": "Uttar Pradesh",
                "hcho_mol_m2": 2.15e-4,
                "hcho_molec_cm2": 2.15e-4 * 6.022e19,
                "date_window": "2024-05-01 to 2024-05-14",
                "label": "Sentinel-5P satellite, 14-day mean",
                "status": "Available"
            }
        }
        mock_any_age.return_value = (mock_stale_data, "2024-05-01 to 2024-05-14", 15.3)

        res = get_district_hcho_sentinel5p("Agra", "Uttar Pradesh")
        self.assertIsNotNone(res["hcho_mol_m2"])
        self.assertAlmostEqual(res["hcho_mol_m2"], 2.15e-4, places=6)
        self.assertIn("days old", res.get("cache_status", ""))

    @patch("gee_satellite_hcho.load_hcho_cache")
    @patch("gee_satellite_hcho.load_hcho_cache_any_age")
    def test_no_cache_returns_not_available(self, mock_any_age, mock_fresh_cache):
        # (b) no cache file returns status "Not available (no valid pass)"
        mock_fresh_cache.return_value = (None, None)
        mock_any_age.return_value = (None, None, None)

        res = get_district_hcho_sentinel5p("UnknownDistrict", "UnknownState")
        self.assertEqual(res.get("status"), "Not available (no valid pass)")
        self.assertEqual(res.get("cache_status"), "Not available (no valid pass)")
        self.assertIsNone(res["hcho_density"])
        self.assertEqual(res["level"], "Not available")

    def test_hcho_band_cutoffs(self):
        # Testing hcho_band cut-offs: >=3.0e-4 Very High, >=2.0e-4 High, >=1.2e-4 Moderate, else Low, None -> No Data
        self.assertEqual(hcho_band(3.5e-4), "Very High")
        self.assertEqual(hcho_band(3.0e-4), "Very High")
        self.assertEqual(hcho_band(2.5e-4), "High")
        self.assertEqual(hcho_band(2.0e-4), "High")
        self.assertEqual(hcho_band(1.5e-4), "Moderate")
        self.assertEqual(hcho_band(1.2e-4), "Moderate")
        self.assertEqual(hcho_band(0.8e-4), "Low")
        self.assertEqual(hcho_band(None), "No Data")
        self.assertEqual(hcho_band(float("nan")), "No Data")

if __name__ == "__main__":
    unittest.main()
