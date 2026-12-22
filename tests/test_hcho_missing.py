import unittest
from unittest.mock import patch
from gee_satellite_hcho import get_district_hcho_sentinel5p
from source_attribution_engine import analyze_hotspot_root_cause

class TestHCHOMissing(unittest.TestCase):
    @patch("gee_satellite_hcho.load_hcho_cache")
    def test_missing_hcho_returns_none_and_not_available(self, mock_load_cache):
        # (a) missing value gives hcho_density None and level "Not available"
        mock_load_cache.return_value = ({}, "2024-06-01 to 2024-06-14")
        res = get_district_hcho_sentinel5p("NonExistentDistrict", "NonExistentState")
        self.assertIsNone(res["hcho_density"])
        self.assertEqual(res["level"], "Not available")

    @patch("gee_satellite_hcho.load_hcho_cache")
    def test_cached_value_3e15_returns_density_3_and_low(self, mock_load_cache):
        # (b) 3e15 molec/cm2 gives density 3.0 and level "Low"
        mock_cache = {
            "TestDist_TestState": {
                "district": "TestDist",
                "state": "TestState",
                "hcho_mol_m2": 3e15 / 6.022e19,
                "hcho_molec_cm2": 3e15,
                "formatted": "3.00e+15 molec/cm²",
                "date_window": "2024-06-01 to 2024-06-14",
                "label": "Sentinel-5P satellite, 14-day mean",
                "status": "Available"
            }
        }
        mock_load_cache.return_value = (mock_cache, "2024-06-01 to 2024-06-14")
        res = get_district_hcho_sentinel5p("TestDist", "TestState")
        self.assertEqual(res["hcho_density"], 3.0)
        self.assertEqual(res["level"], "Low")

    def test_analyze_hotspot_root_cause_hcho_formatting(self):
        # (c) analyze_hotspot_root_cause("Delhi","Delhi",250,None) returns text without "mol/"; with 1.5e-4 the text contains "mol/m2"
        res_none = analyze_hotspot_root_cause("Delhi", "Delhi", 250, None)
        text_none = res_none["detailed_diagnostic"]
        self.assertNotIn("mol/", text_none)

        res_val = analyze_hotspot_root_cause("Delhi", "Delhi", 250, 1.5e-4)
        text_val = res_val["detailed_diagnostic"]
        self.assertIn("mol/m2", text_val)

if __name__ == "__main__":
    unittest.main()
