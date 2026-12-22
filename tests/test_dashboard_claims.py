import ast
import os
import sys
import unittest
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import app
import pdf_bulletin_engine as pbe


class TestDashboardClaims(unittest.TestCase):
    def test_no_058_or_112_pm_multiplication_and_uses_extract_measured_pm(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        self.assertNotIn("0.58", code)
        self.assertNotIn("1.12", code)
        self.assertIn("extract_measured_pm_from_stations(", code)
        self.assertIn("format_pm_card_content(", code)

    def test_pm_card_content_measured_estimated_and_missing(self):
        # Measured tier
        t_m, v_m, s_m = app.format_pm_card_content("PM2.5", 142.5, "Measured (51 stations)", pm_count=51)
        self.assertEqual(t_m, "PM2.5 (measured, district median)")
        self.assertEqual(v_m, "142.5")
        self.assertEqual(s_m, "median of 51 stations")

        # Estimated tier
        t_e, v_e, s_e = app.format_pm_card_content(
            "PM10", 126.0, "Estimated", station_name="Sneh Nagar, Nanded - MPCB", distance_km=85.2, station_state="Maharashtra"
        )
        self.assertEqual(t_e, "PM10 (nearest station, not inside this district)")
        self.assertEqual(v_e, "126.0")
        self.assertEqual(s_e, "Measured at Sneh Nagar, Nanded - MPCB (85.2 km, Maharashtra)")

        # Missing value
        _, v_none, _ = app.format_pm_card_content("PM2.5", None, "Estimated")
        self.assertEqual(v_none, "not available for this district")

    def test_grap_guarded_by_is_delhi_ncr_and_non_ncr_gets_cpcb_health(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        self.assertGreaterEqual(code.count("is_delhi_ncr_district("), 2)
        self.assertFalse(pbe.is_delhi_ncr_district("Adilabad", "Andhra Pradesh"))
        self.assertTrue(pbe.is_delhi_ncr_district("Delhi", "Delhi"))

        cat, impact, advice = pbe.get_cpcb_health_advice(250)
        self.assertEqual(cat, "Poor")
        self.assertIn("prolonged exposure", impact)
        self.assertNotIn("GRAP", impact + advice)

    def test_forbidden_root_cause_strings_absent_and_new_titles_present(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        tree = ast.parse(code)
        string_literals = "\n".join(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )
        self.assertNotIn("Primary Culprit", string_literals)
        self.assertNotIn("Root-Cause Forensics", string_literals)

        self.assertIn("General source guidance for this type of area (not measured)", code)
        self.assertIn("Typical sources (archetype, not measured)", code)
        self.assertIn("no shares shown, because none were measured", code)
        self.assertIn("Nearest station to district centre", code)
        self.assertIn("14-day mean, {hcho_date_map}, {hcho_cache_map}", code)

        pbe_path = os.path.join(os.path.dirname(__file__), "..", "pdf_bulletin_engine.py")
        with open(pbe_path, "r", encoding="utf-8") as f:
            pbe_code = f.read()
        self.assertIn("Nearest station to district centre", pbe_code)
        self.assertNotIn("Nearest station distance", pbe_code)

    def test_pm_order_note_behaviour(self):
        expected = (
            "Note: the feed reports PM2.5 above PM10 here. Physically PM2.5 is a part of PM10, "
            "so treat both values with care (raw hourly feed, not validated by us)."
        )
        self.assertEqual(app.pm_order_note(129.0, 115.0), expected)
        self.assertEqual(app.pm_order_note(40.0, 80.0), "")
        self.assertEqual(app.pm_order_note(None, 80.0), "")
        self.assertEqual(app.pm_order_note(40.0, None), "")
        self.assertEqual(app.pm_order_note(float("nan"), 80.0), "")
        self.assertEqual(app.pm_order_note(40.0, float("nan")), "")
        self.assertEqual(app.pm_order_note(75.0, 75.0), "")

        expected_median = (
            "Note: PM2.5 is a median of 38 stations and PM10 is a median of 32 stations, "
            "so the two medians may use different stations and are not directly comparable. "
            "Treat both values with care (raw hourly feed, not validated by us)."
        )
        self.assertEqual(app.pm_order_note(159.0, 127.5, pm25_count=38, pm10_count=32), expected_median)
        self.assertEqual(app.pm_order_note(129.0, 115.0, pm25_count=None, pm10_count=None), expected)
        self.assertEqual(app.pm_order_note(80.0, 70.0, pm25_count=10, pm10_count=10), expected)
        self.assertEqual(app.pm_order_note(40.0, 80.0, pm25_count=38, pm10_count=32), "")
