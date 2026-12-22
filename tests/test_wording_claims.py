import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import app
import pdf_bulletin_engine as pbe


class TestWordingClaims(unittest.TestCase):
    def test_forbidden_strings_absent_from_app_string_literals(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        forbidden = [
            "INSAT-3D",
            "LIVE CPCB FEED",
            "REALTIME",
            "Real-time ranked",
            "predicted hazard levels",
            "every 60 minutes",
            "identify petrochemical",
        ]
        tree = ast.parse(code)
        string_literals = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        joined = "\n".join(string_literals)
        for phrase in forbidden:
            self.assertNotIn(phrase, joined, f"Forbidden phrase found in app.py string literals: {phrase}")

    def test_required_new_labels_exist_in_app(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        self.assertIn("SAVED CPCB SNAPSHOT", code)
        self.assertIn(
            "Districts ranked from the saved hourly CPCB snapshot. Sort by instant AQI and filter by state. Each row shows its data tier.",
            code,
        )
        self.assertIn(
            "State names follow the Census 2001 boundary file (for example Telangana districts are under Andhra Pradesh, Uttaranchal = Uttarakhand, Orissa = Odisha).",
            code,
        )
        self.assertIn("The alert workflow is run manually; no schedule is active.", code)
        self.assertIn("current wind and dispersion (Open-Meteo, at report time)", code)
        self.assertIn("Higher values are a regional indicator only. This dashboard does not identify sources from them.", code)

    def test_aqi_card_caption_no_nested_brackets_and_weather_utc_ist(self):
        est_cap = app.format_aqi_card_caption("🟠", "Poor", "Estimated")
        self.assertEqual(est_cap, "🟠 Poor, CPCB, Estimated (IDW, 3 nearest stations)")
        self.assertNotIn("((", est_cap)

        meas_cap = app.format_aqi_card_caption("🔴", "Very Poor", "Measured (57 stations)")
        self.assertEqual(meas_cap, "🔴 Very Poor, CPCB, Measured (57 stations)")

        w_lbl = app.format_weather_as_of_label("2026-12-11T01:30:00Z")
        self.assertEqual(w_lbl, "Open-Meteo, as of 01:30 UTC (07:00 IST)")

    def test_pdf_measured_tier_count_vs_used_count(self):
        res = pbe._format_data_source_block("Measured (57 stations)", 1.8, station_count=51)
        self.assertIn("Tier: Measured | 57 stations in the district | 51 used for the PM2.5 median", res)

    def test_logged_alert_history_audit_caption(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()
        expected = (
            "Rows logged before the alert rules were unified (December 2026) with email_status "
            "'Manual Scan (No Email)' come from the old scan rules (all tiers, including Estimated "
            "districts, and no reading-age filter). They are kept for audit, were not emailed, "
            "and do not follow the current alert rules."
        )
        tree = ast.parse(code)
        literals = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        self.assertIn(expected, literals)
