import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import app


class TestStatusAndCards(unittest.TestCase):
    def test_status_dot_style_for_fresh_stale_and_old(self):
        s_fresh = app.build_status_dot_style("FRESH")
        self.assertIn("#10B981", s_fresh)
        self.assertNotIn("animation:none", s_fresh)

        s_stale = app.build_status_dot_style("STALE")
        self.assertIn("#F59E0B", s_stale)
        self.assertIn("animation:none", s_stale)
        self.assertIn("box-shadow:none", s_stale)

        s_old = app.build_status_dot_style("OLD")
        self.assertIn("#EF4444", s_old)
        self.assertIn("animation:none", s_old)
        self.assertIn("box-shadow:none", s_old)

    def test_measured_nearest_station_delta_tier_vs_used(self):
        txt_diff = app.format_measured_nearest_station_delta("Measured (57 stations)", 51, 1.8)
        self.assertEqual(txt_diff, "57 stations in the district (51 used for PM2.5); nearest 1.8 km")

        txt_eq = app.format_measured_nearest_station_delta("Measured (7 stations)", 7, 3.2)
        self.assertEqual(txt_eq, "7 stations in the district; nearest 3.2 km")

    def test_pm_card_missing_value_with_and_without_station_name(self):
        _, val_with_stn, _ = app.format_pm_card_content(
            "PM10",
            None,
            "Estimated",
            station_name="Sneh Nagar, Nanded - MPCB",
            distance_km=85.2,
        )
        self.assertEqual(val_with_stn, "not reported by the nearest station (Sneh Nagar, Nanded - MPCB)")

        _, val_no_stn, _ = app.format_pm_card_content("PM10", None, "Estimated", station_name=None)
        self.assertEqual(val_no_stn, "not available for this district")

        _, val_no_live, _ = app.format_pm_card_content(
            "PM10", None, "No data", station_name="No live stations available"
        )
        self.assertEqual(val_no_live, "not available for this district")
