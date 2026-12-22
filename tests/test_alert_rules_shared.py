import ast
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import alert_system

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app.py"
ALERT_PATH = REPO_ROOT / "alert_system.py"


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


def _make_station(
    name,
    lon,
    lat,
    aqi,
    ts_str,
    state="Delhi",
    pm25=120.0,
    pm10=160.0,
):
    return {
        "station": name,
        "city": state,
        "state": state,
        "latitude": lat,
        "longitude": lon,
        "aqi": float(aqi),
        "pm25": float(pm25),
        "pm10": float(pm10),
        "no2": 30.0,
        "so2": 10.0,
        "nh3": 20.0,
        "ozone": 25.0,
        "timestamp": ts_str,
    }


class TestAlertRulesShared(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_db = os.path.join(self.tmpdir.name, "alerts_history.db")
        self.tmp_csv = os.path.join(self.tmpdir.name, "alerts_history.csv")
        self.tmp_dry_csv = os.path.join(self.tmpdir.name, "dry_run_history.csv")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_cooldown_key_has_no_station_count_and_matches_legacy_rows(self):
        src = ALERT_PATH.read_text(encoding="utf-8")
        self.assertIn('target_key = f"{dist_name} District"', src)
        self.assertNotIn('target_key = f"{dist_name} District ({len(calc_stations)} stations)"', src)

        with patch.object(alert_system, "DB_PATH", self.tmp_db), \
             patch.object(alert_system, "CSV_PATH", self.tmp_csv):
            alert_system.init_alert_db()
            two_hours_ago = (datetime.now() - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
            conn = sqlite3.connect(self.tmp_db)
            conn.execute(
                """
                INSERT INTO alerts (timestamp, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (two_hours_ago, "Delhi District (51 stations)", "Delhi", "Delhi", 350.0, "test", "test", "Sent", "Auto-checked"),
            )
            conn.commit()
            conn.close()

            can_alert, reason, last_aqi = alert_system.check_alert_cooldown("Delhi District", 360.0, cooldown_hours=24)
            self.assertFalse(can_alert)
            self.assertEqual(last_aqi, 350.0)
            self.assertIn("Cooldown active", reason)

    def test_delhi_district_does_not_match_north_delhi_district(self):
        with patch.object(alert_system, "DB_PATH", self.tmp_db), \
             patch.object(alert_system, "CSV_PATH", self.tmp_csv):
            alert_system.init_alert_db()
            two_hours_ago = (datetime.now() - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
            conn = sqlite3.connect(self.tmp_db)
            conn.execute(
                """
                INSERT INTO alerts (timestamp, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (two_hours_ago, "North Delhi District (3 stations)", "North Delhi", "Delhi", 380.0, "test", "test", "Sent", "Auto-checked"),
            )
            conn.commit()
            conn.close()

            can_alert, _, last_aqi = alert_system.check_alert_cooldown("Delhi District", 360.0, cooldown_hours=24)
            self.assertTrue(can_alert)
            self.assertIsNone(last_aqi)

    def test_single_station_at_400_goes_to_watch_not_alerts(self):
        now = datetime(2026, 12, 11, 12, 0, 0)
        ts = (now - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
        districts = [{"district": "TestDist", "state": "Delhi", "geometry": _square_polygon(77.0, 28.0, 77.5, 28.5)}]
        df = pd.DataFrame([_make_station("St1", 77.25, 28.25, 400.0, ts)])

        alerts, watch = alert_system.evaluate_alert_candidates(
            df, districts, flagged_station_names=set(), ref_time=now, threshold=300.0
        )
        self.assertEqual(len(alerts), 0)
        self.assertEqual(len(watch), 1)
        self.assertEqual(watch[0]["district"], "TestDist")
        self.assertEqual(watch[0]["aqi"], 400)

    def test_two_fresh_stations_at_320_and_330_is_alert(self):
        now = datetime(2026, 12, 11, 12, 0, 0)
        ts = (now - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
        districts = [{"district": "TestDist", "state": "Delhi", "geometry": _square_polygon(77.0, 28.0, 77.5, 28.5)}]
        df = pd.DataFrame([
            _make_station("St1", 77.20, 28.20, 320.0, ts),
            _make_station("St2", 77.30, 28.30, 330.0, ts),
        ])

        alerts, watch = alert_system.evaluate_alert_candidates(
            df, districts, flagged_station_names=set(), ref_time=now, threshold=300.0
        )
        self.assertEqual(len(alerts), 1)
        self.assertEqual(len(watch), 0)
        self.assertEqual(alerts[0]["district"], "TestDist")
        self.assertEqual(alerts[0]["median_aqi"], 325)
        self.assertEqual(alerts[0]["station_count"], 2)

    def test_five_hour_old_readings_not_alert(self):
        now = datetime(2026, 12, 11, 12, 0, 0)
        ts_old = (now - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S")
        districts = [{"district": "TestDist", "state": "Delhi", "geometry": _square_polygon(77.0, 28.0, 77.5, 28.5)}]
        df = pd.DataFrame([
            _make_station("St1", 77.20, 28.20, 320.0, ts_old),
            _make_station("St2", 77.30, 28.30, 330.0, ts_old),
        ])

        alerts, watch = alert_system.evaluate_alert_candidates(
            df, districts, flagged_station_names=set(), ref_time=now, threshold=300.0
        )
        self.assertEqual(alerts, [])
        self.assertEqual(watch, [])

    def test_estimated_district_outside_polygon_never_alert(self):
        now = datetime(2026, 12, 11, 12, 0, 0)
        ts = (now - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
        districts = [{"district": "EmptyDist", "state": "Delhi", "geometry": _square_polygon(77.0, 28.0, 77.5, 28.5)}]
        # Stations outside EmptyDist polygon (would only be Estimated via IDW, never Measured)
        df = pd.DataFrame([
            _make_station("Out1", 77.80, 28.80, 420.0, ts),
            _make_station("Out2", 77.85, 28.85, 430.0, ts),
        ])

        alerts, watch = alert_system.evaluate_alert_candidates(
            df, districts, flagged_station_names=set(), ref_time=now, threshold=300.0
        )
        self.assertEqual(alerts, [])
        self.assertEqual(watch, [])

    def test_overlapping_polygons_assign_station_once(self):
        now = datetime(2026, 12, 11, 12, 0, 0)
        ts = (now - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
        # Two overlapping polygons; shared station at (77.5, 28.25) touches both boundaries
        districts = [
            {"district": "DistA", "state": "Delhi", "geometry": _square_polygon(77.0, 28.0, 77.5, 28.5)},
            {"district": "DistB", "state": "Haryana", "geometry": _square_polygon(77.5, 28.0, 78.0, 28.5)},
        ]
        df = pd.DataFrame([
            _make_station("BorderSt", 77.5, 28.25, 350.0, ts, state="Delhi"),
            _make_station("InsideA", 77.2, 28.25, 360.0, ts, state="Delhi"),
            _make_station("InsideB", 77.8, 28.25, 370.0, ts, state="Haryana"),
        ])

        alerts, watch = alert_system.evaluate_alert_candidates(
            df, districts, flagged_station_names=set(), ref_time=now, threshold=300.0
        )
        total_assigned = sum(a["station_count"] for a in alerts) + len(watch)
        self.assertEqual(total_assigned, 3)

    def test_scan_button_ast_calls_shared_function_and_cooldown_and_no_send(self):
        app_src = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(app_src)

        # Find the scan button `if st.button("🚀 SCAN ALL 593 DISTRICTS..."):` block
        scan_if = None
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                seg = ast.get_source_segment(app_src, node.test) or ""
                if "SCAN ALL 593 DISTRICTS" in seg:
                    scan_if = node
                    break

        self.assertIsNotNone(scan_if, "Scan button if-block not found in app.py")
        called_names = set()
        for node in ast.walk(scan_if):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called_names.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    called_names.add(node.func.attr)

        self.assertIn("evaluate_alert_candidates", called_names)
        self.assertIn("check_alert_cooldown", called_names)
        self.assertNotIn("send_smtp_alert_email", called_names)
        self.assertNotIn("run_alert_check", called_names)
        self.assertNotIn("compute_district_value", called_names)

    def _insert_alert_row(self, district_or_station, state, aqi, email_status, hours_ago=2):
        ts = (datetime.now() - timedelta(hours=hours_ago)).strftime("%Y-%m-%d %H:%M:%S")
        conn = sqlite3.connect(self.tmp_db)
        conn.execute(
            """
            INSERT INTO alerts (timestamp, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, district_or_station, district_or_station, state, float(aqi), "test", "test", email_status, "Auto-checked"),
        )
        conn.commit()
        conn.close()

    def test_cooldown_same_name_different_state_does_not_block(self):
        with patch.object(alert_system, "DB_PATH", self.tmp_db), \
             patch.object(alert_system, "CSV_PATH", self.tmp_csv):
            alert_system.init_alert_db()
            self._insert_alert_row("Aurangabad District", "Maharashtra", 340.0, "Sent")

            can_alert, _, last_aqi = alert_system.check_alert_cooldown(
                "Aurangabad District", 350.0, cooldown_hours=24, state="Bihar"
            )
            self.assertTrue(can_alert)
            self.assertIsNone(last_aqi)

    def test_cooldown_same_name_same_state_blocks_case_insensitive_trimmed(self):
        with patch.object(alert_system, "DB_PATH", self.tmp_db), \
             patch.object(alert_system, "CSV_PATH", self.tmp_csv):
            alert_system.init_alert_db()
            self._insert_alert_row("Aurangabad District", "  bihar  ", 340.0, "Sent")

            can_alert, reason, last_aqi = alert_system.check_alert_cooldown(
                "Aurangabad District", 350.0, cooldown_hours=24, state="Bihar"
            )
            self.assertFalse(can_alert)
            self.assertEqual(last_aqi, 340.0)
            self.assertIn("Cooldown active", reason)

    def test_cooldown_empty_state_legacy_row_still_blocks(self):
        with patch.object(alert_system, "DB_PATH", self.tmp_db), \
             patch.object(alert_system, "CSV_PATH", self.tmp_csv):
            alert_system.init_alert_db()
            self._insert_alert_row("Aurangabad District", "", 340.0, "Sent")

            can_alert, _, last_aqi = alert_system.check_alert_cooldown(
                "Aurangabad District", 350.0, cooldown_hours=24, state="Bihar"
            )
            self.assertFalse(can_alert)
            self.assertEqual(last_aqi, 340.0)

    def test_cooldown_state_none_behaves_as_before(self):
        with patch.object(alert_system, "DB_PATH", self.tmp_db), \
             patch.object(alert_system, "CSV_PATH", self.tmp_csv):
            alert_system.init_alert_db()
            self._insert_alert_row("Aurangabad District", "Maharashtra", 340.0, "Sent")

            can_alert, _, last_aqi = alert_system.check_alert_cooldown(
                "Aurangabad District", 350.0, cooldown_hours=24, state=None
            )
            self.assertFalse(can_alert)
            self.assertEqual(last_aqi, 340.0)

    def test_manual_scan_row_blocks_second_scan_but_not_sentinel_default(self):
        with patch.object(alert_system, "DB_PATH", self.tmp_db), \
             patch.object(alert_system, "CSV_PATH", self.tmp_csv):
            alert_system.init_alert_db()
            self._insert_alert_row("Delhi District", "Delhi", 360.0, "Manual Scan (No Email)")

            # Default sentinel statuses=('Sent', 'Pending') must NOT be blocked by Manual Scan row
            can_sentinel, _, last_sentinel = alert_system.check_alert_cooldown(
                "Delhi District", 370.0, cooldown_hours=24, state="Delhi"
            )
            self.assertTrue(can_sentinel)
            self.assertIsNone(last_sentinel)

            # Manual scan call includes 'Manual Scan (No Email)' and MUST be blocked (< +50 rise)
            can_scan, _, last_scan = alert_system.check_alert_cooldown(
                "Delhi District",
                370.0,
                cooldown_hours=24,
                state="Delhi",
                statuses=("Sent", "Pending", "Manual Scan (No Email)"),
            )
            self.assertFalse(can_scan)
            self.assertEqual(last_scan, 360.0)

            # +50 rise still bypasses manual scan cooldown
            can_spike, _, _ = alert_system.check_alert_cooldown(
                "Delhi District",
                410.0,
                cooldown_hours=24,
                state="Delhi",
                statuses=("Sent", "Pending", "Manual Scan (No Email)"),
            )
            self.assertTrue(can_spike)

    def test_delhi_and_north_delhi_do_not_match_with_state(self):
        with patch.object(alert_system, "DB_PATH", self.tmp_db), \
             patch.object(alert_system, "CSV_PATH", self.tmp_csv):
            alert_system.init_alert_db()
            self._insert_alert_row("North Delhi District (3 stations)", "Delhi", 380.0, "Sent")

            can_alert, _, last_aqi = alert_system.check_alert_cooldown(
                "Delhi District", 360.0, cooldown_hours=24, state="Delhi"
            )
            self.assertTrue(can_alert)
            self.assertIsNone(last_aqi)


if __name__ == "__main__":
    unittest.main()
