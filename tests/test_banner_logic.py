import inspect
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import app
import cpcb_live_api


class TestBannerLogic(unittest.TestCase):
    def test_no_cached_snapshot_telemetry_amber_box_in_app(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()
        self.assertNotIn("Cached Snapshot Telemetry", code)

    def test_banner_content_for_fresh_stale_and_old(self):
        # FRESH (< 3h)
        df_fresh = pd.DataFrame([{"station": "S1"}, {"station": "S2"}])
        df_fresh.attrs = {
            "status": "FRESH",
            "newest_reading": "2026-12-07 21:00:00",
            "age_hours": 1.2,
            "cached_at": "2026-12-07 21:05:00",
            "records_fetched": 3900,
            "total_records": 3900,
        }
        lvl, text, cap = app.build_live_feed_banner_content(df_fresh)
        self.assertEqual(lvl, "success")
        self.assertIn("2026-12-07 21:00:00", text)
        self.assertIn("1.2h ago", text)
        self.assertIn("2026-12-07 21:05:00", cap)
        self.assertIn("3,900 of 3,900 records", cap)
        self.assertIn("2 stations", cap)
        self.assertIn("saved snapshot, the app did not fetch new data.", cap)
        self.assertFalse(cap.endswith(".."))

        # STALE (3-24h)
        df_stale = pd.DataFrame([{"station": "S1"}])
        df_stale.attrs = {
            "status": "STALE",
            "newest_reading": "2026-12-07 12:00:00",
            "age_hours": 10.0,
            "cached_at": "2026-12-07 12:05:00",
            "records_fetched": 100,
            "total_records": 100,
        }
        lvl_s, text_s, _ = app.build_live_feed_banner_content(df_stale)
        self.assertEqual(lvl_s, "warning")
        self.assertIn("10.0h ago", text_s)

        # OLD (> 24h)
        df_old = pd.DataFrame([{"station": "S1"}])
        df_old.attrs = {
            "status": "OLD",
            "newest_reading": "2026-12-05 12:00:00",
            "age_hours": 48.0,
            "cached_at": "2026-12-05 12:05:00",
            "records_fetched": 100,
            "total_records": 100,
        }
        lvl_o, text_o, _ = app.build_live_feed_banner_content(df_old)
        self.assertEqual(lvl_o, "error")
        self.assertIn("2 days old", text_o)

    def test_rate_limited_only_on_real_http_429(self):
        df_cached = pd.DataFrame([{"station": "S1", "aqi": 100}])
        df_cached.attrs = {"cached_at": "2026-12-07 10:00:00", "total_records": 100, "records_fetched": 100}

        # Case A: 0 records returned with HTTP 200 (no 429) -> must NOT say rate-limited
        resp_200 = MagicMock()
        resp_200.status = 200
        resp_200.read.return_value = json.dumps({"total": 0, "records": []}).encode("utf-8")
        conn_200 = MagicMock()
        conn_200.getresponse.return_value = resp_200

        with patch.object(cpcb_live_api, "_load_raw_cache", return_value=([], 0, 0, False, 0)), \
             patch.object(cpcb_live_api, "_save_raw_cache"), \
             patch.object(cpcb_live_api, "_load_cache", return_value=(df_cached, "STALE_CACHE", "cached")), \
             patch.object(cpcb_live_api, "get_api_key", return_value="mock_key"), \
             patch("http.client.HTTPSConnection", return_value=conn_200), \
             patch("time.sleep"):
            _, _, msg_200 = cpcb_live_api.fetch_live_cpcb_stations(force_refresh=True)
        self.assertNotIn("rate-limited", msg_200.lower())

        # Case B: HTTP 429 exceeds retries -> MUST say rate-limited
        resp_429 = MagicMock()
        resp_429.status = 429
        resp_429.getheader.return_value = None
        conn_429 = MagicMock()
        conn_429.getresponse.return_value = resp_429

        with patch.object(cpcb_live_api, "_load_raw_cache", return_value=([], 0, 0, False, 0)), \
             patch.object(cpcb_live_api, "_save_raw_cache"), \
             patch.object(cpcb_live_api, "_load_cache", return_value=(df_cached, "STALE_CACHE", "cached")), \
             patch.object(cpcb_live_api, "get_api_key", return_value="mock_key"), \
             patch("http.client.HTTPSConnection", return_value=conn_429), \
             patch("time.sleep"):
            _, _, msg_429 = cpcb_live_api.fetch_live_cpcb_stations(force_refresh=True)
        self.assertIn("rate-limited", msg_429.lower())

    def test_unverified_arithmetic_overlap_and_disjoint(self):
        ratio_59 = {f"R_{i}" for i in range(59)}
        # 3 overlapping + 17 unique = 20 spatial
        spatial_20 = {f"R_{i}" for i in range(3)} | {f"S_{i}" for i in range(17)}
        res_overlap = app.format_unverified_arithmetic(ratio_59, spatial_20)
        self.assertEqual(res_overlap, "76 unverified = 59 ratio + 20 spatial - 3 in both")

        disjoint_20 = {f"S_{i}" for i in range(20)}
        res_disjoint = app.format_unverified_arithmetic(ratio_59, disjoint_20)
        self.assertEqual(res_disjoint, "79 unverified = 59 ratio + 20 spatial - 0 in both")

    def test_all_caution_displays_read_single_source_and_watch_table_hides_index(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        self.assertNotIn("phys_caution_retained", code)
        self.assertNotIn("phys_caution_stations", code)
        self.assertNotIn("phys_caution_names_rank", code)
        self.assertGreaterEqual(code.count("get_caution_stations_summary("), 2)
        self.assertIn(
            "st.dataframe(df_watch_disp, use_container_width=True, height=220, hide_index=True)",
            code,
        )

    def test_default_page_size_is_100(self):
        sig = inspect.signature(cpcb_live_api.fetch_live_cpcb_stations)
        self.assertEqual(sig.parameters["page_size"].default, 100)
