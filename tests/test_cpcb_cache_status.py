import os
import sys
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock
import pandas as pd

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cpcb_live_api
from cpcb_live_api import load_saved_cpcb_snapshot, fetch_live_cpcb_stations, _load_cache
import scripts.refresh_live_snapshot as refresh_script


class TestCPCBCacheStatus(unittest.TestCase):
    def test_age_to_status_mapping(self):
        """
        Tests age to status mapping:
        - 1 hour old -> FRESH
        - 10 hours old -> STALE
        - 40 days old -> OLD
        """
        now = datetime.now()
        cases = [
            (now - timedelta(hours=1), "FRESH"),
            (now - timedelta(hours=10), "STALE"),
            (now - timedelta(days=40), "OLD"),
        ]

        for reading_time, expected_status in cases:
            ts_str = reading_time.strftime("%d-%m-%Y %H:%M:%S")
            mock_cache_data = {
                "timestamp": reading_time.timestamp(),
                "updated_at": reading_time.strftime("%Y-%m-%d %H:%M:%S"),
                "records_fetched": 100,
                "total_records": 100,
                "records": [
                    {
                        "station": "Test Station",
                        "city": "Test City",
                        "state": "Test State",
                        "latitude": 28.61,
                        "longitude": 77.20,
                        "timestamp": ts_str,
                        "aqi": 120.0,
                    }
                ],
            }

            with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
                json.dump(mock_cache_data, tf)
                temp_path = tf.name

            try:
                with patch.object(cpcb_live_api, "CACHE_FILE", temp_path):
                    df, status, msg = load_saved_cpcb_snapshot()
                    self.assertEqual(status, expected_status, f"Expected {expected_status} for reading from {ts_str}, got {status}")
                    self.assertEqual(df.attrs.get("status"), expected_status)
                    self.assertIsNotNone(df.attrs.get("newest_reading"))
                    self.assertGreater(df.attrs.get("age_hours"), 0)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

    def test_stale_cache_never_returns_success_cached(self):
        """
        Ensures that a stale/old cache is never returned with status 'SUCCESS_CACHED'.
        """
        old_time = datetime.now() - timedelta(days=31)
        mock_old_cache = {
            "timestamp": old_time.timestamp(),
            "updated_at": old_time.strftime("%Y-%m-%d %H:%M:%S"),
            "records_fetched": 400,
            "total_records": 400,
            "records": [
                {
                    "station": "Old Station",
                    "city": "City",
                    "state": "State",
                    "latitude": 20.0,
                    "longitude": 78.0,
                    "timestamp": old_time.strftime("%d-%m-%Y %H:%M:%S"),
                    "aqi": 150.0,
                }
            ],
        }

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            json.dump(mock_old_cache, tf)
            temp_path = tf.name

        try:
            with patch.object(cpcb_live_api, "CACHE_FILE", temp_path):
                # 1. _load_cache() must return STALE_CACHE, not SUCCESS_CACHED
                df_cache, cache_status, _ = _load_cache()
                self.assertEqual(cache_status, "STALE_CACHE")
                self.assertNotEqual(cache_status, "SUCCESS_CACHED")

                # 2. load_saved_cpcb_snapshot() must return OLD, not SUCCESS_CACHED
                df_snap, snap_status, _ = load_saved_cpcb_snapshot()
                self.assertEqual(snap_status, "OLD")
                self.assertNotEqual(snap_status, "SUCCESS_CACHED")

                # 3. fetch_live_cpcb_stations(force_refresh=False) must NOT early-return SUCCESS_CACHED
                with patch.object(cpcb_live_api, "_load_raw_cache", return_value=([], 0, 0, False, 0)), \
                     patch.object(cpcb_live_api, "get_api_key", return_value="fake_key"), \
                     patch("time.sleep"), \
                     patch("http.client.HTTPSConnection") as mock_conn:
                    
                    mock_resp = MagicMock()
                    mock_resp.status = 429
                    mock_conn.return_value.getresponse.return_value = mock_resp

                    df_live, live_status, _ = fetch_live_cpcb_stations(force_refresh=False)
                    self.assertNotEqual(live_status, "SUCCESS_CACHED")
                    self.assertEqual(live_status, "STALE_CACHE")
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_refresh_script_does_not_overwrite_cache_on_partial_fetch(self):
        """
        Verifies that refresh_live_snapshot.py does not overwrite data/cpcb_live_cache.json
        if fetch_live_cpcb_stations returns a partial/incomplete fetch, and exits non-zero.
        """
        original_cache_content = json.dumps({"records": [{"station": "Original Unchanged Data"}]})

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write(original_cache_content)
            temp_cache_path = tf.name

        try:
            # Create a partial DataFrame (e.g. 500 of 3000 records)
            df_partial = pd.DataFrame([{"station": "Partial Station", "timestamp": "2026-11-24 10:00:00"}])
            df_partial.attrs["records_fetched"] = 500
            df_partial.attrs["total_records"] = 3000
            df_partial.attrs["is_complete"] = False

            with patch.object(refresh_script, "CACHE_FILE", temp_cache_path), \
                 patch.object(cpcb_live_api, "CACHE_FILE", temp_cache_path), \
                 patch.object(refresh_script, "fetch_live_cpcb_stations", return_value=(df_partial, "PARTIAL_FETCH", "Incomplete")):
                
                with self.assertRaises(SystemExit) as cm:
                    refresh_script.refresh_live_snapshot()

                # Must exit non-zero
                self.assertNotEqual(cm.exception.code, 0)

                # Verify file content is still the original content
                with open(temp_cache_path, "r", encoding="utf-8") as f:
                    content_after = f.read()
                self.assertEqual(content_after, original_cache_content)
        finally:
            if os.path.exists(temp_cache_path):
                os.unlink(temp_cache_path)


if __name__ == "__main__":
    unittest.main()
