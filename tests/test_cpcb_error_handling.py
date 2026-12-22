import os
import sys
import io
import json
import tempfile
import unittest
import contextlib
from unittest.mock import patch, MagicMock

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cpcb_live_api
from cpcb_live_api import fetch_live_cpcb_stations
import scripts.refresh_live_snapshot as refresh_script


class TestCPCBErrorHandling(unittest.TestCase):
    def setUp(self):
        # Prevent disk cache mutations during tests
        self.raw_cache_patch = patch.object(cpcb_live_api, "_load_raw_cache", return_value=([], 0, 0, False, 0))
        self.save_raw_patch = patch.object(cpcb_live_api, "_save_raw_cache")
        self.save_cache_patch = patch.object(cpcb_live_api, "_save_cache")
        self.api_key_patch = patch.object(cpcb_live_api, "get_api_key", return_value="mock_api_key_for_testing")
        self.sleep_patch = patch("time.sleep")

        self.raw_cache_patch.start()
        self.save_raw_patch.start()
        self.save_cache_patch.start()
        self.api_key_patch.start()
        self.mock_sleep = self.sleep_patch.start()

    def tearDown(self):
        self.sleep_patch.stop()
        self.api_key_patch.stop()
        self.save_cache_patch.stop()
        self.save_raw_patch.stop()
        self.raw_cache_patch.stop()

    def test_403_causes_exactly_one_request_and_no_sleep(self):
        """
        Test 5(a): A 403 on the first request causes exactly 1 request and no sleep.
        Returns ACCESS_DENIED.
        """
        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 403
        mock_conn.getresponse.return_value = mock_resp

        with patch("http.client.HTTPSConnection", return_value=mock_conn):
            df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=10)

        self.assertEqual(status, "ACCESS_DENIED")
        self.assertIsNone(df)
        self.assertEqual(mock_conn.request.call_count, 1)
        self.assertEqual(self.mock_sleep.call_count, 0)
        self.assertIn("data.gov.in refused the request (HTTP 403)", msg)
        self.assertIn("Not retrying", msg)

    def test_five_500_responses_stop_after_5_attempts_with_correct_sleeps(self):
        """
        Test 5(b): Five 500 responses stop after 5 attempts with the correct sleeps
        [3, 6, 12, 24, 48]. Returns FETCH_FAILED.
        """
        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 500
        mock_conn.getresponse.return_value = mock_resp

        with patch("http.client.HTTPSConnection", return_value=mock_conn):
            df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=10)

        self.assertEqual(status, "FETCH_FAILED")
        self.assertIsNone(df)
        self.assertEqual(mock_conn.request.call_count, 5)
        sleep_calls = [c[0][0] for c in self.mock_sleep.call_args_list]
        self.assertEqual(sleep_calls, [3, 6, 12, 24, 48])
        self.assertIn("Live fetch failed after 5 attempts at offset 0 (HTTP 500)", msg)

    def test_429_retry_after_3600_sleeps_only_300_seconds(self):
        """
        Test 5(c): Retry-After 3600 on 429 sleeps only 300 seconds.
        """
        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 429
        mock_resp.getheader.side_effect = lambda h: "3600" if h == "Retry-After" else None
        mock_resp.headers = {"Retry-After": "3600"}
        mock_conn.getresponse.return_value = mock_resp

        with patch("http.client.HTTPSConnection", return_value=mock_conn):
            df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=10)

        sleep_calls = [c[0][0] for c in self.mock_sleep.call_args_list]
        self.assertTrue(all(s == 300.0 for s in sleep_calls))
        self.assertIn(300.0, sleep_calls)
        self.assertNotIn(3600, sleep_calls)
        self.assertNotIn(3600.0, sleep_calls)

    def test_refresh_script_exits_code_1_and_preserves_cache_on_access_denied(self):
        """
        Test 5(d): The refresh script exits with code 1 and does not touch
        the cache file on ACCESS_DENIED.
        """
        import pandas as pd
        mock_df = pd.DataFrame([{"station": "S1"}])
        mock_df.attrs["newest_reading"] = "2026-10-24 16:00:00"
        mock_df.attrs["age_hours"] = 744.0

        denied_msg = "data.gov.in refused the request (HTTP 403). Check the API key and the network. Not retrying."

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            original_content = json.dumps({"records": [{"station": "S1"}], "total_records": 1})
            with open(temp_cache_file, "w", encoding="utf-8") as f:
                f.write(original_content)

            buf = io.StringIO()
            with patch.object(refresh_script, "CACHE_FILE", temp_cache_file), \
                 patch.object(refresh_script, "fetch_live_cpcb_stations", return_value=(None, "ACCESS_DENIED", denied_msg)), \
                 patch.object(refresh_script, "load_saved_cpcb_snapshot", return_value=(mock_df, "OLD", "old snapshot")), \
                 contextlib.redirect_stdout(buf):

                with self.assertRaises(SystemExit) as cm:
                    refresh_script.refresh_live_snapshot()

                self.assertEqual(cm.exception.code, 1)

            output = buf.getvalue()
            self.assertNotIn("Final counts", output)
            self.assertIn("Fetch failed: data.gov.in refused the request (HTTP 403). Check the API key and the network. Not retrying.", output)
            self.assertIn("Kept the old snapshot (newest reading 2026-10-24 16:00:00, 31 days old).", output)

            # Assert cache file was not modified
            with open(temp_cache_file, "r", encoding="utf-8") as f:
                current_content = f.read()
            self.assertEqual(current_content, original_content)


if __name__ == "__main__":
    unittest.main()
