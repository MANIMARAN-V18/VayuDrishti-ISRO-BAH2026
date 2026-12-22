import os
import sys
import json
import time
import glob
import tempfile
import urllib.parse
import unittest
from unittest.mock import patch, MagicMock

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cpcb_live_api
from cpcb_live_api import fetch_live_cpcb_stations


def _build_dummy_raw_records(count, start_offset=0):
    records = []
    pollutants = ["PM2.5", "PM10", "NO2"]
    for i in range(count):
        idx = start_offset + i
        station_id = idx // 3
        p_id = pollutants[idx % 3]
        records.append({
            "station": f"Station_{station_id}",
            "city": f"City_{station_id % 5}",
            "state": f"State_{station_id % 3}",
            "latitude": 28.5 + (station_id % 10) * 0.05,
            "longitude": 77.1 + (station_id % 10) * 0.05,
            "last_update": "25-11-2026 12:00:00",
            "pollutant_id": p_id,
            "avg_value": "60.0",
        })
    return records


class TestCPCBIncompletePagination(unittest.TestCase):
    def test_empty_page_at_offset_200_triggers_3_retries_and_returns_partial_fetch(self):
        """
        4(a): Empty page at offset 200 of 3969 triggers 3 retries (5s, 10s, 20s),
        then returns PARTIAL_FETCH, and cache file is unchanged byte-for-byte.
        """
        initial_cache_bytes = b'{"records": [{"station": "OldValidStation"}], "unmodified": true}'
        total_records = 3969
        request_log = []

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")
            with open(temp_cache_file, "wb") as f:
                f.write(initial_cache_bytes)

            def mock_request(method, url, headers=None):
                parsed = urllib.parse.urlparse(url)
                params = urllib.parse.parse_qs(parsed.query)
                offset_val = int(params.get("offset", [0])[0])
                limit_val = int(params.get("limit", [100])[0])
                request_log.append((offset_val, limit_val))

                resp = MagicMock()
                resp.status = 200
                if offset_val == 0:
                    recs = _build_dummy_raw_records(100, start_offset=0)
                elif offset_val == 100:
                    recs = _build_dummy_raw_records(100, start_offset=100)
                else:
                    # Offset 200: empty records
                    recs = []

                resp.read.return_value = json.dumps({
                    "total": total_records,
                    "records": recs
                }).encode("utf-8")
                return resp

            mock_conn = MagicMock()
            mock_conn.getresponse.side_effect = lambda: mock_request(None, mock_conn.last_url)

            def record_url(method, url, headers=None):
                mock_conn.last_url = url

            mock_conn.request.side_effect = record_url

            with patch.object(cpcb_live_api, "CACHE_FILE", temp_cache_file), \
                 patch.object(cpcb_live_api, "RAW_CACHE_FILE", temp_raw_cache_file), \
                 patch.object(cpcb_live_api, "get_api_key", return_value="mock_api_key"), \
                 patch("http.client.HTTPSConnection", return_value=mock_conn), \
                 patch("time.sleep") as mock_sleep:

                df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=100)

            # Verification of status and attributes
            self.assertEqual(status, "PARTIAL_FETCH")
            self.assertIsNotNone(df)
            self.assertEqual(df.attrs.get("records_fetched"), 200)
            self.assertEqual(df.attrs.get("total_records"), 3969)
            self.assertFalse(df.attrs.get("is_complete"))
            self.assertIn("200 of 3969", msg)
            self.assertIn("offset 200", msg)

            # Verification of 3 retries at offset 200
            offset_200_requests = [req for req in request_log if req[0] == 200]
            # 1 initial attempt + 3 retries = 4 requests at offset 200
            self.assertEqual(len(offset_200_requests), 4)

            # Verification of sleep delays [5, 10, 20]
            sleep_delays = [call[0][0] for call in mock_sleep.call_args_list if call[0][0] in [5, 10, 20]]
            self.assertEqual(sleep_delays, [5, 10, 20])

            # Verification that cache file is unchanged byte-for-byte
            with open(temp_cache_file, "rb") as f:
                current_cache_bytes = f.read()
            self.assertEqual(current_cache_bytes, initial_cache_bytes)

    def test_short_page_in_middle_triggers_3_retries_and_returns_partial_fetch(self):
        """
        4(b): Short page in the middle gives the same result.
        Offset 0 returns 100, offset 100 returns 100, offset 200 returns 50 (when total is 3969).
        Triggers 3 retries (5s, 10s, 20s), returns PARTIAL_FETCH, and cache is unchanged.
        """
        initial_cache_bytes = b'{"records": [{"station": "OldValidStation"}], "unmodified": true}'
        total_records = 3969
        request_log = []

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")
            with open(temp_cache_file, "wb") as f:
                f.write(initial_cache_bytes)

            def mock_request(method, url, headers=None):
                parsed = urllib.parse.urlparse(url)
                params = urllib.parse.parse_qs(parsed.query)
                offset_val = int(params.get("offset", [0])[0])
                limit_val = int(params.get("limit", [100])[0])
                request_log.append((offset_val, limit_val))

                resp = MagicMock()
                resp.status = 200
                if offset_val == 0:
                    recs = _build_dummy_raw_records(100, start_offset=0)
                elif offset_val == 100:
                    recs = _build_dummy_raw_records(100, start_offset=100)
                else:
                    # Offset 200: short page of 50 records (< page_size 100 and offset+50 < 3969)
                    recs = _build_dummy_raw_records(50, start_offset=200)

                resp.read.return_value = json.dumps({
                    "total": total_records,
                    "records": recs
                }).encode("utf-8")
                return resp

            mock_conn = MagicMock()
            mock_conn.getresponse.side_effect = lambda: mock_request(None, mock_conn.last_url)

            def record_url(method, url, headers=None):
                mock_conn.last_url = url

            mock_conn.request.side_effect = record_url

            with patch.object(cpcb_live_api, "CACHE_FILE", temp_cache_file), \
                 patch.object(cpcb_live_api, "RAW_CACHE_FILE", temp_raw_cache_file), \
                 patch.object(cpcb_live_api, "get_api_key", return_value="mock_api_key"), \
                 patch("http.client.HTTPSConnection", return_value=mock_conn), \
                 patch("time.sleep") as mock_sleep:

                df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=100)

            self.assertEqual(status, "PARTIAL_FETCH")
            self.assertIsNotNone(df)
            self.assertEqual(df.attrs.get("records_fetched"), 200)
            self.assertEqual(df.attrs.get("total_records"), 3969)
            self.assertFalse(df.attrs.get("is_complete"))

            offset_200_requests = [req for req in request_log if req[0] == 200]
            self.assertEqual(len(offset_200_requests), 4)

            sleep_delays = [call[0][0] for call in mock_sleep.call_args_list if call[0][0] in [5, 10, 20]]
            self.assertEqual(sleep_delays, [5, 10, 20])

            with open(temp_cache_file, "rb") as f:
                current_cache_bytes = f.read()
            self.assertEqual(current_cache_bytes, initial_cache_bytes)

    def test_total_changing_from_3969_to_3980_mid_run_still_completes(self):
        """
        4(c): Total changing from 3969 to 3980 mid-run still completes.
        """
        request_log = []

        def mock_request(method, url, headers=None):
            parsed = urllib.parse.urlparse(url)
            params = urllib.parse.parse_qs(parsed.query)
            offset_val = int(params.get("offset", [0])[0])
            limit_val = int(params.get("limit", [100])[0])
            request_log.append((offset_val, limit_val))

            # Total is 3969 initially, then at offset >= 200 total increases to 3980
            current_total = 3980 if offset_val >= 200 else 3969
            recs_to_send = min(limit_val, max(0, current_total - offset_val))

            resp = MagicMock()
            resp.status = 200
            resp.read.return_value = json.dumps({
                "total": current_total,
                "records": _build_dummy_raw_records(recs_to_send, start_offset=offset_val)
            }).encode("utf-8")
            return resp

        mock_conn = MagicMock()
        mock_conn.getresponse.side_effect = lambda: mock_request(None, mock_conn.last_url)

        def record_url(method, url, headers=None):
            mock_conn.last_url = url

        mock_conn.request.side_effect = record_url

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")

            with patch.object(cpcb_live_api, "CACHE_FILE", temp_cache_file), \
                 patch.object(cpcb_live_api, "RAW_CACHE_FILE", temp_raw_cache_file), \
                 patch.object(cpcb_live_api, "get_api_key", return_value="mock_api_key"), \
                 patch("http.client.HTTPSConnection", return_value=mock_conn), \
                 patch("time.sleep"):

                df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=100)

            self.assertEqual(status, "SUCCESS")
            self.assertEqual(df.attrs.get("records_fetched"), 3980)
            self.assertEqual(df.attrs.get("total_records"), 3980)
            self.assertTrue(df.attrs.get("is_complete"))
            # Verified that requests went all the way up to offset 3900 (fetching last 80 records)
            self.assertEqual(request_log[-1], (3900, 100))

    def test_full_fetch_replaces_cache_atomically_with_status_success(self):
        """
        4(d): Full fetch replaces the cache atomically with status SUCCESS.
        """
        old_cache_data = {"records": [{"station": "OldStation"}], "timestamp": 12345}

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")
            with open(temp_cache_file, "w", encoding="utf-8") as f:
                json.dump(old_cache_data, f)

            total_records = 200

            def mock_request(method, url, headers=None):
                parsed = urllib.parse.urlparse(url)
                params = urllib.parse.parse_qs(parsed.query)
                offset_val = int(params.get("offset", [0])[0])
                limit_val = int(params.get("limit", [100])[0])

                recs = _build_dummy_raw_records(min(limit_val, total_records - offset_val), start_offset=offset_val)
                resp = MagicMock()
                resp.status = 200
                resp.read.return_value = json.dumps({
                    "total": total_records,
                    "records": recs
                }).encode("utf-8")
                return resp

            mock_conn = MagicMock()
            mock_conn.getresponse.side_effect = lambda: mock_request(None, mock_conn.last_url)

            def record_url(method, url, headers=None):
                mock_conn.last_url = url

            mock_conn.request.side_effect = record_url

            with patch.object(cpcb_live_api, "CACHE_FILE", temp_cache_file), \
                 patch.object(cpcb_live_api, "RAW_CACHE_FILE", temp_raw_cache_file), \
                 patch.object(cpcb_live_api, "get_api_key", return_value="mock_api_key"), \
                 patch("http.client.HTTPSConnection", return_value=mock_conn), \
                 patch("time.sleep"):

                df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=100)

            self.assertEqual(status, "SUCCESS")
            self.assertEqual(df.attrs.get("records_fetched"), 200)
            self.assertTrue(df.attrs.get("is_complete"))

            # Cache file replaced with new data
            with open(temp_cache_file, "r", encoding="utf-8") as f:
                new_cache = json.load(f)
            self.assertEqual(new_cache.get("records_fetched"), 200)
            self.assertEqual(new_cache.get("total_records"), 200)
            self.assertNotEqual(new_cache.get("timestamp"), 12345)

            # No temporary files left behind
            tmp_files = glob.glob(os.path.join(tmpdir, "*.tmp"))
            self.assertEqual(tmp_files, [])

    def test_raw_cache_with_is_complete_false_is_never_used_as_complete(self):
        """
        4(e): Raw cache with is_complete=False is never used as complete by
        fetch_live_cpcb_stations(force_refresh=False).
        """
        raw_records = _build_dummy_raw_records(200)
        recent_ts = time.time()

        # Incomplete raw cache: 200 records of 3969, is_complete=False
        incomplete_raw_tuple = (raw_records, 3969, 200, False, recent_ts)

        # 1. When API key is available, it must not return SUCCESS from incomplete raw cache;
        # it should proceed to fetch live from offset 200
        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 500  # Return error so live fetch stops without completing
        mock_conn.getresponse.return_value = mock_resp

        with patch.object(cpcb_live_api, "_load_cache", return_value=(None, None, None)), \
             patch.object(cpcb_live_api, "_load_raw_cache", return_value=incomplete_raw_tuple), \
             patch.object(cpcb_live_api, "get_api_key", return_value="mock_api_key"), \
             patch("http.client.HTTPSConnection", return_value=mock_conn), \
             patch("time.sleep"):

            df, status, msg = fetch_live_cpcb_stations(force_refresh=False)
            self.assertNotEqual(status, "SUCCESS")
            self.assertEqual(status, "FETCH_FAILED")

        # 2. When API key is missing, it returns fallback message, never complete SUCCESS
        with patch.object(cpcb_live_api, "_load_cache", return_value=(None, None, None)), \
             patch.object(cpcb_live_api, "_load_raw_cache", return_value=incomplete_raw_tuple), \
             patch.object(cpcb_live_api, "get_api_key", return_value=""):

            df2, status2, msg2 = fetch_live_cpcb_stations(force_refresh=False)
            self.assertNotEqual(status2, "SUCCESS")

    def test_refresh_script_prints_fetch_incomplete_and_exits_code_1_without_final_counts(self):
        """
        3(e): scripts/refresh_live_snapshot.py: if status is not 'SUCCESS', print
        'Fetch incomplete: <offset>/<total>, old snapshot kept (newest reading <time>).'
        and exit with code 1, without printing 'Final counts'.
        """
        import io
        import contextlib
        import pandas as pd
        import scripts.refresh_live_snapshot as refresh_script

        mock_df_old = pd.DataFrame([{"station": "OldStation"}])
        mock_df_old.attrs["newest_reading"] = "2026-11-25 14:00:00"

        mock_df_partial = pd.DataFrame(_build_dummy_raw_records(200))
        mock_df_partial.attrs["records_fetched"] = 200
        mock_df_partial.attrs["total_records"] = 3969
        mock_df_partial.attrs["is_complete"] = False

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            with open(temp_cache_file, "w", encoding="utf-8") as f:
                json.dump({"records": [{"station": "OldStation"}]}, f)

            buf = io.StringIO()
            with patch.object(refresh_script, "CACHE_FILE", temp_cache_file), \
                 patch.object(refresh_script, "load_saved_cpcb_snapshot", return_value=(mock_df_old, "FRESH", "saved snapshot")), \
                 patch.object(refresh_script, "fetch_live_cpcb_stations", return_value=(mock_df_partial, "PARTIAL_FETCH", "stopped at offset 200")), \
                 contextlib.redirect_stdout(buf):

                with self.assertRaises(SystemExit) as cm:
                    refresh_script.refresh_live_snapshot()

                self.assertEqual(cm.exception.code, 1)

            output = buf.getvalue()
            self.assertNotIn("Final counts", output)
            self.assertIn("Fetch incomplete: 200/3969, old snapshot kept (newest reading 2026-11-25 14:00:00).", output)


if __name__ == "__main__":
    unittest.main()
