import os
import sys
import io
import json
import time
import tempfile
import urllib.parse
import unittest
from unittest.mock import patch, MagicMock

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cpcb_live_api
from cpcb_live_api import fetch_live_cpcb_stations
import scripts.refresh_live_snapshot as rls


def _build_dummy_raw_records(station_count, start_station_idx=0):
    records = []
    pollutants = ["PM2.5", "PM10", "NO2"]
    for i in range(station_count):
        station_id = start_station_idx + i
        for p in pollutants:
            records.append({
                "station": f"Station_{station_id}",
                "city": f"City_{station_id % 5}",
                "state": f"State_{station_id % 3}",
                "latitude": 28.5 + (station_id % 10) * 0.05,
                "longitude": 77.1 + (station_id % 10) * 0.05,
                "last_update": "25-11-2026 12:00:00",
                "pollutant_id": p,
                "avg_value": "60.0",
            })
    return records


class TestCPCBDatasetShrink(unittest.TestCase):
    def test_a_total_shrinks_restarts_twice_then_partial_fetch_cache_unchanged(self):
        """
        (a) total shrinks 3913 -> 3713 -> 1115 mid-run: restarts twice (mocked sleep),
        then PARTIAL_FETCH, cache unchanged byte-for-byte.
        """
        initial_cache_bytes = b'{"records": [{"station": "OldStation"}], "unmodified": true}'
        req_counter = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")
            with open(temp_cache_file, "wb") as f:
                f.write(initial_cache_bytes)

            def mock_request(method, url, headers=None):
                nonlocal req_counter
                req_counter += 1
                parsed = urllib.parse.urlparse(url)
                params = urllib.parse.parse_qs(parsed.query)
                offset_val = int(params.get("offset", [0])[0])

                resp = MagicMock()
                resp.status = 200

                # Attempt 0:
                # req 1 (offset 0): total 3913
                # req 2 (offset 100): total 3713 (drops >5% below 3913) -> sleep 120 -> restart 1
                # Attempt 1:
                # req 3 (offset 0): total 3713
                # req 4 (offset 100): total 1115 (drops >5% below 3713) -> sleep 120 -> restart 2
                # Attempt 2:
                # req 5 (offset 0): total 1115 (drops >5% below initial_total 3913) -> halts with PARTIAL_FETCH
                if req_counter == 1:
                    tot = 3913
                elif req_counter == 2:
                    tot = 3713
                elif req_counter == 3:
                    tot = 3713
                elif req_counter == 4:
                    tot = 1115
                else:
                    tot = 1115

                recs = _build_dummy_raw_records(33, start_station_idx=offset_val // 3)
                resp.read.return_value = json.dumps({
                    "total": tot,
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
            self.assertIn("dataset changed during fetch (total 3913 to 1115)", msg)
            self.assertFalse(df.attrs.get("is_complete"))

            # Restarts twice (sleep 120 called twice)
            sleep_120_calls = [args[0] for args, _ in mock_sleep.call_args_list if args and args[0] == 120]
            self.assertEqual(len(sleep_120_calls), 2)

            # Cache file unchanged byte-for-byte
            with open(temp_cache_file, "rb") as f:
                self.assertEqual(f.read(), initial_cache_bytes)

    def test_b_total_grows_completes(self):
        """
        (b) total grows 3969 -> 3980: completes.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")

            def mock_request(method, url, headers=None):
                parsed = urllib.parse.urlparse(url)
                params = urllib.parse.parse_qs(parsed.query)
                offset_val = int(params.get("offset", [0])[0])
                limit_val = int(params.get("limit", [100])[0])

                resp = MagicMock()
                resp.status = 200

                if offset_val == 0:
                    tot = 3969
                    count = 100
                elif offset_val + limit_val >= 3980:
                    tot = 3980
                    count = 3980 - offset_val
                else:
                    tot = 3980
                    count = limit_val

                recs = _build_dummy_raw_records((count // 3) + 1, start_station_idx=offset_val // 3)[:count]
                resp.read.return_value = json.dumps({
                    "total": tot,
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
            self.assertEqual(df.attrs.get("records_fetched"), 3980)
            self.assertEqual(df.attrs.get("total_records"), 3980)
            self.assertTrue(df.attrs.get("is_complete"))

    def test_c_suspicious_smaller_94_stations_with_old_cache_528_rejected(self):
        """
        (c) new snapshot of 94 stations with old cache of 528:
        rejected (SUSPICIOUS_SMALLER), cache unchanged.
        """
        old_cache = {
            "timestamp": time.time(),
            "records": [{"station": f"OldStation_{i}", "latitude": 28.5, "longitude": 77.1} for i in range(528)]
        }
        old_cache_bytes = json.dumps(old_cache, indent=2).encode("utf-8")

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")
            with open(temp_cache_file, "wb") as f:
                f.write(old_cache_bytes)

            raw_recs = _build_dummy_raw_records(94)

            def mock_request(method, url, headers=None):
                resp = MagicMock()
                resp.status = 200
                resp.read.return_value = json.dumps({
                    "total": len(raw_recs),
                    "records": raw_recs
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

                df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=len(raw_recs), force=False)

            self.assertEqual(status, "SUSPICIOUS_SMALLER")
            self.assertIn("new snapshot has 94 stations, old has 528; old snapshot kept", msg)
            self.assertEqual(len(df), 94)

            # Cache remains unchanged byte-for-byte
            with open(temp_cache_file, "rb") as f:
                self.assertEqual(f.read(), old_cache_bytes)

    def test_d_suspicious_smaller_with_force_replaced(self):
        """
        (d) same with --force: replaced.
        """
        old_cache = {
            "timestamp": time.time(),
            "records": [{"station": f"OldStation_{i}", "latitude": 28.5, "longitude": 77.1} for i in range(528)]
        }
        old_cache_bytes = json.dumps(old_cache, indent=2).encode("utf-8")

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")
            with open(temp_cache_file, "wb") as f:
                f.write(old_cache_bytes)

            raw_recs = _build_dummy_raw_records(94)

            def mock_request(method, url, headers=None):
                resp = MagicMock()
                resp.status = 200
                resp.read.return_value = json.dumps({
                    "total": len(raw_recs),
                    "records": raw_recs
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

                df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=len(raw_recs), force=True)

            self.assertEqual(status, "SUCCESS")
            self.assertEqual(len(df), 94)

            # Cache was replaced with 94 records
            with open(temp_cache_file, "r", encoding="utf-8") as f:
                saved_cache = json.load(f)
            self.assertEqual(len(saved_cache.get("records", [])), 94)

    def test_e_no_old_cache_accepted(self):
        """
        (e) no old cache: accepted.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")

            raw_recs = _build_dummy_raw_records(94)

            def mock_request(method, url, headers=None):
                resp = MagicMock()
                resp.status = 200
                resp.read.return_value = json.dumps({
                    "total": len(raw_recs),
                    "records": raw_recs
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

                df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=len(raw_recs), force=False)

            self.assertEqual(status, "SUCCESS")
            self.assertTrue(os.path.exists(temp_cache_file))
            with open(temp_cache_file, "r", encoding="utf-8") as f:
                saved_cache = json.load(f)
            self.assertEqual(len(saved_cache.get("records", [])), 94)

    def test_f_raw_cache_never_marked_complete_after_total_drop(self):
        """
        (f) raw cache is never marked complete after a total drop.
        """
        req_counter = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            temp_raw_cache_file = os.path.join(tmpdir, "cpcb_raw_records.json")

            def mock_request(method, url, headers=None):
                nonlocal req_counter
                req_counter += 1
                resp = MagicMock()
                resp.status = 200
                tot = 3913 if req_counter == 1 else 1115
                recs = _build_dummy_raw_records(33)
                resp.read.return_value = json.dumps({
                    "total": tot,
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

            # Check raw cache file
            self.assertTrue(os.path.exists(temp_raw_cache_file))
            with open(temp_raw_cache_file, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            self.assertFalse(raw_data.get("is_complete", False))

    def test_refresh_script_prints_rejection_and_exits_1_on_suspicious_smaller(self):
        """
        Verify scripts/refresh_live_snapshot.py prints rejection and exits code 1
        when status is SUSPICIOUS_SMALLER, and with --force exits 0.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache_file = os.path.join(tmpdir, "cpcb_live_cache.json")
            old_cache = {
                "timestamp": time.time(),
                "records": [{"station": f"OldStation_{i}"} for i in range(528)]
            }
            with open(temp_cache_file, "w", encoding="utf-8") as f:
                json.dump(old_cache, f)

            fake_df = MagicMock()
            fake_df.empty = False
            fake_df.__len__.return_value = 94

            # Without force: rejects and exits 1
            with patch.object(rls, "CACHE_FILE", temp_cache_file), \
                 patch.object(rls, "fetch_live_cpcb_stations", return_value=(fake_df, "SUSPICIOUS_SMALLER", "new snapshot has 94 stations, old has 528; old snapshot kept")), \
                 patch("sys.stdout", new_callable=io.StringIO) as mock_stdout, \
                 patch("sys.argv", ["refresh_live_snapshot.py"]):

                with self.assertRaises(SystemExit) as cm:
                    rls.refresh_live_snapshot()
                self.assertEqual(cm.exception.code, 1)
                self.assertIn("Refresh rejected: new snapshot has 94 stations, old has 528. Old snapshot kept.", mock_stdout.getvalue())

            # With --force: passes force=True and completes
            fake_df.attrs = {
                "records_fetched": 282,
                "total_records": 282,
                "is_complete": True,
                "newest_reading": "2026-11-29 11:00:00"
            }
            fake_df.get.return_value = ["2026-11-29 11:00:00"]

            with patch.object(rls, "CACHE_FILE", temp_cache_file), \
                 patch.object(rls, "fetch_live_cpcb_stations", return_value=(fake_df, "SUCCESS", "Complete")), \
                 patch("sys.stdout", new_callable=io.StringIO) as mock_stdout, \
                 patch("sys.argv", ["refresh_live_snapshot.py", "--force"]):

                with self.assertRaises(SystemExit) as cm:
                    rls.refresh_live_snapshot()
                self.assertEqual(cm.exception.code, 0)
                self.assertIn("Successfully refreshed snapshot: 94 valid stations across 282 records.", mock_stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
