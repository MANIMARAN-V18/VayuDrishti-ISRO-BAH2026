import os
import sys
import json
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


class TestCPCBPageSize(unittest.TestCase):
    def setUp(self):
        # Ensure tests do not touch disk caches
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

    def test_api_capping_at_10_completes_with_correct_count(self):
        """
        Test 8(a): A fake API that caps at 10 records still ends complete with
        the correct record count when caller requested page_size=100.
        """
        total_records = 35
        recorded_limits = []

        def mock_request(method, url, headers=None):
            parsed = urllib.parse.urlparse(url)
            params = urllib.parse.parse_qs(parsed.query)
            limit_val = int(params.get("limit", [100])[0])
            offset_val = int(params.get("offset", [0])[0])
            recorded_limits.append(limit_val)

            # API caps records at 10 even if caller requested 100
            recs_to_send = min(10, max(0, total_records - offset_val))
            resp_body = json.dumps({
                "total": total_records,
                "records": _build_dummy_raw_records(recs_to_send, start_offset=offset_val)
            }).encode("utf-8")

            resp = MagicMock()
            resp.status = 200
            resp.read.return_value = resp_body
            return resp

        mock_conn = MagicMock()
        mock_conn.getresponse.side_effect = lambda: mock_request(None, mock_conn.last_url)

        def record_url(method, url, headers=None):
            mock_conn.last_url = url

        mock_conn.request.side_effect = record_url

        with patch("http.client.HTTPSConnection", return_value=mock_conn):
            df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=100)

        self.assertEqual(status, "SUCCESS")
        self.assertEqual(df.attrs.get("records_fetched"), 35)
        self.assertEqual(df.attrs.get("total_records"), 35)
        # First request was 100; subsequent requests should have adapted to 10
        self.assertEqual(recorded_limits[0], 100)
        self.assertTrue(all(lim == 10 for lim in recorded_limits[1:]), f"Limits were: {recorded_limits}")

    def test_api_accepting_100_needs_38_requests_for_3724_records(self):
        """
        Test 8(b): A fake API that accepts 100 needs about 38 requests for 3,724 records.
        """
        total_records = 3724
        request_calls = []

        def mock_request(method, url, headers=None):
            parsed = urllib.parse.urlparse(url)
            params = urllib.parse.parse_qs(parsed.query)
            limit_val = int(params.get("limit", [100])[0])
            offset_val = int(params.get("offset", [0])[0])
            request_calls.append((offset_val, limit_val))

            recs_to_send = min(limit_val, max(0, total_records - offset_val))
            resp_body = json.dumps({
                "total": total_records,
                "records": _build_dummy_raw_records(recs_to_send, start_offset=offset_val)
            }).encode("utf-8")

            resp = MagicMock()
            resp.status = 200
            resp.read.return_value = resp_body
            return resp

        mock_conn = MagicMock()
        mock_conn.getresponse.side_effect = lambda: mock_request(None, mock_conn.last_url)

        def record_url(method, url, headers=None):
            mock_conn.last_url = url

        mock_conn.request.side_effect = record_url

        with patch("http.client.HTTPSConnection", return_value=mock_conn):
            df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=100)

        self.assertEqual(status, "SUCCESS")
        self.assertEqual(df.attrs.get("records_fetched"), 3724)
        self.assertEqual(df.attrs.get("total_records"), 3724)
        # 37 requests of 100 (3700) + 1 request of 24 = 38 requests total
        self.assertEqual(len(request_calls), 38)
        self.assertEqual(request_calls[0], (0, 100))
        self.assertEqual(request_calls[-1], (3700, 100))

    def test_429_sequence_waits_correct_times_and_gives_up_after_5_attempts(self):
        """
        Test 8(c): A 429 sequence waits the correct times (15, 30, 60, 120, 240 seconds)
        and gives up after 5 retry attempts per offset.
        """
        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 429
        mock_resp.getheader.return_value = None
        mock_resp.headers = {}
        mock_conn.getresponse.return_value = mock_resp

        with patch("http.client.HTTPSConnection", return_value=mock_conn):
            df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=10)

        # Filter sleep calls for 429 delays (15, 30, 60, 120, 240)
        delays_slept = [c[0][0] for c in self.mock_sleep.call_args_list if c[0][0] in [15, 30, 60, 120, 240]]
        self.assertEqual(delays_slept, [15, 30, 60, 120, 240])

        # Test with Retry-After header
        self.mock_sleep.reset_mock()
        mock_resp_retry = MagicMock()
        mock_resp_retry.status = 429
        mock_resp_retry.getheader.side_effect = lambda h: "45" if h == "Retry-After" else None
        mock_conn.getresponse.return_value = mock_resp_retry

        with patch("http.client.HTTPSConnection", return_value=mock_conn):
            df2, status2, msg2 = fetch_live_cpcb_stations(force_refresh=True, page_size=10)

        retry_after_slept = [c[0][0] for c in self.mock_sleep.call_args_list if c[0][0] == 45.0]
        self.assertEqual(len(retry_after_slept), 5)

    def test_400_error_on_page_size_100_falls_back_to_10(self):
        """
        Test 8(d): A 400 error on page_size=100 falls back to 10 on the retry.
        """
        requested_limits = []

        def mock_request(method, url, headers=None):
            parsed = urllib.parse.urlparse(url)
            params = urllib.parse.parse_qs(parsed.query)
            limit_val = int(params.get("limit", [100])[0])
            requested_limits.append(limit_val)

            resp = MagicMock()
            if limit_val > 10:
                resp.status = 400
                resp.read.return_value = b'{"error": "Invalid limit parameter > 10"}'
            else:
                resp.status = 200
                resp.read.return_value = json.dumps({
                    "total": 10,
                    "records": _build_dummy_raw_records(10, start_offset=0)
                }).encode("utf-8")
            return resp

        mock_conn = MagicMock()
        mock_conn.getresponse.side_effect = lambda: mock_request(None, mock_conn.last_url)

        def record_url(method, url, headers=None):
            mock_conn.last_url = url

        mock_conn.request.side_effect = record_url

        with patch("http.client.HTTPSConnection", return_value=mock_conn):
            df, status, msg = fetch_live_cpcb_stations(force_refresh=True, page_size=100)

        self.assertEqual(status, "SUCCESS")
        self.assertEqual(df.attrs.get("records_fetched"), 10)
        self.assertEqual(requested_limits[0], 100)
        self.assertEqual(requested_limits[1], 10)


if __name__ == "__main__":
    unittest.main()
