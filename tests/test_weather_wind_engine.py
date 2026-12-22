import os
import sys
import json
import ssl
import time
import unittest
from unittest.mock import patch, MagicMock

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import certifi
import weather_wind_engine
from weather_wind_engine import (
    get_live_weather_and_dispersion,
    render_weather_card,
    _WEATHER_CACHE,
)
from app import render_weather_card as app_render_weather_card
from source_attribution_engine import analyze_hotspot_root_cause
from pdf_bulletin_engine import generate_district_pdf_bulletin


class TestWeatherWindEngine(unittest.TestCase):
    def setUp(self):
        _WEATHER_CACHE.clear()

    def tearDown(self):
        _WEATHER_CACHE.clear()

    def test_request_that_raises_gives_unavailable_and_none_never_constants(self):
        """
        7(a): A request that raises gives status "unavailable" and None values,
        never 26.5 or 7.5 (no climatology fallback).
        """
        with patch("urllib.request.urlopen", side_effect=Exception("Connection timed out")):
            res = get_live_weather_and_dispersion(28.6139, 77.2090, "Delhi")

        self.assertEqual(res["status"], "unavailable")
        self.assertIsNone(res["temperature"])
        self.assertIsNone(res["humidity"])
        self.assertIsNone(res["pressure"])
        self.assertIsNone(res["wind_speed"])
        self.assertIsNone(res["wind_direction_deg"])
        self.assertIsNone(res["wind_cardinal"])
        self.assertIsNone(res["wind_arrow"])
        self.assertIsNone(res["wind_gusts"])
        self.assertIsNone(res["dispersion_index"])
        self.assertIsNone(res["dispersion_category"])
        self.assertIsNone(res["stagnation_risk"])
        self.assertIsNone(res["badge_color"])
        self.assertIsNone(res["advisory_note"])

        # Never return climatology constants
        self.assertNotEqual(res["temperature"], 26.5)
        self.assertNotEqual(res["wind_speed"], 7.5)
        self.assertNotEqual(res["humidity"], 65.0)
        self.assertNotEqual(res["pressure"], 1008.0)
        self.assertNotEqual(res["dispersion_index"], 43.4)

    def test_good_response_gives_ok_and_correct_parsing(self):
        """
        7(b): A good response gives status "ok", source "Open-Meteo",
        fetched_at (UTC), and correct parsing.
        """
        mock_payload = {
            "current": {
                "temperature_2m": 31.4,
                "relative_humidity_2m": 48.0,
                "surface_pressure": 1013.2,
                "wind_speed_10m": 12.6,
                "wind_direction_10m": 90.0,
                "wind_gusts_10m": 16.4,
            }
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(mock_payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = None

        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = get_live_weather_and_dispersion(28.6139, 77.2090, "Delhi")

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["source"], "Open-Meteo")
        self.assertIsNotNone(res["fetched_at"])
        self.assertIn("UTC", res["fetched_at"])
        self.assertEqual(res["temperature"], 31.4)
        self.assertEqual(res["humidity"], 48.0)
        self.assertEqual(res["pressure"], 1013.2)
        self.assertEqual(res["wind_speed"], 12.6)
        self.assertEqual(res["wind_direction_deg"], 90.0)
        self.assertEqual(res["wind_cardinal"], "E")
        self.assertEqual(res["wind_arrow"], "←")
        self.assertEqual(res["wind_gusts"], 16.4)
        self.assertIsNotNone(res["dispersion_index"])
        self.assertIsNotNone(res["dispersion_category"])
        self.assertIsNotNone(res["stagnation_risk"])

    def test_failures_not_cached_longer_than_60s(self):
        """
        7(c): Failures are cached for at most 60 seconds; successful results are cached for 15 minutes.
        """
        fake_time = [1000.0]

        def get_time():
            return fake_time[0]

        mock_payload = {
            "current": {
                "temperature_2m": 25.0,
                "relative_humidity_2m": 50.0,
                "surface_pressure": 1010.0,
                "wind_speed_10m": 10.0,
                "wind_direction_10m": 180.0,
            }
        }
        mock_good_resp = MagicMock()
        mock_good_resp.read.return_value = json.dumps(mock_payload).encode("utf-8")
        mock_good_resp.__enter__.return_value = mock_good_resp
        mock_good_resp.__exit__.return_value = None

        with patch("time.time", side_effect=get_time):
            # 1. At t=1000, call fails
            with patch("urllib.request.urlopen", side_effect=Exception("First network failure")):
                res1 = get_live_weather_and_dispersion(28.6139, 77.2090)
                self.assertEqual(res1["status"], "unavailable")

            # 2. At t=1030 (30s later), within 60s failure TTL -> returns cached failure without urlopen
            fake_time[0] = 1030.0
            with patch("urllib.request.urlopen") as mock_open:
                res2 = get_live_weather_and_dispersion(28.6139, 77.2090)
                self.assertEqual(res2["status"], "unavailable")
                mock_open.assert_not_called()

            # 3. At t=1061 (61s later), failure cache expired -> urlopen is called again and succeeds
            fake_time[0] = 1061.0
            with patch("urllib.request.urlopen", return_value=mock_good_resp) as mock_open:
                res3 = get_live_weather_and_dispersion(28.6139, 77.2090)
                self.assertEqual(res3["status"], "ok")
                mock_open.assert_called_once()

    def test_weather_card_helper_shows_no_dispersion_index_when_unavailable(self):
        """
        7(d): The weather card helper shows ONE grey card "Weather unavailable (Open-Meteo could not be reached)"
        and shows no dispersion index when unavailable.
        """
        card_html = render_weather_card({"status": "unavailable"})
        self.assertIn("Weather unavailable (Open-Meteo could not be reached)", card_html)
        self.assertNotIn("dispersion_index", card_html.lower())
        self.assertNotIn("dispersion index", card_html.lower())
        self.assertNotIn("adi:", card_html.lower())
        self.assertNotIn("stagnation", card_html.lower())
        self.assertNotIn("surface wind vector", card_html.lower())

        # Also verify app.py's exported helper
        app_html = app_render_weather_card({"status": "unavailable"})
        self.assertIn("Weather unavailable (Open-Meteo could not be reached)", app_html)
        self.assertNotIn("dispersion_index", app_html.lower())

        # When status is "ok", shows Open-Meteo, as of HH:MM
        ok_info = {
            "status": "ok",
            "temperature": 27.5,
            "humidity": 60.0,
            "pressure": 1012.0,
            "wind_speed": 10.5,
            "wind_direction_deg": 180.0,
            "wind_cardinal": "S",
            "wind_arrow": "↑",
            "dispersion_index": 52.0,
            "dispersion_category": "Moderate Dispersion",
            "stagnation_risk": "Moderate Ventilation",
            "badge_color": "#CA8A04",
            "advisory_note": "Steady surface breeze.",
            "source": "Open-Meteo",
            "fetched_at": "14:30 UTC"
        }
        ok_html = render_weather_card(ok_info)
        self.assertIn("Open-Meteo, as of 14:30", ok_html)
        self.assertIn("Dispersion Index", ok_html)

    def test_ssl_cert_verification_error_gives_unavailable_with_exception_type_in_message(self):
        """
        7(e): An ssl.SSLCertVerificationError gives status "unavailable" with the exception type
        name in the message, and no URL.
        """
        ssl_err = ssl.SSLCertVerificationError("certificate verify failed: certificate has expired (_ssl.c:1129)")
        with patch("urllib.request.urlopen", side_effect=ssl_err):
            res = get_live_weather_and_dispersion(28.6139, 77.2090)

        self.assertEqual(res["status"], "unavailable")
        msg = str(res.get("message"))
        self.assertIn("SSLCertVerificationError", msg)
        self.assertNotIn("http://", msg)
        self.assertNotIn("https://", msg)

    def test_request_uses_context_created_with_certifi_where(self):
        """
        7(f): The request builds and uses a TLS context created with ssl.create_default_context(cafile=certifi.where()).
        """
        mock_payload = {
            "current": {
                "temperature_2m": 22.0,
                "relative_humidity_2m": 55.0,
                "surface_pressure": 1014.0,
                "wind_speed_10m": 8.0,
                "wind_direction_10m": 270.0,
            }
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(mock_payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = None

        with patch("ssl.create_default_context", wraps=ssl.create_default_context) as spy_ssl, \
             patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:

            res = get_live_weather_and_dispersion(28.6139, 77.2090)
            self.assertEqual(res["status"], "ok")

            spy_ssl.assert_called_once_with(cafile=certifi.where())
            # Ensure the created context was passed into urlopen
            passed_context = mock_urlopen.call_args[1].get("context")
            self.assertIsNotNone(passed_context)
            self.assertIsInstance(passed_context, ssl.SSLContext)

    def test_source_attribution_and_pdf_bulletin_when_weather_unavailable(self):
        """
        6: source_attribution_engine and pdf_bulletin_engine skip wind/dispersion/stagnation
        and report 'weather not available' when weather is unavailable.
        """
        # source_attribution_engine
        res_met = analyze_hotspot_root_cause(
            district_name="TestDistrict",
            state_name="TestState",
            aqi=150.0,
            wind_speed=None,
            weather_status="unavailable"
        )
        self.assertEqual(res_met["meteorological_trigger"], "weather not available")

        # pdf_bulletin_engine
        unavail_weather = {
            "status": "unavailable",
            "temperature": None,
            "wind_speed": None,
            "dispersion_index": None,
            "stagnation_risk": None,
        }
        pdf_bytes = generate_district_pdf_bulletin(
            district_name="TestDistrict",
            state_name="TestState",
            aqi=150.0,
            aqi_cat="Moderate",
            pred_aqi=160.0,
            hcho_val=0.0002,
            hcho_risk="Moderate",
            source="CPCB",
            directives=["Action 1"],
            health_advisories=["Advisory 1"],
            weather_info=unavail_weather,
            root_cause_info=res_met
        )
        self.assertIsNotNone(pdf_bytes)
        self.assertGreater(len(pdf_bytes), 1000)


if __name__ == "__main__":
    unittest.main()
