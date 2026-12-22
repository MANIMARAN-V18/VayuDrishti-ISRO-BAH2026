import os
import sys
import unittest
from reportlab.pdfbase.ttfonts import TTFont

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pdf_bulletin_engine as pbe


def _flatten_spec_text(spec):
    parts = [
        spec["state_display"],
        spec["generated_str"],
        spec["reading_line"],
        spec["age_line"],
        spec.get("age_warning", ""),
        spec["data_source_text"],
        spec.get("telemetry_note", ""),
        spec["sec2_label"],
        spec["sec2_body"],
        spec.get("grap_heading", ""),
        spec["cpcb_cat"],
        spec["cpcb_impact"],
        spec["cpcb_advice"],
        spec.get("stations_section_text", ""),
        spec["footer_text"],
    ]
    for row in spec["telemetry_rows"]:
        parts.extend(str(c) for c in row)
    for d in spec["directives"]:
        parts.append(str(d))
    return "\n".join(parts)


class TestPdfBulletinLayout(unittest.TestCase):
    def test_adilabad_estimated_telangana_content_and_pdf_bytes(self):
        mock_rc = {
            "dominant_source": "Urban Mixed",
            "primary_reason": "Traffic",
            "local_generating_subzones": [
                "Central Business District & Outer Ring Road Chokepoints",
                "Metro Rail / Highway Flyover Construction Corridors",
                "Commercial Tech Corridor Diesel Generator Clusters",
            ],
            "source_percentages": {"Traffic": 50, "Dust": 50},
        }
        mock_weather = {
            "status": "ok",
            "wind_speed": 7.5,
            "wind_cardinal": "NW",
            "dispersion_index": 48.0,
            "dispersion_category": "Moderate",
            "stagnation_risk": "Moderate",
            "temperature": 28.0,
            "humidity": 60.0,
            "fetched_at": "2026-11-25T08:30:00Z",
        }
        font_info = pbe.register_pdf_fonts()
        spec = pbe.build_bulletin_content_spec(
            district_name="Adilabad",
            state_name="Andhra Pradesh",
            aqi=117,
            aqi_cat="Moderate",
            pred_aqi=None,
            hcho_val=1.4e-4,
            hcho_risk="Moderate",
            source="CPCB (IDW (3 nearest), Estimated)",
            directives=["Enforce anti-dust measures"],
            health_advisories=["Sensitive people should take care"],
            weather_info=mock_weather,
            root_cause_info=mock_rc,
            hcho_date="2026-11-11 to 2026-11-25",
            hcho_source="Sentinel-5P",
            tier="Estimated",
            nearest_station="Sneh Nagar, Nanded - MPCB",
            distance_km=85.2,
            reading_time="25-11-2026 14:00:00",
            snapshot_age_hours=48.0,
            pm25_measured=62.0,
            pm10_measured=126.0,
            pm_station_names="Sneh Nagar, Nanded - MPCB",
            pm_distance_km=85.2,
            hcho_cache_status="Cached, 2 days old",
            use_ascii_units=font_info["use_ascii_units"],
        )
        full_text = _flatten_spec_text(spec)

        self.assertIn("Telangana (Census 2001 boundary: Andhra Pradesh)", full_text)
        self.assertIn("Sneh Nagar, Nanded - MPCB", full_text)
        self.assertIn("85.2 km", full_text)
        self.assertIn("Reading time: 2026-11-25 14:00 IST", full_text)
        self.assertIn("Stations used:", full_text)
        self.assertIn("nearest stations (IDW)", full_text)
        self.assertIn("Measured at Sneh Nagar, Nanded - MPCB", full_text)
        self.assertIn("Satellite mean, regional indicator, not validated", full_text)
        self.assertIn("Cached, 2 days old", full_text)
        self.assertIn("General guidance for this type of area, not measured for this district", full_text)

        for forbidden in ("Outer Ring Road", "Metro", "GRAP", "Dominant", "Real-Time AQI Index", "50%"):
            self.assertNotIn(forbidden, full_text)
        self.assertNotIn("real-time", full_text.lower())
        self.assertNotIn("realtime", full_text.lower())

        # Verify no synthetic AQI * 0.58 or AQI * 1.12
        self.assertNotIn(str(round(117 * 0.58, 1)), full_text)
        self.assertNotIn(str(round(117 * 1.12, 1)), full_text)

        pdf_bytes = pbe.generate_district_pdf_bulletin(
            district_name="Adilabad",
            state_name="Andhra Pradesh",
            aqi=117,
            aqi_cat="Moderate",
            pred_aqi=None,
            hcho_val=1.4e-4,
            hcho_risk="Moderate",
            source="CPCB (IDW (3 nearest), Estimated)",
            directives=["Enforce anti-dust measures"],
            health_advisories=["Sensitive people should take care"],
            weather_info=mock_weather,
            root_cause_info=mock_rc,
            hcho_date="2026-11-11 to 2026-11-25",
            tier="Estimated",
            nearest_station="Sneh Nagar, Nanded - MPCB",
            distance_km=85.2,
            reading_time="25-11-2026 14:00:00",
            snapshot_age_hours=48.0,
            pm25_measured=62.0,
            pm10_measured=126.0,
            pm_station_names="Sneh Nagar, Nanded - MPCB",
            pm_distance_km=85.2,
            hcho_cache_status="Cached, 2 days old",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_delhi_ncr_has_grap_and_non_ncr_measured_does_not(self):
        delhi_spec = pbe.build_bulletin_content_spec(
            district_name="Delhi",
            state_name="Delhi",
            aqi=340,
            aqi_cat="Very Poor",
            pred_aqi=187.0,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB (Polygon Median, Measured)",
            directives=["Halt diesel generator sets"],
            health_advisories=[],
            tier="Measured (10 stations)",
            nearest_station="Anand Vihar, Delhi - DPCC",
            distance_km=2.1,
            reading_time="25-11-2026 14:00:00",
            snapshot_age_hours=1.5,
            pm25_measured=None,
            pm10_measured=None,
        )
        self.assertTrue(delhi_spec["is_ncr"])
        self.assertIn("Halt diesel generator sets", _flatten_spec_text(delhi_spec))
        self.assertIn("PM2.5 and PM10: not available for this district", _flatten_spec_text(delhi_spec))
        # Ensure no AQI * 0.58 or AQI * 1.12 when PM is missing
        self.assertNotIn(str(round(340 * 0.58, 1)), _flatten_spec_text(delhi_spec))
        self.assertNotIn(str(round(340 * 1.12, 1)), _flatten_spec_text(delhi_spec))

        delhi_pdf = pbe.generate_district_pdf_bulletin(
            district_name="Delhi",
            state_name="Delhi",
            aqi=340,
            aqi_cat="Very Poor",
            pred_aqi=187.0,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB (Polygon Median, Measured)",
            directives=["Halt diesel generator sets"],
            health_advisories=[],
            tier="Measured (10 stations)",
            nearest_station="Anand Vihar, Delhi - DPCC",
            distance_km=2.1,
            reading_time="25-11-2026 14:00:00",
            snapshot_age_hours=1.5,
        )
        self.assertTrue(delhi_pdf.startswith(b"%PDF"))

        blr_spec = pbe.build_bulletin_content_spec(
            district_name="Bengaluru",
            state_name="Karnataka",
            aqi=78,
            aqi_cat="Satisfactory",
            pred_aqi=82.0,
            hcho_val=1.1e-4,
            hcho_risk="Low",
            source="CPCB (Polygon Median, Measured)",
            directives=["Halt diesel generator sets"],
            health_advisories=[],
            tier="Measured (5 stations)",
            nearest_station="Bapuji Nagar, Bengaluru - KSPCB",
            distance_km=3.4,
            reading_time="25-11-2026 14:00:00",
            snapshot_age_hours=2.0,
            pm25_measured=28.0,
            pm10_measured=56.0,
            pm_station_names="Bapuji Nagar, Bengaluru - KSPCB",
            pm_distance_km=3.4,
        )
        self.assertFalse(blr_spec["is_ncr"])
        self.assertEqual(blr_spec["directives"], [])
        self.assertNotIn("GRAP", _flatten_spec_text(blr_spec))

        blr_pdf = pbe.generate_district_pdf_bulletin(
            district_name="Bengaluru",
            state_name="Karnataka",
            aqi=78,
            aqi_cat="Satisfactory",
            pred_aqi=82.0,
            hcho_val=1.1e-4,
            hcho_risk="Low",
            source="CPCB (Polygon Median, Measured)",
            directives=["Halt diesel generator sets"],
            health_advisories=[],
            tier="Measured (5 stations)",
            nearest_station="Bapuji Nagar, Bengaluru - KSPCB",
            distance_km=3.4,
            reading_time="25-11-2026 14:00:00",
            snapshot_age_hours=2.0,
            pm25_measured=28.0,
            pm10_measured=56.0,
            pm_station_names="Bapuji Nagar, Bengaluru - KSPCB",
            pm_distance_km=3.4,
        )
        self.assertTrue(blr_pdf.startswith(b"%PDF"))

    def test_health_text_follows_cpcb_category(self):
        cases = [
            (35, "Good", "Minimal impact"),
            (75, "Satisfactory", "Minor breathing discomfort to sensitive people"),
            (150, "Moderate", "asthma"),
            (250, "Poor", "prolonged exposure"),
            (350, "Very Poor", "Respiratory illness on prolonged exposure"),
            (450, "Severe", "seriously affects people with existing diseases"),
        ]
        for aqi_val, expected_cat, expected_phrase in cases:
            cat, impact, _ = pbe.get_cpcb_health_advice(aqi_val)
            self.assertEqual(cat, expected_cat)
            self.assertIn(expected_phrase, impact)

    def test_table_column_widths_fit_within_frame_width(self):
        widths = pbe.get_table_column_widths()
        frame_w = widths["frame_width"]
        self.assertLessEqual(sum(widths["meta"]), frame_w)
        self.assertLessEqual(sum(widths["telemetry"]), frame_w)

    def test_chosen_font_draws_every_character_in_content(self):
        font_info = pbe.register_pdf_fonts()
        spec = pbe.build_bulletin_content_spec(
            district_name="Adilabad",
            state_name="Andhra Pradesh",
            aqi=117,
            aqi_cat="Moderate",
            pred_aqi=None,
            hcho_val=1.4e-4,
            hcho_risk="Moderate",
            source="CPCB",
            directives=[],
            health_advisories=[],
            tier="Estimated",
            nearest_station="Nanded",
            distance_km=85.2,
            reading_time="25-11-2026 14:00:00",
            snapshot_age_hours=48.0,
            pm25_measured=62.0,
            pm10_measured=126.0,
            use_ascii_units=font_info["use_ascii_units"],
        )
        full_text = _flatten_spec_text(spec)
        if font_info["font_path"]:
            ttf = TTFont("_VerifyFont", font_info["font_path"])
            cmap = ttf.face.charWidths
            missing = {ch for ch in full_text if ch not in ("\n", "\r", "\t") and ord(ch) not in cmap}
            self.assertEqual(missing, set(), f"Missing glyphs in font {font_info['regular']}: {missing}")
        else:
            self.assertTrue(font_info["use_ascii_units"])
            non_ascii = {ch for ch in full_text if ord(ch) > 127}
            self.assertEqual(non_ascii, set(), f"Non-ASCII chars in ASCII fallback: {non_ascii}")

    def test_dispersion_label_not_numerical_boundary_layer(self):
        spec = pbe.build_bulletin_content_spec(
            district_name="Bengaluru",
            state_name="Karnataka",
            aqi=80,
            aqi_cat="Satisfactory",
            pred_aqi=None,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=[],
            health_advisories=[],
            weather_info={
                "status": "ok",
                "wind_speed": 6.0,
                "wind_cardinal": "E",
                "dispersion_index": 55.0,
                "dispersion_category": "Moderate",
                "stagnation_risk": "Low",
                "temperature": 25.0,
                "humidity": 65.0,
                "fetched_at": "2026-12-04T02:00:00Z",
            },
        )
        full_text = _flatten_spec_text(spec)
        self.assertNotIn("Numerical boundary layer", full_text)
        self.assertIn("Heuristic index (home-made, not validated)", full_text)

    def test_snapshot_age_computation_and_warning_thresholds(self):
        from datetime import datetime
        # Reading 2026-12-02 11:00 and report 2026-12-04 07:34 -> 44.6 h -> OLD
        spec_old = pbe.build_bulletin_content_spec(
            district_name="Delhi",
            state_name="Delhi",
            aqi=320,
            aqi_cat="Very Poor",
            pred_aqi=None,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=[],
            health_advisories=[],
            reading_time="2026-12-02 11:00:00",
            report_time=datetime(2026, 12, 4, 7, 34, 0, tzinfo=pbe.IST_TZ),
        )
        self.assertIn("44.6 h at report time", spec_old["age_line"])
        self.assertEqual(spec_old["age_warning"], "OLD snapshot: the data is more than 24 hours old.")

        # 5.0 h -> STALE
        spec_stale = pbe.build_bulletin_content_spec(
            district_name="Delhi",
            state_name="Delhi",
            aqi=320,
            aqi_cat="Very Poor",
            pred_aqi=None,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=[],
            health_advisories=[],
            reading_time="2026-12-04 02:34:00",
            report_time=datetime(2026, 12, 4, 7, 34, 0, tzinfo=pbe.IST_TZ),
        )
        self.assertIn("5.0 h at report time", spec_stale["age_line"])
        self.assertEqual(spec_stale["age_warning"], "STALE snapshot: 3 to 24 hours old.")

        # 1.0 h -> no warning
        spec_fresh = pbe.build_bulletin_content_spec(
            district_name="Delhi",
            state_name="Delhi",
            aqi=320,
            aqi_cat="Very Poor",
            pred_aqi=None,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=[],
            health_advisories=[],
            reading_time="2026-12-04 06:34:00",
            report_time=datetime(2026, 12, 4, 7, 34, 0, tzinfo=pbe.IST_TZ),
        )
        self.assertIn("1.0 h at report time", spec_fresh["age_line"])
        self.assertEqual(spec_fresh["age_warning"], "")

    def test_pm_row_titles_and_station_list_printed_once(self):
        # 1. Measured (several stations) - mocked Delhi with 28 stations
        stations_28 = [f"Delhi_Station_{i:02d} - DPCC" for i in range(1, 29)]
        spec_multi = pbe.build_bulletin_content_spec(
            district_name="Delhi",
            state_name="Delhi",
            aqi=350,
            aqi_cat="Very Poor",
            pred_aqi=187.0,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=["Halt diesel generator sets"],
            health_advisories=[],
            tier="Measured (28 stations)",
            nearest_station="; ".join(stations_28),
            distance_km=1.8,
            pm25_measured=180.0,
            pm10_measured=150.0,
            pm25_count=26,
            pm10_count=24,
            model_date="2024-06-26",
            stations_used_list=stations_28,
        )
        full_multi = _flatten_spec_text(spec_multi)
        self.assertIn("Measured particulate matter (district median)", full_multi)
        self.assertIn("median of 26 stations", full_multi)
        self.assertIn("median of 24 stations", full_multi)
        self.assertIn("PM2.5 median is higher than PM10 median; the two medians may use different stations.", full_multi)
        for st_name in stations_28:
            self.assertEqual(full_multi.count(st_name), 1, f"Station {st_name} did not appear exactly once")

        # District/state line: no nested brackets, no Delhi (Delhi)
        self.assertEqual(spec_multi["state_display"], "Delhi")
        self.assertNotIn("Delhi (Delhi)", full_multi)

        # Delhi GRAP heading contains STAGE
        self.assertIn("STAGE", spec_multi["grap_heading"])

        # Model row has date
        self.assertIn("Model output for 2024-06-26 (demo, 2024 data)", full_multi)

        # 2. Measured (one station)
        spec_one = pbe.build_bulletin_content_spec(
            district_name="Puducherry",
            state_name="Puducherry",
            aqi=65,
            aqi_cat="Satisfactory",
            pred_aqi=None,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=[],
            health_advisories=[],
            tier="Measured (1 station)",
            nearest_station="Jawahar Nagar, Puducherry - PPCC",
            distance_km=2.4,
            pm25_measured=22.0,
            pm10_measured=45.0,
            pm25_count=1,
            pm10_count=1,
        )
        self.assertEqual(spec_one["state_display"], "Puducherry")
        pm_row_one = spec_one["telemetry_rows"][4]
        self.assertEqual(pm_row_one[0], "Measured particulate matter")
        self.assertIn("Measured at Jawahar Nagar, Puducherry - PPCC (2.4 km)", pm_row_one[2])

        # 3. Estimated
        spec_est = pbe.build_bulletin_content_spec(
            district_name="Adilabad",
            state_name="Andhra Pradesh",
            aqi=117,
            aqi_cat="Moderate",
            pred_aqi=None,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=[],
            health_advisories=[],
            tier="Estimated",
            nearest_station="Sneh Nagar, Nanded - MPCB",
            distance_km=85.2,
            pm25_measured=62.0,
            pm10_measured=126.0,
            pm_station_state="Maharashtra",
        )
        self.assertEqual(spec_est["state_display"], "Adilabad, Telangana (Census 2001 boundary: Andhra Pradesh)")
        pm_row_est = spec_est["telemetry_rows"][4]
        self.assertEqual(pm_row_est[0], "Nearest-station particulate matter (not inside this district)")
        self.assertIn("Maharashtra", pm_row_est[2])

    def test_estimated_three_neighbours_grap_once_keep_together_and_note(self):
        from reportlab.platypus import KeepTogether

        neighbours_3 = [
            {"station": "Sneh Nagar, Nanded - MPCB", "distance_km": 85.2, "state": "Maharashtra"},
            {"station": "Kompally Municipal Office, Hyderabad - TSPCB", "distance_km": 175.6, "state": "Telangana"},
            {"station": "MIDC Khutala, Chandrapur - MPCB", "distance_km": 192.4, "state": "Maharashtra"},
        ]
        spec_est = pbe.build_bulletin_content_spec(
            district_name="Adilabad",
            state_name="Andhra Pradesh",
            aqi=117,
            aqi_cat="Moderate",
            pred_aqi=None,
            hcho_val=1.4e-4,
            hcho_risk="Moderate",
            source="CPCB",
            directives=[],
            health_advisories=[],
            tier="Estimated",
            nearest_station="Sneh Nagar, Nanded - MPCB",
            distance_km=85.2,
            pm25_measured=62.0,
            pm10_measured=126.0,
            pm_station_state="Maharashtra",
            neighbour_stations=neighbours_3,
        )
        full_est = _flatten_spec_text(spec_est)
        self.assertIn("3 nearest stations", full_est)
        self.assertNotIn("Stations: 1", full_est)
        self.assertNotIn("Primary station is listed", full_est)
        for nb in neighbours_3:
            self.assertIn(nb["station"], spec_est["stations_section_text"])
            self.assertIn(f"{nb['distance_km']:.1f} km", spec_est["stations_section_text"])
        self.assertIn(
            "AQI and particulate matter come from the saved snapshot. "
            "Wind, temperature and the dispersion index were observed at report time.",
            full_est,
        )
        font_info = pbe.register_pdf_fonts()
        if not font_info["use_ascii_units"]:
            self.assertIn("mol/m\u00b2", full_est)
        else:
            self.assertIn("mol/m2", full_est)

        # Delhi GRAP heading contains 'GRAP' exactly once, and health block uses KeepTogether
        spec_delhi = pbe.build_bulletin_content_spec(
            district_name="Delhi",
            state_name="Delhi",
            aqi=420,
            aqi_cat="Severe",
            pred_aqi=187.0,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=["Ban non-essential construction"],
            health_advisories=[],
            tier="Measured (10 stations)",
            nearest_station="; ".join([f"Del_{i}" for i in range(10)]),
            distance_km=1.5,
            grap_stage="GRAP Stage III (Severe)",
        )
        self.assertEqual(spec_delhi["grap_heading"].count("GRAP"), 1)
        story = pbe.build_bulletin_story(spec_delhi, font_info, aqi=420)
        self.assertTrue(any(isinstance(x, KeepTogether) for x in story))

        # Measured one-station prints real name in Section 4 without 'Primary station is listed'
        spec_one = pbe.build_bulletin_content_spec(
            district_name="Puducherry",
            state_name="Puducherry",
            aqi=65,
            aqi_cat="Satisfactory",
            pred_aqi=None,
            hcho_val=None,
            hcho_risk="No Data",
            source="CPCB",
            directives=[],
            health_advisories=[],
            tier="Measured (1 station)",
            nearest_station="Jawahar Nagar, Puducherry - PPCC",
            distance_km=2.4,
            pm25_measured=22.0,
            pm10_measured=45.0,
        )
        self.assertIn("Jawahar Nagar, Puducherry - PPCC", spec_one["stations_section_text"])
        self.assertNotIn("Primary station is listed", _flatten_spec_text(spec_one))

    def test_single_footer_page_counts_and_farthest_station_100km_note(self):
        import re
        from reportlab.platypus import KeepTogether, Paragraph

        font_info = pbe.register_pdf_fonts()
        neighbours_3 = [
            {"station": "Sneh Nagar, Nanded - MPCB", "distance_km": 85.2, "state": "Maharashtra"},
            {"station": "Kompally Municipal Office, Hyderabad - TSPCB", "distance_km": 175.6, "state": "Telangana"},
            {"station": "MIDC Khutala, Chandrapur - MPCB", "distance_km": 192.4, "state": "Maharashtra"},
        ]

        # 1. Mocked Adilabad PDF (3 neighbours) -> exactly 1 page, story has no closing footer paragraph
        spec_ad = pbe.build_bulletin_content_spec(
            district_name="Adilabad",
            state_name="Andhra Pradesh",
            aqi=117,
            aqi_cat="Moderate",
            pred_aqi=None,
            hcho_val=1.4e-4,
            hcho_risk="Moderate",
            source="CPCB",
            directives=[],
            health_advisories=[],
            tier="Estimated",
            nearest_station="Sneh Nagar, Nanded - MPCB",
            distance_km=85.2,
            reading_time="25-11-2026 14:00:00",
            pm25_measured=62.0,
            pm10_measured=126.0,
            pm_station_state="Maharashtra",
            neighbour_stations=neighbours_3,
        )
        self.assertIn("Farthest station used: 192.4 km", spec_ad["data_source_text"])
        self.assertIn(
            "One or more stations are more than 100 km away; their weight in the IDW value is small.",
            spec_ad["data_source_text"],
        )

        story_ad = pbe.build_bulletin_story(spec_ad, font_info, aqi=117)
        story_texts = [getattr(fl, "text", "") for fl in story_ad if isinstance(fl, Paragraph)]
        self.assertFalse(any(pbe.FOOTER_TEXT in t for t in story_texts))
        self.assertFalse(any("Student research prototype" in t for t in story_texts))

        adilabad_pdf = pbe.generate_district_pdf_bulletin(
            district_name="Adilabad",
            state_name="Andhra Pradesh",
            aqi=117,
            aqi_cat="Moderate",
            pred_aqi=None,
            hcho_val=1.4e-4,
            hcho_risk="Moderate",
            source="CPCB",
            directives=[],
            health_advisories=[],
            tier="Estimated",
            nearest_station="Sneh Nagar, Nanded - MPCB",
            distance_km=85.2,
            reading_time="25-11-2026 14:00:00",
            pm25_measured=62.0,
            pm10_measured=126.0,
            pm_station_state="Maharashtra",
            neighbour_stations=neighbours_3,
        )
        self.assertTrue(adilabad_pdf.startswith(b"%PDF"))
        adilabad_pages = len(re.findall(rb"/Type\s*/Page\b", adilabad_pdf))
        self.assertEqual(adilabad_pages, 1, f"Expected 1 page for Adilabad PDF, got {adilabad_pages}")

        # 2. Mocked Delhi PDF with 28 stations -> at most 2 pages, health block wrapped in KeepTogether, no 100km note
        stations_28 = [f"Delhi_Station_{i:02d} - DPCC" for i in range(1, 29)]
        spec_del = pbe.build_bulletin_content_spec(
            district_name="Delhi",
            state_name="Delhi",
            aqi=350,
            aqi_cat="Very Poor",
            pred_aqi=187.0,
            hcho_val=2.1e-4,
            hcho_risk="High",
            source="CPCB",
            directives=["Halt diesel generator sets", "Intensify water sprinkling"],
            health_advisories=[],
            tier="Measured (28 stations)",
            nearest_station="; ".join(stations_28),
            distance_km=1.8,
            pm25_measured=180.0,
            pm10_measured=220.0,
            pm25_count=26,
            pm10_count=24,
            model_date="2024-06-26",
            stations_used_list=stations_28,
        )
        self.assertNotIn("more than 100 km away", _flatten_spec_text(spec_del))
        self.assertNotIn("Farthest station used", _flatten_spec_text(spec_del))

        story_del = pbe.build_bulletin_story(spec_del, font_info, aqi=350)
        self.assertTrue(any(isinstance(x, KeepTogether) for x in story_del))

        delhi_pdf = pbe.generate_district_pdf_bulletin(
            district_name="Delhi",
            state_name="Delhi",
            aqi=350,
            aqi_cat="Very Poor",
            pred_aqi=187.0,
            hcho_val=2.1e-4,
            hcho_risk="High",
            source="CPCB",
            directives=["Halt diesel generator sets", "Intensify water sprinkling"],
            health_advisories=[],
            tier="Measured (28 stations)",
            nearest_station="; ".join(stations_28),
            distance_km=1.8,
            pm25_measured=180.0,
            pm10_measured=220.0,
            pm25_count=26,
            pm10_count=24,
            model_date="2024-06-26",
            stations_used_list=stations_28,
        )
        self.assertTrue(delhi_pdf.startswith(b"%PDF"))
        delhi_pages = len(re.findall(rb"/Type\s*/Page\b", delhi_pdf))
        self.assertLessEqual(delhi_pages, 2, f"Expected <= 2 pages for Delhi PDF, got {delhi_pages}")
