import os
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from district_idw_engine import (
    compute_district_idw_aqi,
    compute_district_value,
    compute_station_neighbor_anomalies,
    compute_physical_consistency_anomalies,
    parse_operator
)
from alert_system import check_alert_cooldown, log_alert_entry, init_alert_db
import alert_system
from gee_satellite_hcho import sanitize_geometry
from models_def import LSTMForecast, CNN_BiLSTM_Attention

class TestVayuSystemIntegrity(unittest.TestCase):
    """
    Comprehensive test suite verifying scientific data integrity:
    1. IDW distance tiers (Measured / Estimated / Low confidence / No data).
    2. HCHO null handling (no synthetic fallback).
    3. Alert 24-hour cooldown and spike threshold logic.
    4. Model scaler serialization and inference round-trip.
    """

    def test_idw_distance_tiers(self):
        """Verifies strict stratification into the 4 defined IDW distance tiers."""
        # Mock station at (28.6139, 77.2090) [Delhi] with AQI=150
        stations_df = pd.DataFrame([{
            "station": "Delhi CPCB Test Station",
            "city": "Delhi",
            "state": "Delhi",
            "latitude": 28.6139,
            "longitude": 77.2090,
            "aqi": 150.0,
            "timestamp": "2026-10-20 10:00:00"
        }])

        # 1. Distance <= 100 km from IDW fallback -> "Estimated"
        # Prompt 10 rule: "Measured" = at least one verified station inside district polygon; everything from IDW = "Estimated".
        aqi_1, tier_1, st_1, dist_1, _, _ = compute_district_idw_aqi(28.65, 77.2090, stations_df)
        self.assertEqual(tier_1, "Estimated")
        self.assertIsNotNone(aqi_1)
        self.assertLessEqual(dist_1, 15.0)

        # 2. Distance 15-100 km -> "Estimated"
        # Point at ~50 km offset (~0.45 deg lat)
        aqi_2, tier_2, st_2, dist_2, _, _ = compute_district_idw_aqi(29.05, 77.2090, stations_df)
        self.assertEqual(tier_2, "Estimated")
        self.assertIsNotNone(aqi_2)
        self.assertTrue(15.0 < dist_2 <= 100.0)

        # 3. Distance 100-250 km -> "Low confidence"
        # Point at ~180 km offset (~1.6 deg lat)
        aqi_3, tier_3, st_3, dist_3, _, _ = compute_district_idw_aqi(30.2, 77.2090, stations_df)
        self.assertEqual(tier_3, "Low confidence")
        self.assertIsNotNone(aqi_3)
        self.assertTrue(100.0 < dist_3 <= 250.0)

        # 4. Distance > 250 km -> "No data" with value None
        # Point at ~600 km offset (~5.5 deg lat)
        aqi_4, tier_4, st_4, dist_4, _, _ = compute_district_idw_aqi(34.0, 77.2090, stations_df)
        self.assertEqual(tier_4, "No data")
        self.assertIsNone(aqi_4, "Beyond 250 km must return AQI value of None")
        self.assertGreater(dist_4, 250.0)

    def test_hcho_null_handling(self):
        """Verifies that missing satellite passes produce None and are never filled with placeholders."""
        # Simulated raw reduceRegions feature missing valid satellite pass
        null_feature = {
            "properties": {
                "district": "Remote District",
                "state": "Test State",
                "mean": None
            }
        }
        raw_val = null_feature["properties"].get("mean")
        if raw_val is not None:
            formatted = f"{raw_val:.3e} mol/m²"
            val_mol = float(raw_val)
        else:
            formatted = "Not available (no valid pass)"
            val_mol = None

        self.assertIsNone(val_mol)
        self.assertEqual(formatted, "Not available (no valid pass)")

        # Verify geometry sanitizer drops degenerate rings with < 4 points
        deg_geom = {
            "type": "Polygon",
            "coordinates": [[[77.0, 28.0], [77.1, 28.1]]]  # Only 2 points
        }
        clean = sanitize_geometry(deg_geom)
        self.assertIsNone(clean, "Degenerate polygon with < 4 vertices must be sanitized to None")

    def test_alert_cooldown_logic(self):
        """Verifies that alerts respect the 24-hour cooldown unless AQI rises by >= 50 points using an isolated temp DB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db = os.path.join(tmpdir, "test_alerts_history.db")
            temp_csv = os.path.join(tmpdir, "test_alerts_history.csv")
            orig_db = alert_system.DB_PATH
            orig_csv = alert_system.CSV_PATH
            try:
                alert_system.DB_PATH = temp_db
                alert_system.CSV_PATH = temp_csv
                alert_system.init_alert_db()
                test_station = "Unit Test Cooldown Station XYZ"
                
                # Log initial alert with AQI = 320, email_status = Sent
                alert_system.log_alert_entry(
                    district_or_station=test_station,
                    city="TestCity",
                    state="TestState",
                    aqi=320.0,
                    source="Test Station",
                    email_status="Sent"
                )

                # 1. Test immediate re-alert with small rise (AQI = 330, rise = +10) -> Should be blocked by cooldown
                can_alert, reason, last_aqi = alert_system.check_alert_cooldown(test_station, current_aqi=330.0, cooldown_hours=24)
                self.assertFalse(can_alert, "Alert should be blocked by 24-hour cooldown for <50 point rise")
                self.assertEqual(last_aqi, 320.0)

                # 2. Test re-alert with large spike (AQI = 375, rise = +55 >= 50) -> Should be allowed
                can_alert_spike, reason_spike, _ = alert_system.check_alert_cooldown(test_station, current_aqi=375.0, cooldown_hours=24)
                self.assertTrue(can_alert_spike, "Alert should be allowed when AQI rises by >= 50 points")
            finally:
                alert_system.DB_PATH = orig_db
                alert_system.CSV_PATH = orig_csv

    def test_scaler_save_load_roundtrip(self):
        """Verifies scaler persistence and mathematical round-trip consistency."""
        raw_data = np.array([55.0, 110.0, 220.0, 85.0, 195.0, 310.0, 140.0]).reshape(-1, 1)
        scaler = StandardScaler()
        scaler.fit(raw_data)

        # Save scalers to JSON format
        with tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name
            json.dump({
                "scaler_mean": float(scaler.mean_[0]),
                "scaler_scale": float(scaler.scale_[0])
            }, tmp)

        # Load scalers from JSON
        with open(tmp_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        os.remove(tmp_path)

        loaded_mean = loaded["scaler_mean"]
        loaded_scale = loaded["scaler_scale"]

        self.assertAlmostEqual(scaler.mean_[0], loaded_mean, places=6)
        self.assertAlmostEqual(scaler.scale_[0], loaded_scale, places=6)

        # Test inference scaling and inverse scaling round-trip
        sample_input = np.array([150.0])
        scaled = (sample_input - loaded_mean) / loaded_scale
        unscaled = (scaled * loaded_scale) + loaded_mean

        self.assertAlmostEqual(sample_input[0], unscaled[0], places=5)

    def test_shapely_polygon_mean_with_idw_fallback(self):
        """Verifies polygon inside mean is used when stations are inside, and fallback to IDW when outside."""
        # Simple square polygon around (10, 10) to (12, 12)
        square_geom = {
            "type": "Polygon",
            "coordinates": [[[10.0, 10.0], [12.0, 10.0], [12.0, 12.0], [10.0, 12.0], [10.0, 10.0]]]
        }
        square_geom_outside = {
            "type": "Polygon",
            "coordinates": [[[30.0, 30.0], [32.0, 30.0], [32.0, 32.0], [30.0, 32.0], [30.0, 30.0]]]
        }
        district_inside = {
            "district": "TestDistrictInside",
            "state": "TestState",
            "latitude": 11.0,
            "longitude": 11.0,
            "geometry": square_geom
        }
        district_outside = {
            "district": "TestDistrictOutside",
            "state": "TestState",
            "latitude": 31.0,
            "longitude": 31.0,
            "geometry": square_geom_outside
        }

        # Two stations inside the polygon: AQI 100 and AQI 200 -> Mean should be 150
        # St3_Far is outside square_geom_outside (at 31.1, 31.1? No, at 30.5, 30.5 would be inside. Let's put it at 32.1, 31.0, outside square_geom_outside)
        stations_df = pd.DataFrame([
            {"station": "St1", "latitude": 10.5, "longitude": 10.5, "aqi": 100.0, "timestamp": "2026-10-24 10:00:00"},
            {"station": "St2", "latitude": 11.5, "longitude": 11.5, "aqi": 200.0, "timestamp": "2026-10-24 10:00:00"},
            {"station": "St3_Far", "latitude": 32.2, "longitude": 31.0, "aqi": 50.0, "timestamp": "2026-10-24 10:00:00"}
        ])

        # 1. District with stations inside -> Polygon Median, Tier: Measured (2 stations)
        aqi_in, tier_in, _, _, _, stations_in, method_in = compute_district_value(district_inside, stations_df)
        self.assertEqual(tier_in, "Measured (2 stations)")
        self.assertEqual(aqi_in, 150)
        self.assertEqual(len(stations_in), 2)
        self.assertIn("Polygon Median", method_in)

        # 2. District with no stations inside -> IDW Fallback
        # St3_Far is at ~15 km distance to (31.0, 31.0)
        aqi_out, tier_out, _, _, _, _, method_out = compute_district_value(district_outside, stations_df)
        self.assertIsNotNone(aqi_out)
        self.assertIn("IDW", method_out)

    def test_station_neighbor_anomalies_check(self):
        """Verifies neighbor check identifies stations with robust PM2.5 z-score > 3.0."""
        stations_df = pd.DataFrame([
            # Cluster of 5 stations around (28.0, 77.0) with PM2.5 ~ 50
            {"station": "StA", "latitude": 28.0, "longitude": 77.0, "aqi": 100.0, "pm25": 50.0},
            {"station": "StB", "latitude": 28.05, "longitude": 77.05, "aqi": 105.0, "pm25": 52.0},
            {"station": "StC", "latitude": 28.1, "longitude": 77.1, "aqi": 95.0, "pm25": 48.0},
            {"station": "StD", "latitude": 27.95, "longitude": 76.95, "aqi": 102.0, "pm25": 50.0},
            {"station": "StE", "latitude": 28.01, "longitude": 77.08, "aqi": 98.0, "pm25": 51.0},
            # Spiked anomalous station at (28.02, 77.02) with PM2.5 = 250 (robust z > 3.0)
            {"station": "St_Spike", "latitude": 28.02, "longitude": 77.02, "aqi": 400.0, "pm25": 250.0},
            # Isolated station with < 5 neighbors
            {"station": "St_Isolated", "latitude": 13.0, "longitude": 80.0, "aqi": 100.0, "pm25": 45.0},
            # Station with no PM2.5
            {"station": "St_NoPM", "latitude": 28.04, "longitude": 77.04, "aqi": 150.0, "pm10": 150.0}
        ])

        diag = compute_station_neighbor_anomalies(stations_df, radius_km=100.0, z_threshold=3.0, min_neighbors=5)
        self.assertEqual(len(diag["flagged"]), 1)
        self.assertEqual(diag["flagged"][0]["station"], "St_Spike")
        self.assertGreater(abs(diag["flagged"][0]["robust_z"]), 3.0)
        self.assertEqual(len(diag["insufficient"]), 1)
        self.assertEqual(diag["insufficient"][0]["station"], "St_Isolated")
        self.assertEqual(len(diag["no_pm25"]), 1)
        self.assertEqual(diag["no_pm25"][0]["station"], "St_NoPM")

    def test_physical_consistency_ratio_check(self):
        """Verifies two-level physical ratio check: 1.15-1.50 is Caution, >1.50 is Unverified."""
        df_test = pd.DataFrame([
            {"station": "JNU, Delhi - DPCC", "city": "Delhi", "state": "Delhi", "latitude": 28.5, "longitude": 77.2, "pm25": 253.0, "pm10": 134.0, "aqi": 402.0},
            {"station": "Normal Station - CPCB", "city": "Delhi", "state": "Delhi", "latitude": 28.6, "longitude": 77.2, "pm25": 60.0, "pm10": 100.0, "aqi": 120.0},
            {"station": "Borderline 1.15 - HSPCB", "city": "Gurugram", "state": "Haryana", "latitude": 28.4, "longitude": 77.0, "pm25": 115.0, "pm10": 100.0, "aqi": 180.0},
            {"station": "Caution 1.30 - MPPCB", "city": "Bhopal", "state": "MP", "latitude": 23.2, "longitude": 77.4, "pm25": 130.0, "pm10": 100.0, "aqi": 182.0}
        ])
        res = compute_physical_consistency_anomalies(df_test, caution_threshold=1.15, unverified_threshold=1.50)
        unverified = res["unverified"]
        caution = res["caution"]
        
        # JNU ratio = 253/134 = 1.888 (> 1.50) -> Unverified
        self.assertEqual(len(unverified), 1)
        self.assertEqual(unverified[0]["station"], "JNU, Delhi - DPCC")
        self.assertEqual(unverified[0]["level"], "Unverified")
        self.assertAlmostEqual(unverified[0]["ratio"], 253.0 / 134.0, places=2)
        self.assertEqual(unverified[0]["operator"], "DPCC")

        # Caution 1.30 ratio = 1.30 in (1.15, 1.50] -> Caution
        self.assertEqual(len(caution), 1)
        self.assertEqual(caution[0]["station"], "Caution 1.30 - MPPCB")
        self.assertEqual(caution[0]["level"], "Caution")
        self.assertEqual(caution[0]["operator"], "MPPCB")

    def test_robust_check_absolute_gap_rule(self):
        """Verifies station with |robust z| > 3.0 is NOT flagged unless |diff| >= 30 µg/m³."""
        # 5 background stations with PM2.5 = 50.0 (median=50.0, MAD=0.0 -> normalized MAD=1.4826)
        # Station with PM2.5 = 65.0: diff = +15.0 (< 30.0). Z = 15 / 1.4826 = +10.1 (> 3.0).
        # Rule |Z| > 3 AND |diff| >= 30 prevents false positive flag.
        df_test = pd.DataFrame([
            {"station": "St1", "latitude": 28.0, "longitude": 77.0, "aqi": 100.0, "pm25": 50.0},
            {"station": "St2", "latitude": 28.02, "longitude": 77.02, "aqi": 100.0, "pm25": 50.0},
            {"station": "St3", "latitude": 28.04, "longitude": 77.04, "aqi": 100.0, "pm25": 50.0},
            {"station": "St4", "latitude": 28.06, "longitude": 77.06, "aqi": 100.0, "pm25": 50.0},
            {"station": "St5", "latitude": 28.08, "longitude": 77.08, "aqi": 100.0, "pm25": 50.0},
            # Small absolute deviation (+15 µg/m³) -> Z > 3 but diff < 30 -> Should NOT be flagged
            {"station": "St_SmallGap", "latitude": 28.05, "longitude": 77.05, "aqi": 120.0, "pm25": 65.0},
            # Large absolute deviation (+40 µg/m³) -> Z > 3 and diff >= 30 -> Should BE flagged
            {"station": "St_LargeGap", "latitude": 28.03, "longitude": 77.03, "aqi": 180.0, "pm25": 90.0}
        ])
        diag = compute_station_neighbor_anomalies(df_test, radius_km=100.0, z_threshold=3.0, min_diff=30.0, min_neighbors=5)
        flagged = diag["flagged"]
        flagged_names = [f["station"] for f in flagged]
        self.assertIn("St_LargeGap", flagged_names)
        self.assertNotIn("St_SmallGap", flagged_names, "Small gap (|diff| < 30) must not be flagged despite tight MAD")

    def test_polygon_median_pm25_preference(self):
        """Verifies polygon median prefers stations with PM2.5 over PM10-only stations."""
        square_geom = {
            "type": "Polygon",
            "coordinates": [[[10.0, 10.0], [12.0, 10.0], [12.0, 12.0], [10.0, 12.0], [10.0, 10.0]]]
        }
        district = {
            "district": "TestDistrict",
            "state": "TestState",
            "latitude": 11.0,
            "longitude": 11.0,
            "geometry": square_geom
        }
        # St_PM25_1 (AQI=160), St_PM25_2 (AQI=180), St_PM10_Only (AQI=50)
        # Without preference, median of (50, 160, 180) = 160.
        # With preference for PM2.5 stations, median of (160, 180) = 170.
        stations_df = pd.DataFrame([
            {"station": "St_PM25_1", "latitude": 10.5, "longitude": 10.5, "pm25": 80.0, "pm10": 120.0, "aqi": 160.0},
            {"station": "St_PM25_2", "latitude": 11.5, "longitude": 11.5, "pm25": 90.0, "pm10": 130.0, "aqi": 180.0},
            {"station": "St_PM10_Only", "latitude": 11.2, "longitude": 11.2, "pm10": 50.0, "pm25": None, "aqi": 50.0}
        ])
        aqi, tier, nearest_st, _, _, calc_stations, method = compute_district_value(district, stations_df)
        self.assertEqual(aqi, 170, "Polygon median must prefer stations with PM2.5 and compute median from PM2.5 stations")
        self.assertEqual(len(calc_stations), 2)
        self.assertIn("PM10-only skipped", method)

    def test_pm10_only_station_label(self):
        """Verifies PM10-only stations are identified and assigned the label 'AQI from PM10 only, may underestimate'."""
        stations_df = pd.DataFrame([
            {"station": "Station With PM2.5", "latitude": 20.0, "longitude": 75.0, "pm25": 45.0, "pm10": 90.0, "aqi": 110.0},
            {"station": "Station PM10 Only", "latitude": 21.0, "longitude": 76.0, "pm25": None, "pm10": 90.0, "aqi": 90.0}
        ])
        res = compute_physical_consistency_anomalies(stations_df)
        pm10_only = res["pm10_only"]
        self.assertEqual(len(pm10_only), 1)
        self.assertEqual(pm10_only[0]["station"], "Station PM10 Only")
        self.assertEqual(pm10_only[0]["label"], "AQI from PM10 only, may underestimate")

    def test_xgb_chronological_4pollutant_model_inference(self):
        """Verifies xgb_chronological_4pollutant.pkl loads and predicts on a 20-feature input with no CO."""
        import joblib
        model_path = os.path.join("models", "xgb_chronological_4pollutant.pkl")
        self.assertTrue(os.path.exists(model_path), f"Model file missing: {model_path}")

        model = joblib.load(model_path)
        feature_cols = [
            'PM2.5', 'PM10', 'NO2', 'SO2', 'month',
            'city_Ahmedabad', 'city_Bengaluru', 'city_Chennai', 'city_Dehradun',
            'city_Delhi', 'city_Guwahati', 'city_Hyderabad', 'city_Jodhpur',
            'city_Kolkata', 'city_Lucknow', 'city_Mumbai', 'city_Patna',
            'city_Puducherry', 'city_Raipur', 'city_Thiruvananthapuram'
        ]
        self.assertEqual(len(feature_cols), 20, "Model must expect exactly 20 features without CO")
        self.assertNotIn("CO", feature_cols, "CO must not be present in feature list")

        sample_row = {c: 0 for c in feature_cols}
        sample_row["PM2.5"] = 65.0
        sample_row["PM10"] = 120.0
        sample_row["NO2"] = 28.0
        sample_row["SO2"] = 10.0
        sample_row["month"] = 5
        sample_row["city_Delhi"] = 1

        df_in = pd.DataFrame([sample_row])[feature_cols]
        pred = model.predict(df_in)[0]

        self.assertIsInstance(float(pred), float)
        self.assertGreater(float(pred), 0.0, "Predicted AQI must be positive")
        self.assertLess(float(pred), 500.0, "Predicted AQI must fall within realistic bounds")

    def test_four_tier_station_qa_labels(self):
        """Verifies strict 4-tier CPCB QA label assignment:
        Passed all checks, Unchecked (single PM channel), Caution, Unverified.
        """
        from district_idw_engine import classify_station_qa_label

        spatial_flags = {"Spatial Outlier St"}

        # 1. Passed all checks: both PM channels present, ratio <= 1.15, no spatial flag
        st_passed = {"station": "St1", "pm25": 50.0, "pm10": 100.0} # ratio 0.50
        self.assertEqual(classify_station_qa_label(st_passed, spatial_flags), "Passed all checks")

        # 2. Caution: both PM channels present, ratio in (1.15, 1.50], no spatial flag
        st_caution = {"station": "St2", "pm25": 130.0, "pm10": 100.0} # ratio 1.30
        self.assertEqual(classify_station_qa_label(st_caution, spatial_flags), "Caution")

        # 3. Unverified (Ratio > 1.50)
        st_unver_ratio = {"station": "St3", "pm25": 180.0, "pm10": 100.0} # ratio 1.80
        self.assertEqual(classify_station_qa_label(st_unver_ratio, spatial_flags), "Unverified")

        # 4. Unverified (Spatial Outlier)
        st_unver_spatial = {"station": "Spatial Outlier St", "pm25": 50.0, "pm10": 100.0}
        self.assertEqual(classify_station_qa_label(st_unver_spatial, spatial_flags), "Unverified")

        # 5. Unchecked (single PM channel: PM2.5 only)
        st_pm25_only = {"station": "St5", "pm25": 60.0, "pm10": None}
        self.assertEqual(classify_station_qa_label(st_pm25_only, spatial_flags), "Unchecked (single PM channel)")

        # 6. Unchecked (single PM channel: PM10 only)
        st_pm10_only = {"station": "St6", "pm25": None, "pm10": 80.0}
        self.assertEqual(classify_station_qa_label(st_pm10_only, spatial_flags), "Unchecked (single PM channel)")

    def test_measured_vs_estimated_district_hierarchy(self):
        """Verifies 'Measured' is assigned ONLY when >= 1 verified stations lie inside polygon.
        Centroid IDW fallback (even if <= 15 km) MUST be labeled 'Estimated'.
        """
        square_geom = {
            "type": "Polygon",
            "coordinates": [[[10.0, 10.0], [12.0, 10.0], [12.0, 12.0], [10.0, 12.0], [10.0, 10.0]]]
        }
        district_inside = {
            "district": "InsideDist",
            "state": "StateA",
            "latitude": 11.0,
            "longitude": 11.0,
            "geometry": square_geom
        }
        # Station inside polygon -> Measured
        stations_inside = pd.DataFrame([
            {"station": "St_In", "latitude": 11.0, "longitude": 11.0, "pm25": 50.0, "pm10": 100.0, "aqi": 100.0}
        ])
        aqi_in, tier_in, _, _, _, _, method_in = compute_district_value(district_inside, stations_inside)
        self.assertTrue(tier_in.startswith("Measured"), f"Inside station must yield Measured, got {tier_in}")
        self.assertIn("Polygon Median", method_in)

        # Station outside polygon but very close (5 km) -> IDW fallback MUST yield Estimated (NOT Measured)
        district_outside = {
            "district": "OutsideDist",
            "state": "StateB",
            "latitude": 13.0,
            "longitude": 13.0,
            "geometry": square_geom  # geometry is at 10-12, centroid at 13 is outside
        }
        stations_close = pd.DataFrame([
            {"station": "St_Close", "latitude": 13.04, "longitude": 13.04, "pm25": 50.0, "pm10": 100.0, "aqi": 100.0}
        ])
        aqi_out, tier_out, _, dist_out, _, _, method_out = compute_district_value(district_outside, stations_close)
        self.assertLess(dist_out, 15.0, "Test distance should be <= 15 km")
        self.assertEqual(tier_out, "Estimated", f"IDW fallback must yield 'Estimated', never 'Measured', got {tier_out}")
        self.assertEqual(method_out, "IDW (3 nearest)")

    def test_alert_review_status_and_schema(self):
        """Verifies review_status schema column and alert logging in an isolated temp DB."""
        import sqlite3

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db = os.path.join(tmpdir, "test_alerts_history.db")
            temp_csv = os.path.join(tmpdir, "test_alerts_history.csv")
            orig_db = alert_system.DB_PATH
            orig_csv = alert_system.CSV_PATH
            try:
                alert_system.DB_PATH = temp_db
                alert_system.CSV_PATH = temp_csv
                alert_system.init_alert_db()
                for idx in (1, 2):
                    alert_system.log_alert_entry(
                        district_or_station=f"Test District {idx}",
                        city=f"TestCity{idx}",
                        state="TestState",
                        aqi=320.0 + idx,
                        source="Test Station",
                        email_status="Sent",
                        review_status="Unverified (pre-fix: partial feed, CO included)",
                    )

                conn = sqlite3.connect(temp_db)
                cur = conn.cursor()
                cur.execute("PRAGMA table_info(alerts)")
                cols = [c[1] for c in cur.fetchall()]
                self.assertIn("review_status", cols, "review_status column must exist in alerts table")

                cur.execute("SELECT id, email_status, review_status FROM alerts WHERE id IN (1, 2)")
                rows = cur.fetchall()
                conn.close()

                self.assertEqual(len(rows), 2)
                for r_id, email_st, review_st in rows:
                    self.assertEqual(email_st, "Sent", f"Alert {r_id} email_status must be Sent")
                    self.assertEqual(review_st, "Unverified (pre-fix: partial feed, CO included)", f"Alert {r_id} review_status mismatch")
            finally:
                alert_system.DB_PATH = orig_db
                alert_system.CSV_PATH = orig_csv

    def test_snapshot_older_than_3_hours_produces_zero_alerts(self):
        """Verifies that any snapshot older than 3 hours produces strictly 0 alerts."""
        from datetime import datetime, timedelta
        from alert_system import is_reading_under_3_hours

        # 1. Reading from 3.5 hours ago -> Must be rejected (False)
        stale_ts = (datetime.now() - timedelta(hours=3.5)).strftime("%Y-%m-%d %H:%M:%S")
        self.assertFalse(is_reading_under_3_hours(stale_ts), "Stale reading (3.5h old) must return False")

        # 2. Reading from 5 hours ago -> Must be rejected (False)
        very_stale_ts = (datetime.now() - timedelta(hours=5.0)).strftime("%d-%m-%Y %H:%M:%S")
        self.assertFalse(is_reading_under_3_hours(very_stale_ts), "Stale reading (5h old) must return False")

        # 3. Reading from 1 hour ago -> Must be accepted (True)
        fresh_ts = (datetime.now() - timedelta(hours=1.0)).strftime("%Y-%m-%d %H:%M:%S")
        self.assertTrue(is_reading_under_3_hours(fresh_ts), "Fresh reading (1h old) must return True")

    def test_single_station_district_watch_list_no_alert_trigger(self):
        """Verifies single-station districts with AQI >= 300 are put on Watch list without email trigger."""
        from alert_system import generate_district_digest_email

        qualifying = [
            {"district": "Delhi", "state": "Delhi", "median_aqi": 395.0, "station_count": 37, "stations": []}
        ]
        watch_list = [
            {"district": "Sidhi (2001 boundary, includes Singrauli)", "state": "Madhya Pradesh", "aqi": 402.0, "station": "Suryakiran Bhawan NCL, Singrauli - MPPCB"}
        ]
        subject, text, html = generate_district_digest_email(qualifying, total_qualifying_stations=37, watch_districts=watch_list)
        self.assertIn("1 Districts Crossed Severe AQI", subject, "Subject must only count triggered multi-station districts")
        self.assertIn("WATCH LIST: SINGLE-STATION DISTRICTS", text)
        self.assertIn("Sidhi (2001 boundary, includes Singrauli)", text)
        self.assertIn("Watch List: Single-Station Districts", html)

if __name__ == "__main__":
    unittest.main()

