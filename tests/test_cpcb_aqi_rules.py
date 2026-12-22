import unittest
import numpy as np
from cpcb_live_api import calculate_cpcb_subindex_aqi

class TestCPCBAQIRules(unittest.TestCase):
    """
    Test suite for CPCB National Air Quality Index (NAQI) calculation rules.
    Expects 8 passing tests.
    """

    def test_rule1_minimum_three_pollutants_required(self):
        """Rule 1: AQI must return None if fewer than 3 pollutants are provided."""
        # Only 2 pollutants (even though PM2.5 is present)
        aqi_two = calculate_cpcb_subindex_aqi(pm25=45.0, no2=40.0)
        self.assertIsNone(aqi_two, "AQI should be None when only 2 pollutants are available")

        # Only 1 pollutant
        aqi_one = calculate_cpcb_subindex_aqi(pm25=45.0)
        self.assertIsNone(aqi_one, "AQI should be None when only 1 pollutant is available")

    def test_rule2_mandatory_pm_pollutant_required(self):
        """Rule 2: Out of 3+ pollutants, at least one MUST be PM2.5 or PM10."""
        # 3 pollutants (NO2, SO2, CO) but neither PM2.5 nor PM10
        aqi_no_pm = calculate_cpcb_subindex_aqi(no2=50.0, so2=40.0, co=1.5)
        self.assertIsNone(aqi_no_pm, "AQI should be None if neither PM2.5 nor PM10 is present")

        # 4 pollutants without PM
        aqi_no_pm4 = calculate_cpcb_subindex_aqi(no2=50.0, so2=40.0, co=1.5, nh3=100.0)
        self.assertIsNone(aqi_no_pm4, "AQI should be None if neither PM2.5 nor PM10 is present")

    def test_rule3_valid_aqi_with_pm25(self):
        """Rule 3: Valid calculation when PM2.5 + at least 2 other pollutants are present."""
        # PM2.5 = 45 -> sub-index = 50 + (45-30)*(50/30) = 75
        # NO2 = 30 -> sub-index = 30*(50/40) = 37.5
        # SO2 = 30 -> sub-index = 30*(50/40) = 37.5
        # Max sub-index should be 75
        aqi = calculate_cpcb_subindex_aqi(pm25=45.0, no2=30.0, so2=30.0)
        self.assertIsNotNone(aqi)
        self.assertEqual(aqi, 75)

    def test_rule4_valid_aqi_with_pm10(self):
        """Rule 4: Valid calculation when PM10 + at least 2 other pollutants are present."""
        # PM10 = 175 -> sub-index = 100 + (175-100)*(100/150) = 150
        # NO2 = 40 -> sub-index = 50
        # SO2 = 30 -> sub-index = 37.5
        # Max sub-index should be 150
        aqi = calculate_cpcb_subindex_aqi(pm10=175.0, no2=40.0, so2=30.0)
        self.assertIsNotNone(aqi)
        self.assertEqual(aqi, 150)

    def test_rule5_both_pm_pollutants_present(self):
        """Rule 5: Overall AQI is the maximum of all valid pollutant sub-indices."""
        # PM2.5 = 90 -> sub-index = 200
        # PM10 = 80 -> sub-index = 80
        # NO2 = 30 -> sub-index = 37.5
        # Max sub-index should be 200
        aqi = calculate_cpcb_subindex_aqi(pm25=90.0, pm10=80.0, no2=30.0)
        self.assertIsNotNone(aqi)
        self.assertEqual(aqi, 200)

    def test_rule6_breakpoint_interpolation_accuracy(self):
        """Rule 6: Verify exact sub-index math at known CPCB breakpoints."""
        # At PM2.5 = 30, sub-index is exactly 50
        # At PM2.5 = 60, sub-index is exactly 100
        # At PM10 = 50, sub-index is exactly 50
        # At PM10 = 100, sub-index is exactly 100
        aqi_bp1 = calculate_cpcb_subindex_aqi(pm25=30.0, no2=40.0, so2=40.0)
        self.assertEqual(aqi_bp1, 50)

        aqi_bp2 = calculate_cpcb_subindex_aqi(pm25=60.0, no2=40.0, so2=40.0)
        self.assertEqual(aqi_bp2, 100)

        aqi_bp3 = calculate_cpcb_subindex_aqi(pm10=50.0, no2=40.0, so2=40.0)
        self.assertEqual(aqi_bp3, 50)

        aqi_bp4 = calculate_cpcb_subindex_aqi(pm10=100.0, no2=40.0, so2=40.0)
        self.assertEqual(aqi_bp4, 100)

    def test_rule7_suspect_sensor_value_handling(self):
        """Rule 7: Reject concentrations above top CPCB ceiling or negative as suspect."""
        # Negative concentration is suspect
        aqi_neg = calculate_cpcb_subindex_aqi(pm25=-10.0, no2=40.0, so2=40.0)
        self.assertIsNone(aqi_neg, "Negative PM2.5 must be rejected, leaving insufficient pollutants")

        # Exceeding PM2.5 ceiling (>500) treated as suspect sensor reading
        aqi_exceed = calculate_cpcb_subindex_aqi(pm25=1200.0, no2=40.0, so2=40.0)
        self.assertIsNone(aqi_exceed, "PM2.5 above ceiling must be rejected as suspect, leaving no PM")

    def test_rule8_empty_or_all_nan_inputs_return_none(self):
        """Rule 8: None or NaN inputs must return None, never a placeholder default."""
        self.assertIsNone(calculate_cpcb_subindex_aqi())
        self.assertIsNone(calculate_cpcb_subindex_aqi(pm25=None, pm10=None, no2=None))
        self.assertIsNone(calculate_cpcb_subindex_aqi(pm25=np.nan, pm10=np.nan, no2=np.nan))

    def test_rule9_co_excluded_unit_invariance(self):
        """Rule 9: CO excluded from live calculation (unit unverified in data.gov.in feed).
        A station with CO = 133 and CO = 40 must give the same AQI as the same station without CO."""
        # Baseline with PM2.5=74.0, NO2=17.0, SO2=13.0 -> Subindex PM2.5 = 146.7 -> AQI = 147
        aqi_no_co = calculate_cpcb_subindex_aqi(pm25=74.0, no2=17.0, so2=13.0)
        aqi_co_40 = calculate_cpcb_subindex_aqi(pm25=74.0, no2=17.0, so2=13.0, co=40.0)
        aqi_co_133 = calculate_cpcb_subindex_aqi(pm25=74.0, no2=17.0, so2=13.0, co=133.0)

        self.assertIsNotNone(aqi_no_co)
        self.assertEqual(aqi_co_40, aqi_no_co, "CO = 40.0 must yield identical AQI as without CO")
        self.assertEqual(aqi_co_133, aqi_no_co, "CO = 133.0 must yield identical AQI as without CO")
        self.assertEqual(aqi_no_co, 147)

if __name__ == "__main__":
    unittest.main()

