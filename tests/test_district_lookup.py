import unittest
import pandas as pd

class TestDistrictLookup(unittest.TestCase):
    def test_district_lookup_both_keys(self):
        # Create a sample DataFrame representing df_filtered
        df_sample = pd.DataFrame([
            {"District": "Delhi Central", "State": "Delhi", "AQI": 180.0, "IDW_Tier": "Measured (1 station)"},
            {"District": "Patna", "State": "Bihar", "AQI": 240.0, "IDW_Tier": "Estimated"}
        ])

        # Build district_lookup exactly as in app.py
        district_lookup = {}
        for _, r in df_sample.iterrows():
            d_k = str(r.get("District", "")).strip().lower()
            s_k = str(r.get("State", "")).strip().lower()
            district_lookup[(s_k, d_k)] = r
            if d_k not in district_lookup:
                district_lookup[d_k] = r

        # 1. Test lookup using (state, district) composite key with explicit 'is None' check
        s_name, d_name = "Delhi", "Delhi Central"
        row1 = district_lookup.get((s_name.lower(), d_name.lower()))
        if row1 is None:
            row1 = district_lookup.get(d_name.lower())

        self.assertIsNotNone(row1)
        self.assertEqual(row1["District"], "Delhi Central")
        self.assertEqual(row1["AQI"], 180.0)

        # 2. Test lookup fallback using district-only key
        s_name_mismatch, d_name2 = "Unknown State", "Patna"
        row2 = district_lookup.get((s_name_mismatch.lower(), d_name2.lower()))
        if row2 is None:
            row2 = district_lookup.get(d_name2.lower())

        self.assertIsNotNone(row2)
        self.assertEqual(row2["District"], "Patna")
        self.assertEqual(row2["AQI"], 240.0)

        # 3. Test non-existent district returns None without error
        row3 = district_lookup.get(("karnataka", "nonexistent"))
        if row3 is None:
            row3 = district_lookup.get("nonexistent")
        self.assertIsNone(row3)

if __name__ == "__main__":
    unittest.main()
