import os
import sys
import pickle
import copy
from datetime import datetime
import unittest
import pandas as pd

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cpcb_live_api
from cpcb_live_api import load_saved_cpcb_snapshot, TimestampStr


class TestSnapshotPickle(unittest.TestCase):
    def test_load_saved_cpcb_snapshot_returns_plain_tuple_and_pickles(self):
        """
        Test 3(a): load_saved_cpcb_snapshot returns a plain tuple (df, status, msg).
        pickle.loads(pickle.dumps(result)) works and unpacks into 3 values.
        """
        result = load_saved_cpcb_snapshot()
        self.assertIs(type(result), tuple, "Snapshot result must be a plain tuple, not a subclass.")
        self.assertEqual(len(result), 3, "Snapshot result must contain exactly 3 elements (df, status, msg).")

        # Pickle round trip
        pickled = pickle.dumps(result)
        unpickled = pickle.loads(pickled)

        self.assertIs(type(unpickled), tuple)
        df, status, msg = unpickled
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIsInstance(status, str)
        self.assertIsInstance(msg, str)

    def test_df_attrs_survive_pickle_round_trip(self):
        """
        Test 3(b): df.attrs (newest_reading, age_hours, status) survive a pickle round trip.
        """
        dt = datetime(2026, 10, 24, 16, 0, 0)
        ts = TimestampStr("2026-10-24 16:00:00", dt)

        df = pd.DataFrame([
            {"station": "Delhi_Station_1", "city": "Delhi", "state": "Delhi", "aqi": 210.0},
            {"station": "Delhi_Station_2", "city": "Delhi", "state": "Delhi", "aqi": 185.0},
        ])
        df.attrs["newest_reading"] = ts
        df.attrs["age_hours"] = 744.0
        df.attrs["status"] = "OLD"
        df.attrs["records_fetched"] = 100
        df.attrs["total_records"] = 100
        df.attrs["is_cached"] = True

        result = (df, "OLD", "Saved snapshot (OLD): latest reading 2026-10-24 16:00:00 (31 days old).")

        pickled = pickle.dumps(result)
        unpickled = pickle.loads(pickled)

        self.assertIs(type(unpickled), tuple)
        df_out, status_out, msg_out = unpickled

        # Verify unpacking into 3 values
        self.assertEqual(status_out, "OLD")
        self.assertEqual(msg_out, result[2])

        # Verify df.attrs survived round trip
        self.assertIn("newest_reading", df_out.attrs)
        self.assertIn("age_hours", df_out.attrs)
        self.assertIn("status", df_out.attrs)

        self.assertEqual(str(df_out.attrs["newest_reading"]), "2026-10-24 16:00:00")
        self.assertEqual(getattr(df_out.attrs["newest_reading"], "dt", None), dt)
        self.assertEqual(df_out.attrs["age_hours"], 744.0)
        self.assertEqual(df_out.attrs["status"], "OLD")
        self.assertEqual(df_out.attrs["records_fetched"], 100)
        self.assertEqual(df_out.attrs["total_records"], 100)
        self.assertTrue(df_out.attrs["is_cached"])

    def test_copy_deepcopy_works(self):
        """
        Test 3(c): copy.deepcopy works on the snapshot tuple and preserves df.attrs.
        """
        dt = datetime(2026, 11, 26, 10, 0, 0)
        ts = TimestampStr("2026-11-26 10:00:00", dt)

        df = pd.DataFrame([{"station": "Test_Station", "aqi": 85.0}])
        df.attrs["newest_reading"] = ts
        df.attrs["age_hours"] = 1.5
        df.attrs["status"] = "FRESH"

        result = (df, "FRESH", "Saved snapshot (FRESH)")

        cp = copy.deepcopy(result)
        self.assertIs(type(cp), tuple)
        df_cp, status_cp, msg_cp = cp

        self.assertEqual(status_cp, "FRESH")
        self.assertEqual(df_cp.attrs["status"], "FRESH")
        self.assertEqual(df_cp.attrs["age_hours"], 1.5)
        self.assertEqual(str(df_cp.attrs["newest_reading"]), "2026-11-26 10:00:00")

    def test_snapshot_result_class_removed(self):
        """
        Verify that SnapshotResult is removed from cpcb_live_api and plain tuples are used.
        """
        self.assertFalse(
            hasattr(cpcb_live_api, "SnapshotResult"),
            "SnapshotResult class should be removed since load_saved_cpcb_snapshot returns plain tuples."
        )


if __name__ == "__main__":
    unittest.main()
