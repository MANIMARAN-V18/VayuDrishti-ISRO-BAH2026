import pathlib
import unittest


class TestWatchlistShared(unittest.TestCase):
    def test_top50_page_uses_evaluate_alert_candidates_not_tier_filter(self):
        code = pathlib.Path("app.py").read_text(encoding="utf-8")

        start_marker = "# PAGE 3 — TOP 50 POLLUTED DISTRICTS"
        end_marker = "# PAGE 4"
        self.assertIn(start_marker, code)
        self.assertIn(end_marker, code)

        page3 = code.split(start_marker, 1)[1].split(end_marker, 1)[0]
        self.assertIn("evaluate_alert_candidates(", page3)

        watch_marker = "# Watch Section for single-station districts above 300"
        self.assertIn(watch_marker, page3)
        watch_section = page3.split(watch_marker, 1)[1].split("col_sort1, col_sort2", 1)[0]
        self.assertNotIn('Measured (1 station)', watch_section)


if __name__ == "__main__":
    unittest.main()
