import os
import sys
import ast
import unittest
import pandas as pd

# Add repository root to python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app import build_forecaster_date_labels


class TestForecasterDemoLabels(unittest.TestCase):
    def test_a_label_builder_gives_right_date_strings_from_small_dataframe(self):
        """
        6(a): The label builder gives the right date strings from a small dataframe.
        Dates have year (YYYY-MM-DD), 7 history days and model output dates.
        """
        # Small dataframe with 7 dates
        dates = pd.date_range("2024-06-24", "2024-06-30")
        df = pd.DataFrame({"Date": dates, "AQI": [100, 110, 120, 130, 140, 150, 160]})

        hist_labels, future_labels = build_forecaster_date_labels(df, forecast_horizon=1)

        expected_hist = [
            "2024-06-24", "2024-06-25", "2024-06-26", "2024-06-27",
            "2024-06-28", "2024-06-29", "2024-06-30"
        ]
        self.assertEqual(hist_labels, expected_hist)
        self.assertEqual(future_labels, ["2024-07-01"])

        # Test with larger dataframe (10 dates) -> extracts tail(7)
        dates_10 = pd.date_range("2024-06-21", "2024-06-30")
        df_10 = pd.DataFrame({"Date": dates_10})
        hist_10, fut_10 = build_forecaster_date_labels(df_10, forecast_horizon=1)
        self.assertEqual(hist_10, expected_hist)
        self.assertEqual(fut_10, ["2024-07-01"])

        # Test multi-horizon
        _, fut_multi = build_forecaster_date_labels(df, forecast_horizon=3)
        self.assertEqual(fut_multi, ["2024-07-01", "2024-07-02", "2024-07-03"])

        # Test with Delhi's actual ending date (2024-06-25)
        dates_delhi = pd.date_range("2024-06-19", "2024-06-25")
        df_delhi = pd.DataFrame({"Date": dates_delhi})
        hist_delhi, fut_delhi = build_forecaster_date_labels(df_delhi, forecast_horizon=1)
        self.assertEqual(hist_delhi[-1], "2024-06-25")
        self.assertEqual(fut_delhi[0], "2024-06-26")

    def test_b_no_forecast_section_string_contains_realtime_or_today(self):
        """
        6(b): No forecast-section string contains 'Realtime' or 'Today ('.
        Also verifies removal of 'Direct Ground CAAQMS Telemetry' and 'AI Predicted Tomorrow'.
        """
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        start_tag = 'elif page == "🤖 AI District Prediction Engine":'
        end_tag = 'elif page == "🏆 Top 50 Ranking":'

        self.assertIn(start_tag, code)
        self.assertIn(end_tag, code)

        start_idx = code.find(start_tag)
        end_idx = code.find(end_tag)
        forecast_section = code[start_idx:end_idx]

        # Requirement 6(b): no forecast-section string contains "Realtime" or "Today ("
        self.assertNotIn("Realtime", forecast_section)
        self.assertNotIn("Today (", forecast_section)

        # Requirement 2: removed labels
        self.assertNotIn("Direct Ground CAAQMS Telemetry", forecast_section)
        self.assertNotIn("AI Predicted Tomorrow", forecast_section)
        self.assertNotIn("D-6", forecast_section)
        self.assertNotIn("Day +1 (AI Forecast)", forecast_section)

        # AST scan of string literals in the forecast section
        # Replace leading elif with if to form a valid standalone statement for ast.parse
        section_stmt = "if" + forecast_section[4:] if forecast_section.startswith("elif") else forecast_section
        parsed_ast = ast.parse(section_stmt)
        for node in ast.walk(parsed_ast):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotIn("Realtime", node.value)
                self.assertNotIn("Today (", node.value)

    def test_c_forecaster_card_shows_no_aqi_shift_value(self):
        """
        6(c): The forecaster card shows no AQI shift value or delta comparison.
        """
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        start_idx = code.find('elif page == "🤖 AI District Prediction Engine":')
        end_idx = code.find('elif page == "🏆 Top 50 Ranking":')
        forecast_section = code[start_idx:end_idx]

        # Verify no "AQI Shift" in the forecast section
        self.assertNotIn("AQI Shift", forecast_section)
        self.assertNotIn("delta_val", forecast_section)

        # Verify metric card replaces AI Predicted Tomorrow with Model output
        self.assertIn('st.metric(f"Model output for {next_date_str} (demo)"', forecast_section)
        self.assertIn('st.metric("Model output (demo)", "No history available", delta=None)', forecast_section)

        # Verify delta is None for model output card
        self.assertIn('delta=None', forecast_section)

    def test_d_forecaster_page_demo_info_box_and_legends(self):
        """
        Verify Demo info box at the top of the forecaster section and chart legends.
        """
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        start_idx = code.find('elif page == "🤖 AI District Prediction Engine":')
        end_idx = code.find('elif page == "🏆 Top 50 Ranking":')
        forecast_section = code[start_idx:end_idx]

        # Info box text check
        self.assertIn("build_forecaster_demo_info_text(last_date_str, model_type)", forecast_section)
        self.assertIn("Demo on historical data (Jan to Jun 2024, last date in dataset:", code)
        self.assertIn("This is not a forecast for today.", code)
        self.assertIn("baseline scored higher", code)

        # Training station matched format
        self.assertIn('Training station: **{station_label}**, data until {last_date_str}', forecast_section)

        # Chart legends
        self.assertIn("Dataset history (CPCB CAAQMS, 2024)", forecast_section)
        self.assertIn("Model output (demo)", forecast_section)

    def test_forecaster_demo_info_text_depends_on_architecture(self):
        import app
        cnn_text = app.build_forecaster_demo_info_text(
            "2024-06-30", "CNN-BiLSTM + Temporal Attention (Deep Model)"
        )
        lstm_text = app.build_forecaster_demo_info_text(
            "2024-06-30", "2-Layer LSTM Baseline"
        )
        self.assertIn("Demo on historical data (Jan to Jun 2024, last date in dataset: 2024-06-30). This is not a forecast for today.", cnn_text)
        self.assertIn("Demo on historical data (Jan to Jun 2024, last date in dataset: 2024-06-30). This is not a forecast for today.", lstm_text)
        self.assertIn("scored higher than this model", cnn_text)
        self.assertNotIn("scored higher than this model", lstm_text)
        self.assertIn("scored only slightly above a simple 'tomorrow = today' baseline", lstm_text)

    def test_e_neural_lab_page_updated_labels(self):
        """
        Requirement 4: Neural Lab page:
        'Today Actual AQI' becomes 'Last day in dataset (<date>)'
        'Tomorrow (AI)' becomes 'Next day (model, <date>)'
        and chart dates show the year (YYYY-MM-DD).
        """
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        start_idx = code.find('elif page == "🧠 Neural Network Lab (CNN-BiLSTM)":')
        end_idx = code.find('elif page == "🚨 Automated Alert Sentinel":')
        neural_section = code[start_idx:end_idx]

        self.assertNotIn("Today Actual AQI", neural_section)
        self.assertNotIn('"Tomorrow (AI)"', neural_section)
        self.assertIn('Last day in dataset ({last_date_str})', neural_section)
        self.assertIn('Next day (model, {next_date_str})', neural_section)
        self.assertIn('city_hist["Date"].dt.strftime("%Y-%m-%d")', neural_section)

    def test_f_district_card_and_rankings_new_labels_exist(self):
        """
        B3m Part 3: Verify new district report card and rankings table labels exist in app.py
        and build_forecaster_date_labels is reused.
        """
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        self.assertIn("Model output for {next_date_k2} (demo)", code)
        self.assertIn("Demo on 2024 data, not a forecast for today", code)
        self.assertIn("No history available", code)
        self.assertIn('"Model output (demo, 2024 data)": pred_val_display', code)
        self.assertIn("build_forecaster_date_labels(city_hist_k2, forecast_horizon=1)", code)

    def test_g_tomorrow_forecast_and_shift_absent_from_app(self):
        """
        B3m Part 3: 'Tomorrow Forecast' and 'Shift:' must not appear anywhere in app.py.
        """
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        self.assertNotIn("Tomorrow Forecast", code)
        self.assertNotIn("Shift:", code)

        parsed_ast = ast.parse(code)
        for node in ast.walk(parsed_ast):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotIn("Tomorrow Forecast", node.value)
                self.assertNotIn("Shift:", node.value)

    def test_h_no_live_minus_model_computed_in_app(self):
        """
        B3m Part 3: No live-minus-model or model-minus-live difference is computed in app.py.
        """
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        self.assertNotIn("diff_pred", code)
        self.assertNotIn("d_pred - d_aqi", code)
        self.assertNotIn("d_aqi - d_pred", code)

        parsed_ast = ast.parse(code)
        for node in ast.walk(parsed_ast):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                left_names = {n.id for n in ast.walk(node.left) if isinstance(n, ast.Name)}
                right_names = {n.id for n in ast.walk(node.right) if isinstance(n, ast.Name)}
                involved = left_names | right_names
                self.assertFalse(
                    ("d_pred" in involved and "d_aqi" in involved)
                    or ("next_day" in involved and "base_aqi" in involved),
                    f"Unexpected live-vs-model subtraction found: {involved}"
                )

    def test_i_neural_lab_forecast_trace_uses_plain_date_x(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()

        start_idx = code.find('elif page == "🧠 Neural Network Lab (CNN-BiLSTM)":')
        end_idx = code.find('elif page == "🚨 Automated Alert Sentinel":')
        neural_section = code[start_idx:end_idx]

        self.assertNotIn('x=[dates_str[-1], f"Next day (model, {next_date_str})"]', neural_section)
        self.assertIn("x=[dates_str[-1], next_date_str]", neural_section)
        self.assertIn("CNN-BiLSTM model output (demo)", neural_section)


if __name__ == "__main__":
    unittest.main()
