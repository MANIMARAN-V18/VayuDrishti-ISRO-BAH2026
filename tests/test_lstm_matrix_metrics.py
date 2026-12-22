import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import torch

import app

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = REPO_ROOT / "models" / "lstm_reproducible_metrics.json"
WEIGHTS_PATH = REPO_ROOT / "models" / "lstm_reproducible.pth"
APP_PATH = REPO_ROOT / "app.py"


class TestLstmMatrixMetrics(unittest.TestCase):
    def test_matrix_numbers_match_reproducible_metrics_json(self):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
        summary = payload["five_seed_summary"]

        expected_r2 = f"{summary['r2_mean']:.4f} ± {summary['r2_std']:.4f} (mean of 5 seeds)"
        expected_rmse = f"{summary['rmse_mean']:.2f} ± {summary['rmse_std']:.2f} (mean of 5 seeds)"

        r2_str, rmse_str = app.load_lstm_reproducible_matrix_strings(str(METRICS_PATH))
        self.assertEqual(r2_str, expected_r2)
        self.assertEqual(rmse_str, expected_rmse)

        app_src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("load_lstm_reproducible_matrix_strings()", app_src)
        self.assertNotIn("earlier run (not reproducible)", app_src)

    def test_loaded_scaler_values_match_reproducible_metrics_json(self):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)

        model, mean_val, scale_val, errors = app.load_reproducible_lstm(
            str(WEIGHTS_PATH), str(METRICS_PATH)
        )
        self.assertEqual(errors, [])
        self.assertIsNotNone(model)
        self.assertEqual(mean_val, float(payload["scaler_mean"]))
        self.assertEqual(scale_val, float(payload["scaler_scale"]))
        self.assertEqual(app.lstm_scaler_mean, float(payload["scaler_mean"]))
        self.assertEqual(app.lstm_scaler_scale, float(payload["scaler_scale"]))

    def test_loaded_model_accepts_1_7_1_tensor_and_returns_finite_number(self):
        model, mean_val, scale_val, errors = app.load_reproducible_lstm(
            str(WEIGHTS_PATH), str(METRICS_PATH)
        )
        self.assertEqual(errors, [])
        self.assertIsNotNone(model)

        x_t = torch.zeros((1, 7, 1), dtype=torch.float32)
        with torch.no_grad():
            out = model(x_t)
        self.assertEqual(out.numel(), 1)
        val = float(out.item())
        self.assertTrue(math.isfinite(val))
        unscaled = val * scale_val + mean_val
        self.assertTrue(math.isfinite(unscaled))

    def test_wrong_path_returns_none_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_weights = os.path.join(tmpdir, "does_not_exist.pth")
            bad_metrics = os.path.join(tmpdir, "does_not_exist.json")
            model, mean_val, scale_val, errors = app.load_reproducible_lstm(
                bad_weights, bad_metrics
            )
            self.assertIsNone(model)
            self.assertIsNone(mean_val)
            self.assertIsNone(scale_val)
            self.assertGreaterEqual(len(errors), 2)


if __name__ == "__main__":
    unittest.main()
