import unittest

import numpy as np

from scripts.evaluate_solar_splits import (
    build_solar_split_masks,
    compute_split_metrics,
    refresh_split_rows,
)


class EvaluateSolarSplitsTests(unittest.TestCase):
    def test_compute_split_metrics_returns_complete_fields(self):
        y_true = np.array([[[1.0, 2.0]], [[3.0, 4.0]]], dtype=np.float32)
        y_pred = np.array([[[1.5, 1.5]], [[2.5, 4.5]]], dtype=np.float32)
        train_true = np.array([[[0.5, 1.0]], [[1.5, 2.0]]], dtype=np.float32)

        result = compute_split_metrics(y_pred, y_true, train_true)

        for key in ("mae", "rmse", "mape", "nmae", "mase"):
            self.assertIn(key, result)
        self.assertIsInstance(result["nmae"], float)
        self.assertIsInstance(result["mase"], float)

    def test_compute_split_metrics_marks_scale_metrics_undefined_on_all_zero_target(self):
        y_true = np.zeros((2, 1, 2), dtype=np.float32)
        y_pred = np.array([[[0.5, 0.0]], [[0.25, 0.0]]], dtype=np.float32)
        train_true = np.zeros((3, 1, 2), dtype=np.float32)

        result = compute_split_metrics(y_pred, y_true, train_true)

        self.assertGreater(result["mae"], 0.0)
        self.assertGreater(result["rmse"], 0.0)
        self.assertIsNone(result["mape"])
        self.assertIsNone(result["nmae"])
        self.assertIsNone(result["mase"])

    def test_build_solar_split_masks_separates_active_and_inactive_rows(self):
        values = np.array(
            [[0.0, 0.0], [1.0, 2.0], [0.0, 0.0], [3.0, 4.0]],
            dtype=np.float32,
        )

        masks = build_solar_split_masks(values)

        self.assertEqual(set(masks.keys()), {"malam", "siang"})
        self.assertFalse(np.array_equal(masks["malam"], masks["siang"]))
        np.testing.assert_array_equal(masks["siang"], np.array([False, True, False, True]))
        np.testing.assert_array_equal(masks["malam"], np.array([True, False, True, False]))

    def test_refresh_split_rows_preserves_existing_model_names(self):
        rows = [
            {
                "name": "Teacher (ST-Chronos)",
                "mae": 1.0,
                "rmse": 2.0,
                "mape": 3.0,
                "latency_ms": 4.0,
                "params": 5,
            },
            {
                "name": "Student-MLP (Baseline)",
                "mae": 1.0,
                "rmse": 2.0,
                "mape": 3.0,
                "latency_ms": 4.0,
                "params": 5,
            },
        ]

        updated = refresh_split_rows(
            rows,
            {
                "Teacher (ST-Chronos)": {"nmae": 0.1, "mase": 0.2},
                "Student-MLP (Baseline)": {"nmae": 0.3, "mase": 0.4},
            },
        )

        self.assertEqual([r["name"] for r in updated], [r["name"] for r in rows])
        self.assertEqual(updated[0]["nmae"], 0.1)
        self.assertEqual(updated[0]["mase"], 0.2)
        self.assertEqual(updated[1]["nmae"], 0.3)
        self.assertEqual(updated[1]["mase"], 0.4)


if __name__ == "__main__":
    unittest.main()
