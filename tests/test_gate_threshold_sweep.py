import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_threshold_sweep import build_threshold_rows, predict_kd_not_helped


class GateThresholdSweepTest(unittest.TestCase):
    def test_predict_uses_teacher_ratio_when_seasonal_naive_exists(self):
        row = {"dataset": "energy-a", "teacher_nmae": "3.0", "teacher_advantage": "1.0"}
        predicted, ratio, source = predict_kd_not_helped(row, {"energy-a": 1.0}, threshold=2.0)

        self.assertTrue(predicted)
        self.assertEqual(ratio, 3.0)
        self.assertEqual(source, "seasonal_ratio")

    def test_predict_falls_back_to_teacher_advantage_without_seasonal_naive(self):
        row = {"dataset": "traffic-a", "teacher_nmae": "3.0", "teacher_advantage": "-0.1"}
        predicted, ratio, source = predict_kd_not_helped(row, {}, threshold=2.0)

        self.assertTrue(predicted)
        self.assertIsNone(ratio)
        self.assertEqual(source, "teacher_advantage")

    def test_build_threshold_rows_counts_accuracy_against_kd_helped_label(self):
        gate_rows = [
            {
                "dataset": "energy-a",
                "domain": "energy",
                "teacher_nmae": "3.0",
                "teacher_advantage": "1.0",
                "kd_helped": "False",
            },
            {
                "dataset": "traffic-a",
                "domain": "traffic",
                "teacher_nmae": "1.0",
                "teacher_advantage": "0.2",
                "kd_helped": "True",
            },
        ]

        rows = build_threshold_rows(gate_rows, {"energy-a": 1.0}, [2.0])

        self.assertEqual(rows[0]["threshold"], "2")
        self.assertEqual(rows[0]["n_rows"], 2)
        self.assertEqual(rows[0]["correct"], 2)
        self.assertEqual(rows[0]["accuracy"], "1.000")


if __name__ == "__main__":
    unittest.main()
