import unittest
import csv
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import statistical_tests as st


class StatisticalTestsPathTest(unittest.TestCase):
    def test_paper2_results_resolves_to_workspace_paper2_stc(self):
        self.assertTrue(st.PAPER2_RESULTS.exists())
        self.assertEqual(st.PAPER2_RESULTS.name, "results")
        self.assertEqual(st.PAPER2_RESULTS.parent.name, "STC-code")
        self.assertEqual(st.PAPER2_RESULTS.parent.parent.name, "paper2_STC")

    def test_statistical_output_includes_energy_and_traffic_datasets(self):
        expected_datasets = [
            "sdwpf",
            "opsd-wind",
            "acn-ev",
            "ecl",
            "solar-al",
            "metr-la",
            "pems-bay",
            "pems03",
            "pems04",
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(st, "OUT_DIR", Path(tmpdir)):
                st.main()

            csv_path = Path(tmpdir) / "statistical_tests.csv"
            with csv_path.open() as f:
                rows = list(csv.DictReader(f))

        self.assertEqual([row["dataset"] for row in rows], expected_datasets)

    def test_interpret_effect_reports_bootstrap_resolved_small_effects(self):
        interpretation = st.interpret_effect(
            mean_diff=-0.0045,
            p_value=0.0625,
            ci_lo=-0.0061,
            ci_hi=-0.0025,
        )

        self.assertIn("Bootstrap CI excludes zero", interpretation)
        self.assertIn("HELPS", interpretation)
        self.assertIn("Wilcoxon", interpretation)

    def test_interpret_effect_reports_no_difference_when_ci_crosses_zero(self):
        interpretation = st.interpret_effect(
            mean_diff=0.0025,
            p_value=0.1875,
            ci_lo=-0.0003,
            ci_hi=0.0052,
        )

        self.assertEqual(interpretation, "No significant difference")


if __name__ == "__main__":
    unittest.main()
