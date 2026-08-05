import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts import collect_results


class SolarSplitAuxResultsTests(unittest.TestCase):
    def test_split_json_rows_have_complete_metric_keys(self):
        required = {"mae", "rmse", "mape", "nmae", "mase"}
        for name in ["results_solar-al_malam.json", "results_solar-al_siang.json"]:
            rows = json.loads((Path("results") / name).read_text())
            for row in rows:
                self.assertTrue(
                    required.issubset(row.keys()),
                    msg=f"{name}:{row.get('name')}",
                )

    def test_collect_results_does_not_warn_about_missing_nmae_for_solar_splits(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            collect_results._collect_main_results(Path("results"))

        out = buf.getvalue()
        self.assertNotIn("Missing nmae in results_solar-al_malam.json", out)
        self.assertNotIn("Missing nmae in results_solar-al_siang.json", out)


if __name__ == "__main__":
    unittest.main()
