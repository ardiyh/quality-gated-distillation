import unittest

import numpy as np
import pandas as pd

from scripts import preprocess_acn, preprocess_opsd


class PreprocessDatasetFixTests(unittest.TestCase):
    def test_acn_adjacency_falls_back_when_threshold_yields_no_edges(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=(200, 1))
        data = pd.DataFrame(
            np.hstack(
                [
                    0.20 * base + rng.normal(scale=1.0, size=(200, 1)),
                    0.18 * base + rng.normal(scale=1.0, size=(200, 1)),
                    0.16 * base + rng.normal(scale=1.0, size=(200, 1)),
                    0.14 * base + rng.normal(scale=1.0, size=(200, 1)),
                ]
            ),
            columns=["A", "B", "C", "D"],
        )
        adj = preprocess_acn.build_correlation_adjacency(data, threshold=0.6)
        self.assertGreater(int((adj > 0).sum()), 0)

    def test_opsd_resolves_country_alias_columns(self):
        columns = [
            "DE_wind_generation_actual",
            "FR_wind_onshore_generation_actual",
            "GB_UKM_wind_generation_actual",
            "NL_wind_offshore_generation_actual",
            "SE_wind_onshore_generation_actual",
        ]
        resolved = preprocess_opsd.resolve_country_columns(columns, variable="wind")
        self.assertEqual(resolved["DE"], "DE_wind_generation_actual")
        self.assertEqual(resolved["FR"], "FR_wind_onshore_generation_actual")
        self.assertEqual(resolved["GB"], "GB_UKM_wind_generation_actual")
        self.assertEqual(resolved["NL"], "NL_wind_offshore_generation_actual")
        self.assertEqual(resolved["SE"], "SE_wind_onshore_generation_actual")


if __name__ == "__main__":
    unittest.main()
