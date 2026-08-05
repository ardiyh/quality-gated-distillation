import tempfile
import unittest
from pathlib import Path

import torch

from scripts.train_distill import load_teacher_cache


class DistillMlpChronos2CacheTests(unittest.TestCase):
    def test_load_teacher_cache_supports_chronos2_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)
            cache_path = base_dir / "results" / "tsfm" / "cache_chronos2_pems03_c168_trainvaltest.pt"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "dataset": "pems03",
                    "splits": {
                        "train": {"forecast": torch.zeros(11, 358, 12)},
                        "val": {"forecast": torch.zeros(3, 358, 12)},
                    },
                },
                cache_path,
            )

            cache = load_teacher_cache(
                "pems03",
                teacher_source="chronos2",
                chronos2_cache_path=str(cache_path),
                base_dir=base_dir,
            )
            self.assertEqual(cache["source"], "chronos2")
            self.assertIn("train", cache["splits"])


if __name__ == "__main__":
    unittest.main()
