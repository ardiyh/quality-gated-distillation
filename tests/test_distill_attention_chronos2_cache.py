import tempfile
import unittest
from pathlib import Path

import torch

from scripts.train_distill_attention import load_teacher_cache


class DistillAttentionChronos2CacheTests(unittest.TestCase):
    def test_load_teacher_cache_supports_chronos2_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)
            cache_path = base_dir / "results" / "tsfm" / "cache_chronos2_sdwpf_c168_trainvaltest.pt"
            cache_path.parent.mkdir(parents=True, exist_ok=True)

            torch.save(
                {
                    "dataset": "sdwpf",
                    "splits": {
                        "train": {"forecast": torch.zeros(10, 134, 12)},
                        "val": {"forecast": torch.zeros(2, 134, 12)},
                    },
                },
                cache_path,
            )

            cache = load_teacher_cache(
                "sdwpf",
                teacher_source="chronos2",
                chronos2_cache_path=str(cache_path),
                base_dir=base_dir,
            )

            self.assertEqual(cache["source"], "chronos2")
            self.assertIn("train", cache["splits"])
            self.assertIn("val", cache["splits"])

    def test_load_teacher_cache_defaults_to_precompute_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)
            cache_path = base_dir / "data" / "SDWPF" / "teacher_cache_sdwpf.pt"
            cache_path.parent.mkdir(parents=True, exist_ok=True)

            torch.save(
                {
                    "teacher_preds": torch.zeros(10, 134, 12),
                    "teacher_attns": torch.zeros(10, 1, 134, 134),
                },
                cache_path,
            )

            cache = load_teacher_cache("sdwpf", base_dir=base_dir)

            self.assertEqual(cache["source"], "precompute")
            self.assertEqual(tuple(cache["teacher_preds"].shape), (10, 134, 12))


if __name__ == "__main__":
    unittest.main()
