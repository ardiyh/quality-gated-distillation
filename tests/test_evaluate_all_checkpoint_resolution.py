import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = (Path(__file__).resolve().parents[1]
               / "src" / "scripts" / "evaluate_all.py")
SPEC = importlib.util.spec_from_file_location("evaluate_all_module", MODULE_PATH)
EVALUATE_ALL = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(EVALUATE_ALL)


class ResolveDatasetCheckpointTests(unittest.TestCase):
    def test_explicit_corrected_checkpoints_disable_legacy_fallback(self):
        args = EVALUATE_ALL.parse_args([
            "--dataset",
            "opsd-wind",
            "--teacher-checkpoint",
            "models/teacher_opsd-wind_regen10_r1.pth",
            "--dcrnn-checkpoint",
            "models/dcrnn_opsd-wind_regen10.pth",
            "--student-kd-checkpoint",
            "models/best_student_opsd-wind_regen10.pth",
        ])

        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            (models_dir / "teacher_opsd-wind_tuned.pth").write_bytes(b"legacy")
            (models_dir / "dcrnn_opsd-wind.pth").write_bytes(b"legacy")
            (models_dir / "best_student.pth").write_bytes(b"legacy")

            resolved = EVALUATE_ALL.resolve_checkpoint_paths(args, models_dir=models_dir)

        self.assertEqual(resolved["teacher_checkpoint"], "models/teacher_opsd-wind_regen10_r1.pth")
        self.assertEqual(resolved["dcrnn_checkpoint"], "models/dcrnn_opsd-wind_regen10.pth")
        self.assertEqual(resolved["student_kd_checkpoint"], "models/best_student_opsd-wind_regen10.pth")

    def test_explicit_corrected_checkpoints_disable_legacy_fallback_acn_ev(self):
        args = EVALUATE_ALL.parse_args([
            "--dataset",
            "acn-ev",
            "--teacher-checkpoint",
            "models/teacher_acn-ev_regenadj_r1.pth",
            "--dcrnn-checkpoint",
            "models/dcrnn_acn-ev_regenadj.pth",
            "--student-kd-checkpoint",
            "models/best_student_acn-ev_regenadj.pth",
            "--student-attn-kd-checkpoint",
            "models/best_student_attention_acn-ev_regenadj_v1.pth",
        ])

        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            (models_dir / "teacher_acn-ev_tuned.pth").write_bytes(b"legacy")
            (models_dir / "dcrnn_acn-ev.pth").write_bytes(b"legacy")
            (models_dir / "best_student.pth").write_bytes(b"legacy")
            (models_dir / "best_student_attention.pth").write_bytes(b"legacy")

            resolved = EVALUATE_ALL.resolve_checkpoint_paths(args, models_dir=models_dir)

        self.assertEqual(resolved["teacher_checkpoint"], "models/teacher_acn-ev_regenadj_r1.pth")
        self.assertEqual(resolved["dcrnn_checkpoint"], "models/dcrnn_acn-ev_regenadj.pth")
        self.assertEqual(resolved["student_kd_checkpoint"], "models/best_student_acn-ev_regenadj.pth")
        self.assertEqual(resolved["student_attn_kd_checkpoint"], "models/best_student_attention_acn-ev_regenadj_v1.pth")

    def test_attention_resolution_skips_generic_legacy_fallback(self):
        args = EVALUATE_ALL.parse_args([
            "--dataset",
            "acn-ev",
        ])

        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            (models_dir / "best_student_attention.pth").write_bytes(b"legacy")

            resolved = EVALUATE_ALL.resolve_checkpoint_paths(args, models_dir=models_dir)

        self.assertIsNone(resolved["student_attn_kd_checkpoint"])

    def test_skips_generic_checkpoint_when_dataset_specific_is_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            generic = models_dir / "best_student.pth"
            generic.write_bytes(b"placeholder")

            resolved = EVALUATE_ALL.resolve_dataset_checkpoint(
                models_dir=models_dir,
                dataset="pems-bay",
                dataset_ckpt="best_student_pems-bay.pth",
                generic_ckpt="best_student.pth",
            )

            self.assertIsNone(resolved)

    def test_prefers_dataset_specific_checkpoint_when_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            specific = models_dir / "best_student_pems-bay.pth"
            generic = models_dir / "best_student.pth"
            specific.write_bytes(b"specific")
            generic.write_bytes(b"generic")

            resolved = EVALUATE_ALL.resolve_dataset_checkpoint(
                models_dir=models_dir,
                dataset="pems-bay",
                dataset_ckpt="best_student_pems-bay.pth",
                generic_ckpt="best_student.pth",
            )

            self.assertEqual(resolved, "best_student_pems-bay.pth")


if __name__ == "__main__":
    unittest.main()
