import unittest
from pathlib import Path
import tempfile

from utils.teacher_checkpoints import (
    build_teacher_checkpoint_name,
    build_teacher_model_kwargs,
    resolve_teacher_checkpoint,
)
from scripts.run_energy_teacher_stage1 import should_skip_combo, upsert_summary


class TeacherRecipePathTests(unittest.TestCase):
    def test_teacher_recipe_checkpoint_name_uses_dataset_and_recipe_tag(self):
        name = build_teacher_checkpoint_name(
            dataset="sdwpf",
            unfreeze_layers=2,
            pool_mode="attention",
            gat_layers=2,
            random_init_encoder=False,
            checkpoint_tag="r1",
        )
        self.assertEqual(name, "teacher_sdwpf_r1.pth")

    def test_teacher_checkpoint_name_keeps_canonical_v1_when_no_tag(self):
        name = build_teacher_checkpoint_name(
            dataset="sdwpf",
            unfreeze_layers=0,
            pool_mode="mean",
            gat_layers=1,
            random_init_encoder=False,
            checkpoint_tag=None,
        )
        self.assertEqual(name, "teacher_sdwpf_tuned.pth")

    def test_resolve_teacher_checkpoint_prefers_explicit_candidate_name(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            (models_dir / "teacher_sdwpf_r1.pth").write_bytes(b"x")
            (models_dir / "teacher_sdwpf_tuned.pth").write_bytes(b"y")

            ckpt = resolve_teacher_checkpoint(
                models_dir=models_dir,
                dataset="sdwpf",
                teacher_checkpoint="teacher_sdwpf_r1.pth",
                version="v1",
            )

            self.assertEqual(ckpt, "teacher_sdwpf_r1.pth")

    def test_resolve_teacher_checkpoint_falls_back_to_canonical_v1(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            (models_dir / "teacher_sdwpf_tuned.pth").write_bytes(b"y")

            ckpt = resolve_teacher_checkpoint(
                models_dir=models_dir,
                dataset="sdwpf",
                teacher_checkpoint=None,
                version="v1",
            )

            self.assertEqual(ckpt, "teacher_sdwpf_tuned.pth")

    def test_build_teacher_model_kwargs_defaults_from_version(self):
        kwargs = build_teacher_model_kwargs(
            version="v2",
            teacher_unfreeze_layers=None,
            teacher_pool_mode=None,
            teacher_gat_layers=None,
        )
        self.assertEqual(kwargs["unfreeze_layers"], 2)
        self.assertEqual(kwargs["pool_mode"], "attention")
        self.assertEqual(kwargs["gat_layers"], 2)

    def test_build_teacher_model_kwargs_accepts_explicit_recipe_overrides(self):
        kwargs = build_teacher_model_kwargs(
            version="v1",
            teacher_unfreeze_layers=4,
            teacher_pool_mode="mean",
            teacher_gat_layers=2,
        )
        self.assertEqual(kwargs["unfreeze_layers"], 4)
        self.assertEqual(kwargs["pool_mode"], "mean")
        self.assertEqual(kwargs["gat_layers"], 2)

    def test_should_skip_combo_when_summary_already_has_dataset_recipe(self):
        summary = [{"dataset": "sdwpf", "recipe": "r1"}]
        self.assertTrue(should_skip_combo(summary, "sdwpf", "r1"))
        self.assertFalse(should_skip_combo(summary, "sdwpf", "r2"))

    def test_should_skip_combo_checks_dataset_and_variant_id(self):
        summary = [{"dataset": "ecl", "variant": "v1"}]
        self.assertTrue(should_skip_combo(summary, "ecl", "v1", key_field="variant"))
        self.assertFalse(should_skip_combo(summary, "ecl", "v2", key_field="variant"))

    def test_upsert_summary_replaces_existing_stage2_variant_row(self):
        rows = [{"dataset": "sdwpf", "variant": "v1", "nmae": 0.34}]
        updated = upsert_summary(
            rows,
            {"dataset": "sdwpf", "variant": "v1", "nmae": 0.33},
            key_fields=("dataset", "variant"),
        )
        self.assertEqual(len(updated), 1)
        self.assertEqual(updated[0]["nmae"], 0.33)


if __name__ == "__main__":
    unittest.main()
