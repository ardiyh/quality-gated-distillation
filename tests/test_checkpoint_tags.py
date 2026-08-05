import unittest

from utils.checkpoint_tags import (
    build_dcrnn_checkpoint_name,
    build_student_attention_checkpoint_name,
    build_student_mlp_checkpoint_name,
    build_teacher_cache_name,
)


class CheckpointTagTests(unittest.TestCase):
    def test_build_dcrnn_checkpoint_name_defaults_to_canonical(self):
        self.assertEqual(build_dcrnn_checkpoint_name("opsd-wind"), "dcrnn_opsd-wind.pth")

    def test_build_dcrnn_checkpoint_name_supports_tag(self):
        self.assertEqual(
            build_dcrnn_checkpoint_name("opsd-wind", checkpoint_tag="regen10"),
            "dcrnn_opsd-wind_regen10.pth",
        )
        self.assertEqual(
            build_dcrnn_checkpoint_name("acn-ev", checkpoint_tag="regenadj"),
            "dcrnn_acn-ev_regenadj.pth",
        )

    def test_build_teacher_cache_name_supports_tag(self):
        self.assertEqual(
            build_teacher_cache_name("opsd-wind", teacher_type="chronos", teacher_version="v1", cache_tag="regen10"),
            "teacher_cache_opsd-wind_regen10.pt",
        )
        self.assertEqual(
            build_teacher_cache_name("acn-ev", teacher_type="chronos", teacher_version="v1", cache_tag="regenadj"),
            "teacher_cache_acn-ev_regenadj.pt",
        )

    def test_build_student_mlp_checkpoint_names_support_tag(self):
        self.assertEqual(
            build_student_mlp_checkpoint_name("opsd-wind", baseline=False, checkpoint_tag="regen10"),
            "best_student_opsd-wind_regen10.pth",
        )
        self.assertEqual(
            build_student_mlp_checkpoint_name("opsd-wind", baseline=True, checkpoint_tag="regen10"),
            "student_baseline_opsd-wind_regen10.pth",
        )

    def test_build_student_attention_checkpoint_names_support_tag(self):
        self.assertEqual(
            build_student_attention_checkpoint_name(
                "opsd-wind",
                baseline=False,
                teacher_type="chronos",
                teacher_version="v1",
                checkpoint_tag="regen10",
            ),
            "best_student_attention_opsd-wind_regen10_v1.pth",
        )
        self.assertEqual(
            build_student_attention_checkpoint_name(
                "opsd-wind",
                baseline=True,
                teacher_type="chronos",
                teacher_version="v1",
                checkpoint_tag="regen10",
            ),
            "student_attention_baseline_opsd-wind_regen10.pth",
        )


if __name__ == "__main__":
    unittest.main()
