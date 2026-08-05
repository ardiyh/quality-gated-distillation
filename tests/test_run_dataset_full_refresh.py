import unittest

from scripts.run_dataset_full_refresh import build_refresh_commands


class RunDatasetFullRefreshTests(unittest.TestCase):
    def test_opsd_refresh_uses_per_node_norm_and_regen10_tags(self):
        commands = build_refresh_commands("opsd-wind")
        joined = "\n".join(commands)

        self.assertEqual(len(commands), 12)
        self.assertIn("--dataset opsd-wind", joined)
        self.assertIn("--per-node-norm", joined)
        self.assertIn("--checkpoint-tag regen10", joined)
        self.assertIn("--cache-tag regen10", joined)
        self.assertIn("teacher_opsd-wind_regen10_r1.pth", joined)
        self.assertIn("results/tagged/results_opsd-wind_regen10.json", joined)
        self.assertIn("results/results_opsd-wind.json", joined)
        self.assertIn("--teacher-version v2", commands[1])
        self.assertIn("--results-json", commands[10])
        self.assertIn("best_student_attention_opsd-wind_regen10_v2.pth", commands[10])
        self.assertNotIn("results/tagged", commands[7])
        self.assertNotIn("results/tagged", commands[8])
        self.assertNotIn("results/tagged", commands[9])
        self.assertIn("scripts/train_teacher.py", commands[0])
        self.assertIn("scripts/precompute_teacher.py", commands[1])
        self.assertIn("scripts/train_dcrnn.py", commands[2])
        self.assertIn("scripts/train_distill_attention.py", commands[3])
        self.assertIn("scripts/train_distill_attention.py", commands[4])
        self.assertIn("scripts/train_distill.py", commands[5])
        self.assertIn("scripts/train_distill.py", commands[6])
        self.assertIn("scripts/train_baseline.py", commands[7])
        self.assertIn("scripts/train_baseline.py", commands[8])
        self.assertIn("scripts/train_baseline.py", commands[9])
        self.assertIn("scripts/evaluate_all.py", commands[10])
        self.assertTrue(commands[11].startswith("cp "))

    def test_acn_refresh_uses_per_node_norm_and_regenadj_tags(self):
        commands = build_refresh_commands("acn-ev")
        joined = "\n".join(commands)

        self.assertEqual(len(commands), 12)
        self.assertIn("--dataset acn-ev", joined)
        self.assertIn("--per-node-norm", joined)
        self.assertIn("--checkpoint-tag regenadj", joined)
        self.assertIn("--cache-tag regenadj", joined)
        self.assertIn("teacher_acn-ev_regenadj_r1.pth", joined)
        self.assertIn("results/tagged/results_acn-ev_regenadj.json", joined)
        self.assertIn("results/results_acn-ev.json", joined)
        self.assertIn("best_student_attention_acn-ev_regenadj_v2.pth", commands[10])
        self.assertNotIn("results/tagged", commands[7])
        self.assertNotIn("results/tagged", commands[8])
        self.assertNotIn("results/tagged", commands[9])
        self.assertTrue(commands[11].startswith("cp "))


if __name__ == "__main__":
    unittest.main()
