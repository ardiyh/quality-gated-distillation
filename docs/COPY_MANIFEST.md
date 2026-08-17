# Copy manifest

What to copy into this skeleton, and what must stay out. Paths are relative to
`~/Disertasi/`.

Nothing here has been copied automatically. Work through the sections in order;
the last one is the reason this file exists.

---

## 1. Analysis layer → `analysis/`

From `paper3/analysis/`:

| From | To |
|---|---|
| `scripts/build_mlj_artifacts.py` | `analysis/scripts/` |
| `scripts/gate_threshold_sweep.py` | `analysis/scripts/` |
| `scripts/statistical_tests.py` | `analysis/scripts/` |
| `scripts/loo_correlation_robustness.py` | `analysis/scripts/` |
| `scripts/evaluate_moirai.py` | `analysis/scripts/` |
| `scripts/evaluate_timesfm.py` | `analysis/scripts/` |
| `scripts/train_distill_rescue.py` | `analysis/scripts/` |
| `scripts/test_gate_threshold_sweep.py` | `tests/` |
| `scripts/test_statistical_tests_paths.py` | `tests/` |
| `configs/experiments.yaml` | `configs/` |
| `results/*.csv`, `results/*.json`, `results/*.txt` | `analysis/results/` |

Skip `scripts/.pytest_cache/` and every `__pycache__/`.

## 2. Training layer → `src/`

From `paper2_STC/STC-code/`. **Only `.py` files** — the folder also holds 539 MB of
`.pth` checkpoints that must not be committed.

| From | To |
|---|---|
| `models/*.py` (teacher, student, student_attention, dcrnn, itransformer, staeformer, dlinear_st, layers, chronos2_post_adapter) | `src/models/` |
| `utils/*.py` (data_loader, common, checkpoint_tags, teacher_checkpoints, synthetic, monitor_training) | `src/utils/` |
| `scripts/download_*.py` | `src/scripts/` |
| training and evaluation scripts (`train_teacher.py`, `train_distill*.py`, `evaluate_all.py`, `precompute_teacher.py`, the aggregation and audit scripts) | `src/scripts/` |
| `tests/*.py` | `tests/` |
| `requirements.txt` | repository root |

Check `src/scripts/` after copying: some scripts assume they sit next to `models/`
and `utils/`, so imports may need adjusting for the new layout. Run the tests.

## 3. The four bridge files → `analysis/results/upstream/`

This is the step most likely to be missed, and without it half the paper cannot be
reproduced.

The analysis layer does not compute the raw experimental results. It reads them
from the ST-Chronos training tree and derives the paper's tables and figures from
there. `build_mlj_artifacts.py` opens four files under
`paper2_STC/STC-code/results/`:

| File | Read by | Feeds |
|---|---|---|
| `multiseed_summary.json` | `build_gate_evidence` | Table 2, Fig. 4, and downstream Table 8 and the leave-one-out check |
| `ab_sensitivity.json` | `build_ablation_long` | Tables 6–7, Fig. 3 |
| `tsfm/summary_chronos2_all_c168.json` | `build_chronos2_candidates` | Table 9 |
| `tsfm/combined_algorithm_benchmark_with_chronos2.csv` | `plot_pareto` | Fig. 5 |

Together they are about 40 KB, so copy them into `analysis/results/upstream/` and
repoint the `PAPER2_RESULTS` constant at the top of `build_mlj_artifacts.py`. Once
that is done the repository reproduces every table and figure on its own, with no
path reaching outside it.

Record in the README that these four are upstream training outputs rather than
things this repository computes, so a reader knows which numbers are derived here
and which are inherited.

## 4. Evidence ledger → repository root

Copy `paper3/EVIDENCE_LEDGER.md`. The Code Availability Statement promises it by
name, so its absence would make the published statement false.

---

## Must NOT be copied

**Large binaries.** `STC-code/data/` (~2.3 GB), every `*.pth` in `STC-code/models/`
(~539 MB), `STC-code/results/` (~79 MB). `.gitignore` already blocks these, but do
not force-add them.

**Internal working files.** `AGENTS.md`, `TASK.md`, `DONE.md`, and the other
task and log files at the root of the working repository. These are internal
workflow notes, not research artifacts, and several name unrelated
in-progress work.

**Anything naming an unpublished paper or an internal server.** Check
`STC-code/docs/`, `STC-code/logs/`, and `dgx_backup_push.sh` before copying —
`dgx_backup_push.sh` in particular is infrastructure-specific and should stay out.

---

## Before making the repository public

1. **Regenerate `gate_evidence.csv`.** The copy in `paper3/analysis/results/` is
   stale: it holds ACN-EV teacher nMAE 1.2551 from before the adjacency-graph
   correction, not 1.3150. Shipping it would hand a reader an artifact that
   disagrees with the paper — in a paper about exactly that failure mode. Rebuild
   it with `build_mlj_artifacts.py` and confirm the ACN-EV row before committing.

2. **Resolve the Fig. 5 cross-repository dependency.** `plot_pareto` reads
   `combined_algorithm_benchmark_with_chronos2.csv` from the Paper 2 results tree.
   Either vendor that one CSV into `analysis/results/` or document the path
   clearly; as it stands, Fig. 5 cannot be reproduced from this repository alone.

3. **Grep for credentials and absolute paths.** Author home directories and any
   server hostname should not appear:
   ```bash
   grep -rn "/Users/\|/home/\|ssh \|password\|token" --include="*.py" --include="*.sh" .
   ```

4. **Confirm every dataset licence permits redistribution of the loader.** The
   loaders are ours, but check that no dataset sample is embedded in a fixture.

5. **Then update the paper.** `main_ijisa.tex` carries a commented-out sentence
   just below the Code Availability Statement, ready to swap in once a URL or DOI
   exists. Until it is swapped, the paper still says "available upon reasonable
   request" — which stays true whether or not this repository is published.
