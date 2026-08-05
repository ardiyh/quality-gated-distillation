# Release blockers

Do not make this repository public until the item below is closed. Everything
else in the manifest has been carried out.

---

## ACN-EV is one correction behind the paper

**Status: open. One dataset of nine.**

Regenerating the analysis artifacts from the vendored upstream files reproduces
the paper exactly on eight of the nine datasets:

| Dataset | teacher nMAE, repo | paper | student task, repo | paper | |
|---|---|---|---|---|---|
| SDWPF | 37.45 | 37.4 | 35.67 | 35.7 | ok |
| OPSD-Wind | 29.78 | 29.8 | 32.48 | 32.5 | ok |
| **ACN-EV** | **125.51** | **131.5** | **71.47** | **72.3** | **mismatch** |
| ECL | 14.73 | 14.7 | 15.53 | 15.5 | ok |
| Solar-AL | 39.50 | 39.5 | 31.48 | 31.5 | ok |
| METR-LA | 12.81 | 12.8 | 18.36 | 18.4 | ok |
| PEMS-BAY | 4.12 | 4.1 | 5.76 | 5.8 | ok |
| PEMS03 | 14.08 | 14.1 | 13.98 | 14.0 | ok |
| PEMS04 | 18.60 | 18.6 | 19.63 | 19.6 | ok |

ACN-EV is behind on both arms. The paper's figures come from the teacher-graph
correction described in its own Section 5.3 and Appendix A: the original teacher
had been trained on a pre-fix, near-empty adjacency graph, so it was retrained on
the corrected graph and the students were retrained from the regenerated cache.
That work was done on the DGX and its outputs never came back into the local
ST-Chronos results tree, which is what this repository vendors.

### Why it matters more than one row

The stale value is not confined to `gate_evidence.csv`. Recomputing the headline
correlation from the regenerated file gives **r = 0.987**, while the paper reports
**r = 0.991**. Anyone who clones this repository and checks the central claim will
get a different number from the published one. In a paper whose thesis is that
silent provenance drift produces misleading distillation results, that is the
worst possible defect to ship.

### Two sources, not one

- `analysis/scripts/build_mlj_artifacts.py` holds a hardcoded `TEACHER_NMAE`
  dictionary with `"acn-ev": 1.2551182508468628`. The corrected value is 1.315.
  The function immediately below it, `_load_multiseed_student_nmae`, carries a
  docstring explaining that student values were moved out of a hardcoded snapshot
  precisely because it went stale. The teacher values were left behind.
- `analysis/results/upstream/multiseed_summary.json` gives ACN-EV
  `attn_baseline.mean = 0.71472` and `attn_kdat.mean = 0.94194`, both pre-correction.
  The paper reports 0.723 and 0.915 over five seeds.

Fixing one and not the other leaves the repository internally inconsistent.

### What is needed

The corrected per-seed ACN-EV values. They exist in the `rev1_batchA_graphfix`,
`rev1_batchE` and `rev1_batchG` artifacts produced during the revision. Those are
not on this machine, are not in any branch of the ST-Chronos repository, and are
not in the Google Drive backup, which holds only large binaries (checkpoints,
caches, adjacency matrices) and predates the correction.

### Do not close it by typing the paper's numbers in

Editing `TEACHER_NMAE` to 1.315 and the JSON means to 0.723 and 0.915 would make
the outputs agree with the paper. It would also be the exact practice the paper
argues against: a number in a repository that traces to a manuscript rather than
to a run. The per-seed arrays would still be the old ones, so the standard
deviations and every seed-level statistic would remain wrong while looking right.

If the artifacts genuinely cannot be recovered, the honest options are to state in
the README which dataset the repository cannot currently reproduce and why, or to
hold the release until the ACN-EV runs are repeated.

---

## Cleared

- Repository reproduces without reading any path outside itself. The four upstream
  training outputs are vendored under `analysis/results/upstream/` (40 KB) and
  `PAPER2_RESULTS` points at them.
- No checkpoints, datasets, shell scripts, or internal agent task files were
  copied. Total size about 1 MB.
- Eight of nine datasets reproduce the paper's Table 2 values.
