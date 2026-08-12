# Release blockers

All blockers are closed. This file records what was wrong and how it was fixed.

---

## Update, 12 August 2026 — read this before the sections below

The account below is accurate about the faults but quotes the numbering and the
values of an earlier draft. Against the MethodsX submission as it now stands:

- **Table numbers changed.** The submission numbers its tables 1-9 in the order
  the .docx presents them: 2 is the gate table, 3 the student outcomes, 4 the
  effect sizes, 5 the τ sweep, 6 the α/β grid, 7 the cross-family screening,
  9 the baseline gap. References to "Table 2 / Table 5 / Table 8" below follow
  the older draft.
- **The headline correlation is r = 0.963**, Pearson on the **validation**
  split, which is where the paper computes the gate. The r = 0.991 quoted below
  is the same correlation on the test split. Both are in
  `results/loo_correlation_robustness.csv`, split-labelled.
- **The ACN-EV KD effect is +19.44 pp** over five seeds (Cohen's d = 33.15,
  95% CI [18.97, 19.88]), re-estimated at +20.06 pp over ten seeds. The 19.28 pp
  below is from the pre-rerun arrays.
- **The student values below are the `attn_published` means.** The submission
  reports the matched-configuration means instead (SDWPF 35.28 rather than
  35.67, and so on for all nine), which is what `student_outcomes.csv` now
  emits.
- **The hardcoded snapshot is no longer the source.** `rebuild_ledger.py`
  assembles every CSV from the vendored revision artifacts with a `source`
  column per row, so the "verify before trusting" caveat at the end of the first
  section no longer describes the shipped ledger.

One gap is now recorded rather than closed: the Chronos-2 entries for the five
energy datasets in Table 7 came from a context-12 run whose per-dataset outputs
were never exported from the training host. `cross_family.csv` marks them
`NOT VENDORED`, and the paper's data availability statement says so.


---

## ACN-EV was one correction behind the paper

**Status: closed.** The revision artifacts were recovered from the author's
Downloads folder and are now vendored under
`analysis/results/upstream/revision_artifacts/` (180 KB), so the correction is
traceable rather than asserted.

Two sources were behind, and both are fixed:

- `TEACHER_NMAE["acn-ev"]` in `build_mlj_artifacts.py` was 1.2551182508468628,
  a teacher trained on the pre-fix adjacency graph. Now 1.3148283958435059,
  which is `retrained_teachers.acn-ev.evaluate_all_test_nmae` in
  `rev1_batchA_graphfix.json`.
- `multiseed_summary.json` carried pre-correction student means. The per-seed
  arrays now come from `rev1_batchF.json`'s canonical arrays (Student-Attn task
  and KD+AT) and `rev1_batchA.json`'s `student_parity.mlp_matched`. The
  superseded means are recorded in a `_provenance` field beside them rather than
  silently overwritten.

Nothing was typed in from the manuscript. Every replacement value is read out of
a committed artifact, and the artifacts cross-check each other: `rev1_batchA`
gives the matched-configuration Student-Attn mean as 0.72254 independently of
`rev1_batchF`'s per-seed array, which averages to the same figure.

### Verification after the fix

All nine datasets now reproduce the paper's Table 2:

| | teacher, repo vs paper | student, repo vs paper |
|---|---|---|
| SDWPF | 37.45 / 37.4 | 35.67 / 35.7 |
| OPSD-Wind | 29.78 / 29.8 | 32.48 / 32.5 |
| ACN-EV | 131.48 / 131.5 | 72.25 / 72.3 |
| ECL | 14.73 / 14.7 | 15.53 / 15.5 |
| Solar-AL | 39.50 / 39.5 | 31.48 / 31.5 |
| METR-LA | 12.81 / 12.8 | 18.36 / 18.4 |
| PEMS-BAY | 4.12 / 4.1 | 5.76 / 5.8 |
| PEMS03 | 14.08 / 14.1 | 13.98 / 14.0 |
| PEMS04 | 18.60 / 18.6 | 19.63 / 19.6 |

Recomputing the headline correlation from the regenerated `gate_evidence.csv`
gives **r = 0.9908**, which is the published 0.991. The ACN-EV KD effect comes
out at **19.28pp**, matching Table 5.

### One thing left alone deliberately

The other eight entries of `TEACHER_NMAE` are still a hardcoded snapshot. They
happen to agree with the paper today. A comment above the table now says so and
points at the artifacts, because a hardcoded table that is currently correct is
exactly what ACN-EV was before the graph was repaired.

---

## Cleared

- Repository reproduces without reading any path outside itself. The four upstream
  training outputs are vendored under `analysis/results/upstream/` (40 KB) and
  `PAPER2_RESULTS` points at them.
- No checkpoints, datasets, shell scripts, or internal agent task files were
  copied. Total size about 1 MB.
- Eight of nine datasets reproduce the paper's Table 2 values.
