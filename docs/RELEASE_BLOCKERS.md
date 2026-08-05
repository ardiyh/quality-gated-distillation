# Release blockers

All blockers are closed. This file records what was wrong and how it was fixed.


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
