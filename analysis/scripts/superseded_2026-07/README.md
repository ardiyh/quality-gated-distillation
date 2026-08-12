# Superseded scripts — July 2026 generation

Kept for history. Neither script produces a table the paper reports, and both
read a Paper 2 results tree that is not part of this repository, so they will
not run in a fresh clone. `rebuild_ledger.py` replaced both.

**`gate_threshold_sweep.py`** sweeps a *ratio* threshold γ (teacher nMAE divided
by seasonal-naive nMAE) over 1.25 to 3.0, and writes six rows with accuracies of
0.556 and 0.444. The paper sweeps the *margin* τ in percentage points, as
Algorithm 1 defines it, and reports five rows with accuracies of 0.889 down to
0.556. The two tables share neither their rows nor their numbers. Anyone
comparing this script's output against the paper will conclude the paper is
wrong; the canonical output is `results/tau_sweep.csv`.

**`statistical_tests.py`** computed effect sizes from the pre-rerun arrays,
before the matched-configuration five-seed rerun and the adjacency-graph fix.
Eight of its nine rows disagree with the published effect table, two of them in
sign. The canonical output is `results/statistical_tests.csv`, rebuilt by
`rebuild_ledger.py`.

Their unit tests moved here with them; they test the old logic against the old
inputs, and both still pass on those terms.

The CSVs these scripts produced are under `../../results/superseded_2026-07/`.
