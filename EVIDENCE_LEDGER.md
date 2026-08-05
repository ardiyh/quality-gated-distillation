# Paper 3 Evidence Ledger

Status: draft evidence lock, updated 2026-07-07 after PEMS03 baseline-protocol decision.

Status note (2026-07-07): Paper 5 (IJISA draft) is HOLD. The gate contribution belongs to
Paper 3; do not submit Paper 5 in parallel.

Status note (2026-07-09): `paper3/WTF/` was renamed to `paper3/analysis/` (it was never
MLJ-only — it's the live regeneration layer for Tables 2-6). Historical entries below that
say `WTF/...` are left as-is since they're a record of what was run at the time; read them
as `analysis/...` under the current layout.

This file records which local artifacts support the first Paper 3 LaTeX draft.
It is intentionally conservative: stale or conflicting aggregate rows should not
be promoted into the manuscript without a specific note.

## Primary Sources

- `paper2_STC/STC-paper/paper2.tex`
  - Used for the paper-safe energy result table and conservative teacher/student framing.
- `paper2_STC/STC-code/RESULTS.md`
  - Used for alpha/beta interpretation, seasonal naive rows, corrected OPSD-Wind note.
- `paper2_STC/STC-code/results/ab_sensitivity.json`
  - Used for the ECL and ACN-EV alpha/beta sensitivity grid.
- `paper2_STC/STC-code/results/multiseed_summary.json`
  - Used for multi-seed Student-MLP and Student-Attn task rows.
- `paper2_STC/STC-code/results/opsd_wind_kdat_opsd10_rerun.json`
  - Used for corrected OPSD-Wind Student-Attn KD+AT result.

## Locked Numerical Claims

### Teacher-quality diagnostics

Values are nMAE in percent.

| Dataset | Seasonal Naive | Best 2024 baseline | Teacher | Student-Attn task | Status |
|---|---:|---:|---:|---:|---|
| SDWPF | 40.5 | 32.0 | 37.4 | 35.7 | Mixed teacher |
| OPSD-Wind | 39.5 | 22.9 | 29.8 | 32.5 | Usable but not SOTA |
| ACN-EV | 42.8 | 41.6 | 125.5 | 71.5 | Failed teacher |
| ECL | 62.6 | 10.6 | 14.7 | 15.5 | Usable teacher |
| Solar-AL | 68.4 | 21.8 | 39.5 | 31.5 | Weak teacher |

Source: `paper2_STC/STC-paper/paper2.tex`, Table `tab:energy_results`.

### Multi-teacher diagnostics (A3)

Status: zero-shot only; no KD probe has been run for this Moirai/TimesFM/Chronos-2 comparison.
Values are nMAE in percent, context=12, horizon=12, 1000 windows.

| Dataset | Moirai-1.0-R-base | TimesFM-2.5-200M | Chronos2 c12 |
|---|---:|---:|---:|
| SDWPF | 30.82 | 26.14 | 30.96 |
| OPSD-Wind | 28.58 | 22.77 | 26.18 |
| ACN-EV | 42.39 | 36.63 | 29.00 |
| ECL | 46.32 | 43.20 | 28.92 |
| Solar-AL | 56.77 | 41.89 | 43.82 |

Sources:
- `paper3/WTF/results/{moirai,timesfm}_<dataset>.json`
- `paper2_STC/STC-code/RESULTS.md`, A3 / A1.4 entries.

### Multi-seed student comparison

Values are nMAE in percent, mean plus standard deviation over 5 seeds.

| Dataset | Student-MLP task | Student-Attn task | Student-Attn KD+AT | KD effect |
|---|---:|---:|---:|---:|
| SDWPF | 36.2 +/- 0.1 | 35.7 +/- 0.5 | 35.5 +/- 0.8 | -0.2 pp |
| OPSD-Wind | 33.0 +/- 0.1 | 32.5 +/- 0.2 | 32.3 +/- 0.2 | -0.2 pp |
| ACN-EV | 84.7 +/- 2.6 | 71.5 +/- 1.6 | 94.2 +/- 2.7 | +22.7 pp |
| ECL | 18.4 +/- 0.6 | 15.5 +/- 0.2 | 15.8 +/- 0.5 | +0.3 pp |
| Solar-AL | 37.7 +/- 1.2 | 31.5 +/- 1.4 | 32.4 +/- 0.6 | +0.9 pp |

Sources:
- `paper2_STC/STC-code/results/multiseed_summary.json`
- `paper2_STC/STC-code/results/opsd_wind_kdat_opsd10_rerun.json`

Important OPSD-Wind note:
The old `multiseed_summary.json` row for OPSD-Wind KD+AT is stale because it
used a 4-node teacher cache. The valid Paper 3 value is the corrected 10-node
rerun:

```text
mean = 0.32332, std = 0.001584
```

Source: `paper2_STC/STC-code/results/opsd_wind_kdat_opsd10_rerun.json`.

### ACN-EV n=10 audit (2026-07-09) — headline CONFIRMED, not a pipeline artifact

DGX task `PROMPT_ACNEV_AUDIT_DGX.md` completed (`STC-code` commits `68b2cfc`..`16c4e57`, branch
`DGX`), auditing whether ACN-EV's task-only/KD+AT gap — the single most load-bearing number in
paper3 (feeds both r=0.987 and d=5.74) — is a pipeline provenance artifact, given the same
research line has already produced two such bugs (Chronos-2 cache misalignment, PEMS03
normalization flag) and this exact number has drifted across earlier drafts of this program.

**AA.1 cache/config audit: clean.** Cache↔student window alignment verified by explicit index
arithmetic (not assumed); no repeat of the Chronos-2 156-timestep pattern (different code path).
Normalization flag confirmed per-node, matching both the registry default and the canonical
orchestrator invocation; no repeat of the PEMS03 hardcoded-flag pattern.

**AA.2/AA.3: n=5 reproduction under current code initially drifted >1pp from the recorded means
on both conditions (task-only -1.09pp, KD+AT -1.42pp) — correctly triggered the task's STOP
rule.** Reviewed and accepted as ordinary seed variance, not a bug: task-only touches no teacher
cache at all yet moved the same direction as KD+AT, and the *gap* (the number that actually
matters) reproduced within 0.33pp. Extended to n=10 (seeds 0-9, freshly trained, zero cache
warnings across all 10 logs).

**AA.4/AA.5 statistics** (`results/acnev_audit_n10_stats.json`, methodology replicated from
`analysis/scripts/statistical_tests.py`, independently spot-checked in this session's Mac
history — mean/gap arithmetic and zero-sign-flip claim both verified against the raw
`nmae_vals` arrays):

| | n=5 (recorded, paper3-cited) | n=10 (audit) |
|---|---|---|
| Task-only mean+/-std | 71.472% +/- 1.580% | 71.023% +/- 1.742% |
| KD+AT mean+/-std | 94.194% +/- 2.677% | 93.398% +/- 3.131% |
| KD effect (gap) | +22.722 pp | +22.375 pp |
| Bootstrap 95% CI | [+20.05, +25.99] pp | [+20.28, +24.65] pp |
| Wilcoxon p (two-sided) | 0.0625 (n=5 floor) | 0.001953 (n=10 floor, significant) |
| Cohen's d (paired) | 5.741 | 6.020 |

**Verdict: CONFIRMED.** n=10 point estimate falls inside the n=5 CI, the n=10 CI nests entirely
inside it, and Cohen's d *increased* rather than shrinking toward zero — the opposite of what a
small-n-artifact explanation would predict. Combined with the clean AA.1 audit, the ACN-EV
headline is not a pipeline artifact. Manuscript primary numbers remain the recorded n=5 values
(for protocol consistency with the other 8 datasets); the n=10 audit is reported as a robustness
confirmation in `main_ijisa.tex` Section 5.7 and Threats to Validity, not as a replacement.

Artifacts: `results/acnev_audit_aa2_sanity.json`, `results/acnev_audit_n10_multiseed.json`,
`results/acnev_audit_n10_stats.json`, `scripts/acnev_audit_n10_stats.py` (all in `STC-code`).

### PEMS03 Resolution (2026-07-05, D1+D3)

Values are nMAE in percent.

| Model | nMAE | Source / status |
|---|---:|---|
| Teacher (ST-Chronos) | 14.08 | single canonical eval |
| DCRNN (Baseline) | 11.31 | exact-match confirmed under per-node norm |
| Student-MLP (Baseline/KD) | 15.01 | single-seed; not multiseed-verified in D3 |
| Student-Attn (Baseline) | 13.98 +/- 0.05 | n=5, per-node norm |
| Student-Attn (KD+AT) | 14.18 +/- 0.03 | n=5, per-node norm |
| iTransformer (2024 baseline) | 9.48 | per-node single-run rerun |
| STAEformer (2024 baseline) | 10.49 | per-node single-run rerun |
| DLinear (2024 baseline) | 12.68 | per-node single-run rerun |

Root cause: PEMS03 requires `--per-node-norm`, but the traffic multiseed runner hardcoded global normalization for pems03, so 31.18%/34.05% was a global-norm artifact rather than leakage or changed data.
Provenance: April checkpoints were restored from backups and reproduced exactly under `--per-node-norm`; a from-scratch seed-0 retrain reached 13.93%, and D3.3 established the 5-seed Student-Attn means of 13.98% +/- 0.05% and 14.18% +/- 0.03%.

DECIDED 2026-07-07: 2024 PEMS03 baselines use the D3.5 per-node reruns as
canonical for this paper. The April global-normalized runs are retained only
as provenance.

| Model | April global norm (provenance only) | Canonical per-node norm |
|---|---:|---:|
| iTransformer | 9.60 | 9.48 |
| STAEformer | 11.47 | 10.49 |
| DLinear | 12.92 | 12.68 |

Use the per-node values for protocol consistency across PEMS03 models. The
per-node rerun makes the 2024 baselines slightly stronger, so it is also
conservative for Paper 3.

### Alpha/beta sensitivity

Values are nMAE in percent.

| Dataset | alpha | beta=0.00 | beta=0.05 | beta=0.10 | beta=0.50 |
|---|---:|---:|---:|---:|---:|
| ECL | 0.1 | 15.70 | 15.62 | 15.52 | 15.61 |
| ECL | 0.5 | 15.70 | 15.70 | 15.68 | 15.67 |
| ECL | 1.0 | 15.70 | 15.69 | 15.70 | 15.68 |
| ACN-EV | 0.1 | 76.87 | 74.90 | 76.22 | 83.57 |
| ACN-EV | 0.5 | 90.92 | 94.45 | 96.20 | 101.11 |
| ACN-EV | 1.0 | 111.08 | 103.91 | 108.95 | 108.19 |

Source: `paper2_STC/STC-code/results/ab_sensitivity.json`.

Interpretation lock:
ACN-EV degradation is not explained by attention transfer alone. At beta=0 and
alpha=0.5, nMAE is still 90.92%, much worse than Student-Attn task-only at
approximately 71.5%. The failure is therefore primarily caused by teacher output
miscalibration.

## Claims Allowed in Paper 3

- KD is conditional, not universal.
- Student architecture is more reliable than teacher supervision across the
  current energy datasets.
- ACN-EV is a harmful-KD case caused mainly by teacher output miscalibration.
- ECL is a neutral-control case because the alpha/beta grid is nearly flat.
- OPSD-Wind must use the corrected 10-node teacher-cache result.

### Statistical significance tests

Computed from paired multi-seed nMAE values (n=5 per dataset).
Script: `paper3/WTF/scripts/statistical_tests.py`.
Generated: `paper3/WTF/results/statistical_tests.csv`,
           `paper3/WTF/results/statistical_tests_summary.txt`.

| Dataset | KD effect (pp) | Cohen's d | 95% Bootstrap CI (pp) | Verdict |
|---|---:|---:|---|---|
| SDWPF | -0.19 | -0.15 (negligible) | [-1.16, +0.78] | Neutral |
| OPSD-Wind | -0.15 | -0.66 (medium) | [-0.31, +0.04] | Neutral |
| ACN-EV | +22.72 | +5.74 (large) | [+20.1, +26.0] | Harmful |
| ECL | +0.25 | +0.70 (medium) | [-0.03, +0.52] | Neutral |
| Solar-AL | +0.93 | +0.66 (medium) | [-0.14, +2.03] | Neutral |
| METR-LA | -0.45 | -1.84 (large) | [-0.61, -0.25] | Small help |
| PEMS-BAY | -0.02 | -0.66 (medium) | [-0.04, +0.00] | Neutral |
| PEMS03 | +0.20 | +2.89 (large) | [+0.15, +0.26] | Small harm |
| PEMS04 | +0.17 | +0.62 (medium) | [-0.06, +0.37] | Neutral |

Sources:
- `paper2_STC/STC-code/results/multiseed_summary.json`
- `paper2_STC/STC-code/results/opsd_wind_kdat_opsd10_rerun.json`

Note: With n=5 seeds, Wilcoxon signed-rank minimum achievable p-value is 0.0625.
Cohen's d and bootstrap CIs are more informative at this sample size.
ACN-EV harmful transfer is unambiguous (d=5.74, CI does not cross zero).
METR-LA and PEMS03 also have bootstrap CIs excluding zero, but their effects
are practically tiny (-0.45 pp and +0.20 pp).

### Gate-threshold sensitivity sweep

**UPDATED 2026-07-09** (superseding the numbers below this note): DGX task `PROMPT_TRAFFIC_SEASONAL_NAIVE_DGX.md`
completed (`STC-code` commits `9ab8c7d`..`3acaeb5`, branch `DGX`) and filled in
`seasonal_naive_results.json` for the four traffic datasets (metr-la 14.65%, pems-bay 4.88%,
pems03 18.77%, pems04 19.33%). `gate_threshold_sweep.py` re-run with the now-complete 9-dataset
baseline, using the seasonal-naive ratio criterion uniformly (no more traffic sign-fallback).
Result: accuracy drops from 0.667 to **0.556** (5/9) flat across tau in [1.25, 2.5], and to
**0.444** (4/9) at tau=3.0. **PEMS03 flips from a correct call to a miss** under this criterion
(teacher/seasonal-naive ratio ~0.75, well below every tested tau, so the sweep predicts "KD
helps" when the realized effect was a small harm, +0.20pp) — it disagrees with the *main* gate
($\Delta_T^{(2)}$ at tau=0), which still correctly rejects PEMS03; the two are different rules
and this is expected, not a bug. False positives remain **zero at every tested tau** — this
headline claim survives the unification. New miss set at tau=2.0: ECL (+0.25pp), Solar-AL
(+0.93pp), PEMS04 (+0.17pp), PEMS03 (+0.20pp) — 4 misses, all small-magnitude, none large.
Separately verified: Algorithm 1's full two-condition AND-gate ($\Delta_T^{(1)}>0$ **and**
$\Delta_T^{(2)}>0$), now computable for all 9 datasets for the first time, agrees exactly with
the single-condition gate on all 9 pass/fail calls (no flips) — see inline check in this
session's history, not yet a standalone script. Manuscript (`main_ijisa.tex`) updated to match:
Table 1 (Seasonal Naive column for traffic), Table 6 + prose, Algorithm-1 framing paragraph,
Discussion "fourth case" paragraph.

**Also surfaced (2026-07-09, from `PROMPT_TRAFFIC_SEASONAL_NAIVE_DGX.md` SN.3, investigated and
ruled out as a pipeline bug)**: on 3 of 4 traffic datasets (METR-LA, PEMS-BAY, PEMS04),
seasonal-naive nMAE is *lower* than both Student-Attn variants (task-only and KD+AT); the
Teacher still clears seasonal-naive on all 4. Attributed to short-horizon traffic persistence
("predict = last window" is a strong baseline in this domain), not a normalization/split
mismatch — pipeline diffed line-by-line against `train_distill_attention.py` and found
identical (scaler, split boundary, inverse-transform, metrics function).

---

Superseded numbers (kept for provenance, do not cite):
Generated: `paper3/WTF/results/gate_threshold_sweep.csv`.
Using seasonal-naive ratios for the five energy datasets and the existing teacher-advantage fallback for four traffic datasets, thresholds tau=1.25, 1.5, 1.75, 2.0, and 2.5 all produce 6/9 correct predictions (accuracy 0.667), while tau=3.0 drops to 5/9 (accuracy 0.556).
Thus tau=2.0 is robust across the tested 1.25-2.5 plateau rather than being a uniquely tuned optimum.
The remaining misses at tau=2.0 are false negatives (ECL, Solar-AL, PEMS04), so this sweep supports a conservative teacher-quality screen but not a sufficient condition for KD success.

## Claims Not Allowed Without More Evidence

- AT-KD universally improves energy forecasting.
- Attention transfer is the main cause of all KD failures.
- `summary_table.csv` is the final source of truth for Paper 3.
- MAPE is reliable on near-zero energy targets.
- Chronos-2 will solve the teacher-quality problem without empirical gating.
- Citing pems03 31.18%/34.05% as valid Student-Attn student numbers.
- Mixing pems03 global-vs-per-node 2024 baseline numbers without an explicit protocol note.

## Known Methodology Issues — DO NOT QUOTE NUMBERS UNTIL FIXED

### Issue 1: Chronos-2 cache window mismatch (BLOCKER)

Status: 2026-05-07. Discovered while reconciling Chronos-2 KD results in
`multiseed_summary.json` against teacher-candidate diagnostics.

Cause:
- `paper2_STC/STC-code/scripts/cache_chronos2_forecasts.py` defaults to
  `--input-len 168 --output-len 12` (cache filename tag `c168` confirms this).
- `paper2_STC/STC-code/scripts/precompute_teacher.py` uses `input_len=12,
  output_len=12` consistently.
- `paper2_STC/STC-code/scripts/train_distill_attention.py` line 167 builds
  the student `SlidingWindowDataset(train_data, input_len=12, output_len=12)`.
- The `chronos2` branch (lines 197-204) loads teacher forecasts and pairs them
  with student windows by index (`min_n` truncation), without any timestamp
  alignment. The script prints a `WARNING: train cache windows mismatch`
  message but proceeds.

Effect:
- For every index `k`, student is trained to match Chronos-2 prediction for
  target window `[k+168 : k+180]` while its own target is
  `[k+12 : k+24]`. The supervision signal is offset by 156 timesteps.
- For ECL (hourly), this is a 6.5-day offset, which is catastrophic given
  strong daily/weekly periodicity. ECL Chronos-2 KD nMAE reaches 71.84%
  while the Chronos-2 default teacher itself reaches 6.06% on the same
  dataset.
- For ACN-EV (5 minute), 156 timesteps = 13 hours. For SDWPF/Solar-AL
  (10 minute), 156 timesteps = 26 hours.

Affected artifacts (treat as INVALID until rerun):
- `paper3/multiseed_summary.json`, key `attn_chronos2` for every dataset.
- `paper3/results_ecl_mse_chronos2.json`.
- `paper3/results_ecl_alpha_0.3.json`.
- `paper3/kd_vs_baseline_summary.json` (settings: `loss=mse, alpha=0.3,
  epochs=30, teacher=chronos2`).

Unaffected artifacts (still valid):
- `paper3/WTF/results/chronos2_teacher_candidates.csv` — pure inference of
  Chronos-2 default predict on original-scale data, no student training
  pipeline involvement.
- All ST-Chronos KD+AT results in `multiseed_summary.json`, because the
  ST-Chronos cache uses `input_len=12` matching the student.

Required fix before re-run:
- Option A (preferred): regenerate Chronos-2 cache with
  `--input-len 12 --output-len 12` so that cache windows align with student
  windows by index.
- Option B: modify `train_distill_attention.py` chronos2 branch to extract
  the last 12 timesteps of each 168-context window and verify timestamp
  alignment. Higher risk of subtle bugs.

After fix, re-run Chronos-2 distillation with at least 3 seeds per dataset
for ACN-EV, ECL, OPSD-Wind, SDWPF, Solar-AL, and update Paper 3 only after
verifying the warning line `train cache windows mismatch` no longer prints.

### Issue 2: OPSD-Wind ST-Chronos KD+AT row in `multiseed_summary.json` is stale

The values `[0.3616, 0.3711, 0.3661, 0.3664, 0.3659]` (mean 36.62%) under
`opsd-wind.attn_kdat` come from the broken 4-node cache. The corrected
10-node mean is 32.33% per `opsd_wind_kdat_opsd10_rerun.json`. Paper 3
Table 3 already uses the corrected value, but `multiseed_summary.json` and
`gate_evidence.csv` both need to be re-emitted from the corrected source so
that any downstream re-analysis gets the right numbers.

### Issue 3: Traffic multi-seed gap

`multiseed_summary.json` traffic rows are partial:
- `metr-la`: baseline n=2, KD+AT n=1
- `pems-bay`: baseline n=2, KD+AT n=2
- `pems03`: baseline n=2, KD+AT n=2
- `pems04`: baseline n=2, KD+AT n=1

Cross-domain claim in the manuscript requires expansion to n=5 per cell
before the MLJ submission. Already flagged in Threats to Validity.

---

### 2026-07-04 DGX run — Issues 1-3 resolved, gate artifacts re-emitted, new staleness found

Ran on DGX (STC-code branch `DGX`, commit range e1f46e7..6ecf679; paper3 branch `DGX`,
commit 55ad05f):

- **Issue 1** (cache misalignment): regenerated Chronos-2 cache with
  `--input-len 12 --output-len 12` (tag `c12`) for acn-ev/ecl/opsd-wind/sdwpf/solar-al.
  Verified the `train cache windows mismatch` warning no longer prints. Ran KD probes
  (3-5 seeds per dataset) from the aligned cache — ACN-EV KD-from-Chronos2-c12 beats the
  task-only baseline (66.7-69.4% vs 71.5% nMAE); no rescue effect on ECL or the energy
  datasets. Full numbers in STC-code `RESULTS.md` (A1.1-A1.3).
- **Issue 2** (OPSD-Wind stale KD+AT row): confirmed already corrected in
  `multiseed_summary.json` (32.33% from the 10-node rerun); re-verified this is what
  `gate_evidence.csv` now reflects.
- **Issue 3** (traffic multi-seed gap): completed all 8 traffic cells to n=5
  (STC-code `RESULTS.md` A2.5/A2.6).
- Re-ran `WTF/scripts/build_mlj_artifacts.py` to re-emit `gate_evidence.csv` and
  `summary_stats.txt` from the updated `multiseed_summary.json`.

**A2.7 audit trace, now superseded by the 2026-07-05 D1+D3 resolution above**:
`build_mlj_artifacts.py`'s
`STUDENT_TASK_NMAE`/`STUDENT_KD_NMAE` were hardcoded point-in-time dicts, not read from
`multiseed_summary.json`. Most entries matched, but **pems03 was stale** — hardcoded at
13.95%/14.18% (task/kd), traced to an old single-seed `results_pems03.json`, instead of the
then-current 5-seed multiseed file (31.18%/34.05%). Fixed by making the script load these two
dicts from `multiseed_summary.json` at runtime instead of hardcoding them (see
`WTF/scripts/build_mlj_artifacts.py` diff). After D2.2/D3.6 regeneration, the current
gate-evidence picture is: Spearman rho=0.733 (p=0.0246), Pearson r=0.987 (p=0.0000), and
"gate-pass but KD-not-helped" rows = 2 (ECL and PEMS04); pems03 is no longer a gate-pass
counterexample.

**Supersession note (2026-07-05, D1+D3)**: the A2.7 interpretation above is obsolete for
pems03. The 31.18%/34.05% values are the confirmed global-norm artifact, not the correction;
the canonical Student-Attn Base/KD+AT multiseed values are 13.98% +/- 0.05% and
14.18% +/- 0.03%.

---

### 2026-07-05 DGX run — A3: Moirai/TimesFM zero-shot teacher-candidates completed (all 5 energy datasets, full scale)

Optional subtask. Ran `WTF/scripts/evaluate_moirai.py` / `evaluate_timesfm.py` (context=12,
horizon=12, 1000 windows) against `/workspace/STC-code` data for all 5 energy/EV datasets.
Filled gaps: moirai sdwpf/ecl/solar-al were missing; timesfm sdwpf/solar-al were missing;
timesfm ecl and timesfm opsd-wind existed but were 1-window smoke tests, not real evaluations
(re-ran both at the full 1000 windows — nMAE moved from 38.47%->43.20% for ecl and from
10.52%->22.77% for opsd-wind, i.e. the old 1-window numbers were not representative).

Note on cost: TimesFM is far slower than Moirai on this box at these dataset sizes (e.g.
sdwpf/134 nodes: Moirai ~23 min vs TimesFM ~2.5h; ecl/370 nodes: TimesFM ~7h). Moirai scales
much better with node count.

**Zero-shot nMAE (%), context=12, horizon=12, 1000 windows, all 5 energy datasets**:

| Dataset | Moirai-1.0-R-base | TimesFM-2.5-200M | Chronos2 (c12, from A1.4) |
|---|---|---|---|
| sdwpf | 30.82 | 26.14 | 30.96 |
| opsd-wind | 28.58 | 22.77 | 26.18 |
| acn-ev | 42.39 | 36.63 | 29.00 |
| ecl | 46.32 | 43.20 | 28.92 |
| solar-al | 56.77 | 41.89 | 43.82 |

Result files: `WTF/results/{moirai,timesfm}_<dataset>.json`, cached soft targets under
`WTF/results/rescue_cache/`. Scientific interpretation (e.g. whether either candidate is a
better teacher than Chronos-2) is left to the Mac session, per protocol.
