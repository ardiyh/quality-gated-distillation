# RTX task — escalation-probe grid for QGD (Paper 3)

Copy the block below to the agent on the RTX machine. DGX is down; this is the
only GPU work Paper 3 still needs.

---

## Why this run exists

The QGD protocol (Algorithm 1) says: when the gate passes, run an **output-only
probe** first (`alpha > 0, beta = 0`), and enable attention transfer only if
the probe does not degrade validation accuracy. An external review found that
this branch is **specified but never exercised** — every reported KD number is
KD+AT with both terms on. For a methods journal that is the difference between
major revision and reject, so we need the probe outcome for every dataset the
gate passes.

Five datasets pass the gate: ECL, METR-LA, PEMS-BAY, PEMS04, OPSD-Wind.
`artifacts/rev1_batchC.json` already has the `beta=0` column for **ECL** and
**METR-LA** (and for ACN-EV and PEMS03, which fail the gate). Missing:

**OPSD-Wind, PEMS-BAY, PEMS04.**

Do not rerun anything that already exists. This task is exactly those three.

## Scope

27 runs: 3 datasets x `alpha` in {0.1, 0.5, 1.0} x 3 seeds {0,1,2}, all at
`beta = 0`.

| Dataset | per-node norm | measured s/run | 9 runs |
|---|---|---:|---:|
| PEMS-BAY | no | 505 (batchG) | ~1.3 GPU-h |
| PEMS04 | no | 159 (batchG) | ~0.4 GPU-h |
| OPSD-Wind | **yes** | not measured, 10 nodes so expect fast | ~0.3 GPU-h est. |

Budget ~2 GPU-hours total. If anything projects past 6 hours, stop and report
rather than pushing through.

## Before you start — verify, do not assume

1. Repo present and current: `paper3_QGD/QGD-code`, and
   `src/scripts/train_distill_attention.py` exists.
2. Teacher caches for these three datasets exist and are the **post-graphfix**
   ones. OPSD-Wind's cache was regenerated 2026-07-27 from the retrained
   teacher with `per-node-norm=True`. Record each cache file's path, size and
   mtime **before** the first run and **after** the last, and confirm mtime is
   unchanged across the whole session. A mid-run regeneration silently
   invalidates the comparison — this exact failure has already bitten this
   project once.
3. `nvidia-smi` shows the GPU idle before launch.
4. Confirm the matched config is still the hardcoded default in
   `train_distill_attention.py`: `ReduceLROnPlateau` scheduler present,
   early-stopping patience 10. It is not a CLI flag. Read the source and say
   what you saw.

## Commands

Run sequentially on one GPU. `--no-compile` is required: a compiled run has
previously hung on DataLoader-worker teardown.

```bash
cd <DISSERTATION_ROOT>/paper3_QGD/QGD-code

# PEMS-BAY and PEMS04: global normalization (no --per-node-norm)
for DS in pems-bay pems04; do
  for A in 0.1 0.5 1.0; do
    for S in 0 1 2; do
      python src/scripts/train_distill_attention.py \
        --dataset "$DS" --alpha "$A" --beta 0.0 --seed "$S" \
        --no-compile \
        --checkpoint-tag "probe_a${A}_b0_seed${S}" \
        2>&1 | tee "logs/probe_${DS}_a${A}_b0_seed${S}.log"
    done
  done
done

# OPSD-Wind: per-node normalization (REQUIRED — its 10 regions differ in scale)
for A in 0.1 0.5 1.0; do
  for S in 0 1 2; do
    python src/scripts/train_distill_attention.py \
      --dataset opsd-wind --alpha "$A" --beta 0.0 --seed "$S" \
      --per-node-norm --no-compile \
      --checkpoint-tag "probe_a${A}_b0_seed${S}" \
      2>&1 | tee "logs/probe_opsd-wind_a${A}_b0_seed${S}.log"
  done
done
```

Create `logs/` first if it does not exist.

## Watch for

- Any `cache windows mismatch` warning: **treat as fatal**, stop, report. Do not
  let a run finish past it. The teacher cache context length must equal the
  student's 12-step input.
- `per_node_norm` assertion failures on OPSD-Wind.
- Any run whose wall clock deviates more than ~3x from the table above; that
  usually means the wrong graph or the wrong cache was loaded.

## Report back

Write `artifacts/rev1_batchH.json` with, per (dataset, alpha, seed):

- test-split nMAE, plus the 3-seed mean and std per (dataset, alpha) cell
- wall clock seconds
- the `per_node_norm` flag actually applied
- the teacher-cache path and its mtime at load time

Plus, at the top level:

- `cache_mtime_before` / `cache_mtime_after` per dataset, and whether they match
- the matched-config source read from step 4 above, quoted
- any run that failed, with the reason — do not silently drop it

Then state, for each of the three datasets, the single number we actually need:
**does the output-only probe at `alpha = 0.5, beta = 0` degrade test nMAE
relative to the existing matched-config task-only baseline?** Task-only
baselines are the `student_attention_baseline_<ds>_rev1parity_seed{0-4}`
checkpoints already on disk; do not retrain them.

For reference, the matched-config task-only test means are OPSD-Wind 32.40,
PEMS-BAY 5.75, PEMS04 19.48 (nMAE %).

## What this feeds

A small table in the manuscript: for each gate-passing dataset, the probe
result and the escalation decision (`escalate to beta > 0` or `revert to
task-only`). That closes the one branch of Algorithm 1 that currently has no
evidence behind it.
