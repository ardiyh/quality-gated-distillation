"""
Aggregate multi-seed training results into multiseed_summary.json.

Base behavior: parses /tmp/multiseed_<variant>_<dataset>_seed<N>.log for nMAE
values and computes mean +/- std per (dataset, variant) pair, for the 5
energy/EV datasets. Since /tmp logs are ephemeral and may already be gone by
the time this is re-run, any (dataset, variant) cell with no fresh logs found
falls back to whatever is already recorded in the existing multiseed_summary.json
rather than being wiped out.

On top of that base pass, this script applies three targeted updates (A2.6):
  (a) opsd-wind attn_kdat is always sourced from the dedicated 10-node rerun
      file (results/opsd_wind_kdat_opsd10_rerun.json), since the old 4-node
      teacher cache was stale.
  (b) Traffic datasets (metr-la, pems-bay, pems03, pems04) attn_baseline/attn_kdat
      are completed to n=5 by merging existing recorded nmae_vals with the new
      seeds in results/a2_5_traffic_seed_completion.json.
  (c) The stale attn_chronos2 key (single-seed probe from the old misaligned
      c168 cache) is replaced with an aggregate over the new aligned c12 KD
      probes (results/a1_2_rescue_probes_raw.json for acn-ev/ecl,
      results/a1_3_energy_expansion_raw.json for sdwpf/opsd-wind/solar-al),
      using alpha=0.5 as the representative value (repo-wide default KD alpha).
      For acn-ev/ecl, the alpha=0.1 sweep is also kept under attn_chronos2_c12_a01.
"""
import re
import json
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

DATASETS = ["sdwpf", "opsd-wind", "acn-ev", "ecl", "solar-al"]
VARIANTS = {
    "attn_baseline": "Student-Attn (Baseline)",
    "attn_kdat":     "Student-Attn (KD+AT)",
    "mlp_baseline":  "Student-MLP (Baseline)",
}
SEEDS = [0, 1, 2, 3, 4]

TRAFFIC_DATASETS = ["metr-la", "pems-bay", "pems03", "pems04"]
TRAFFIC_VARIANTS = {
    "attn_baseline": "Student-Attn (Baseline)",
    "attn_kdat":     "Student-Attn (KD+AT)",
    "mlp_baseline":  "Student-MLP (Baseline)",
}


def parse_nmae_from_log(logfile):
    """Extract the last nMAE value from a training log."""
    try:
        with open(logfile) as f:
            content = f.read()
        matches = re.findall(r'nMAE:\s+([\d.]+)', content)
        if matches:
            return float(matches[-1])
    except FileNotFoundError:
        pass
    return None


def load_base():
    path = os.path.join(RESULTS_DIR, "multiseed_summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


base = load_base()
results = {}
missing = []

# --- Pass 1: energy/EV datasets, log-based with fallback to existing base ---
for ds in DATASETS:
    results[ds] = {}
    ds_key = ds.replace("-", "")
    for vkey, vname in VARIANTS.items():
        nmae_vals = []
        for seed in SEEDS:
            logfile = f"/tmp/multiseed_{vkey}_{ds_key}_seed{seed}.log"
            val = parse_nmae_from_log(logfile)
            if val is not None:
                nmae_vals.append(val)
            else:
                missing.append(f"{vkey}/{ds}/seed{seed}")

        if nmae_vals:
            results[ds][vkey] = {
                "model": vname,
                "nmae_vals": nmae_vals,
                "mean": float(np.mean(nmae_vals)),
                "std":  float(np.std(nmae_vals, ddof=1) if len(nmae_vals) > 1 else 0.0),
                "n":    len(nmae_vals),
            }
        elif ds in base and vkey in base[ds] and "nmae_vals" in base[ds][vkey]:
            # No fresh /tmp logs (ephemeral, already cleared) -- keep existing.
            results[ds][vkey] = base[ds][vkey]
        else:
            results[ds][vkey] = {"model": vname, "error": "no logs found"}

# --- (a) opsd-wind attn_kdat: always source from the 10-node rerun file ---
rerun_path = os.path.join(RESULTS_DIR, "opsd_wind_kdat_opsd10_rerun.json")
if os.path.exists(rerun_path):
    with open(rerun_path) as f:
        rerun = json.load(f)
    results["opsd-wind"]["attn_kdat"] = {
        "model": "Student-Attn (KD+AT)",
        "nmae_vals": rerun["values"],
        "mean": rerun["mean"],
        "std": rerun["std"],
        "n": rerun["n"],
        "_source": "opsd_wind_kdat_opsd10_rerun.json (10-node teacher cache; old 4-node cache was stale)",
    }

# --- (b) traffic datasets: merge existing nmae_vals with new A2.5 seeds ---
a2_5_path = os.path.join(RESULTS_DIR, "a2_5_traffic_seed_completion.json")
new_traffic = json.load(open(a2_5_path)) if os.path.exists(a2_5_path) else []

for ds in TRAFFIC_DATASETS:
    results[ds] = {}
    for vkey, vname in TRAFFIC_VARIANTS.items():
        existing = base.get(ds, {}).get(vkey, {})
        existing_vals = list(existing.get("nmae_vals", []))
        new_vals = [r["nmae"] for r in new_traffic if r["dataset"] == ds and r["variant"] == vkey]
        # existing_vals may already include these same new_vals from a prior run of this
        # script (base is the live, already-merged multiseed_summary.json) -- drop one
        # matching occurrence per new value first so re-running stays idempotent instead
        # of re-appending duplicates on top (see RESULTS.md A2.8 non-idempotency note).
        remaining_existing = list(existing_vals)
        for v in new_vals:
            if v in remaining_existing:
                remaining_existing.remove(v)
        all_vals = remaining_existing + new_vals
        if all_vals:
            results[ds][vkey] = {
                "model": vname,
                "nmae_vals": all_vals,
                "mean": float(np.mean(all_vals)),
                "std": float(np.std(all_vals, ddof=1) if len(all_vals) > 1 else 0.0),
                "n": len(all_vals),
            }
        else:
            results[ds][vkey] = {"model": vname, "error": "no data found"}

# --- (d) pems03 attn_baseline/attn_kdat: replace with D3.3 --per-node-norm rerun ---
# The (b) merge above is wrong for pems03 specifically: its pre-existing base values
# (31.18%/34.05%) are the D1.6-identified global-norm artifact, not legitimate seeds to
# merge with. Fully replace (not merge) with the 5-seed per-node-norm rerun (verdict D1/D3).
d3_pems03_path = os.path.join(RESULTS_DIR, "d3_pems03_pernode_multiseed.json")
if os.path.exists(d3_pems03_path):
    d3_pems03 = json.load(open(d3_pems03_path))
    for vkey, vname in TRAFFIC_VARIANTS.items():
        vals = [r["nmae"] for r in d3_pems03 if r["variant"] == vkey and r.get("ok", True)]
        if vals:
            results["pems03"][vkey] = {
                "model": vname,
                "nmae_vals": vals,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                "n": len(vals),
                "_source": "d3_pems03_pernode_multiseed.json (--per-node-norm rerun; "
                           "replaces the global-norm artifact per D1.6 verdict)",
            }

# --- (c) replace stale attn_chronos2 (c168) with new aligned c12 aggregate ---
a1_2_path = os.path.join(RESULTS_DIR, "a1_2_rescue_probes_raw.json")
a1_3_path = os.path.join(RESULTS_DIR, "a1_3_energy_expansion_raw.json")
chronos2_raw = []
if os.path.exists(a1_2_path):
    chronos2_raw += json.load(open(a1_2_path))
if os.path.exists(a1_3_path):
    chronos2_raw += json.load(open(a1_3_path))

CHRONOS2_C12_DATASETS = ["sdwpf", "opsd-wind", "acn-ev", "ecl", "solar-al"]
for ds in CHRONOS2_C12_DATASETS:
    vals_a05 = [r["metrics"]["nmae"] for r in chronos2_raw if r["dataset"] == ds and r["alpha"] == 0.5 and r.get("ok", True)]
    if vals_a05:
        results[ds]["attn_chronos2"] = {
            "model": "Student-Attn (KD, teacher=Chronos2-c12)",
            "nmae_vals": vals_a05,
            "mean": float(np.mean(vals_a05)),
            "std": float(np.std(vals_a05, ddof=1) if len(vals_a05) > 1 else 0.0),
            "n": len(vals_a05),
            "alpha": 0.5,
            "_source": "a1_2/a1_3 rescue probes, Chronos2 c12 aligned cache (replaces stale single-seed c168 probe)",
        }
    vals_a01 = [r["metrics"]["nmae"] for r in chronos2_raw if r["dataset"] == ds and r["alpha"] == 0.1 and r.get("ok", True)]
    if vals_a01:
        results[ds]["attn_chronos2_c12_a01"] = {
            "model": "Student-Attn (KD, teacher=Chronos2-c12, alpha=0.1)",
            "nmae_vals": vals_a01,
            "mean": float(np.mean(vals_a01)),
            "std": float(np.std(vals_a01, ddof=1) if len(vals_a01) > 1 else 0.0),
            "n": len(vals_a01),
            "alpha": 0.1,
            "_source": "a1_2 rescue probes, Chronos2 c12 aligned cache, alpha=0.1 sweep",
        }

# Save JSON
out_path = os.path.join(RESULTS_DIR, "multiseed_summary.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved: {out_path}")

# Print table
ALL_DATASETS = DATASETS + TRAFFIC_DATASETS
print("\n=== Multi-Seed Stability Summary (nMAE) ===\n")
print(f"{'Dataset':<12} {'Attn-Baseline':>20} {'Attn-KD+AT':>20} {'KD delta':>15} {'Sig?':>6}")
print("-" * 80)
for ds in ALL_DATASETS:
    r = results[ds]
    b = r.get("attn_baseline", {})
    k = r.get("attn_kdat", {})
    if "mean" in b and "mean" in k:
        b_mean, b_std = b["mean"] * 100, b["std"] * 100
        k_mean, k_std = k["mean"] * 100, k["std"] * 100
        delta_mean = k_mean - b_mean
        delta_std = np.sqrt(b_std**2 + k_std**2)
        significant = "YES" if abs(delta_mean) > 2 * delta_std else "NO"
        print(f"{ds:<12} {b_mean:>7.1f} +/- {b_std:.1f}%  {k_mean:>7.1f} +/- {k_std:.1f}%  "
              f"{delta_mean:>+6.1f} +/- {delta_std:.1f}%  {significant:>4}  (n_b={b.get('n')}, n_k={k.get('n')})")
    else:
        print(f"{ds:<12}  {'MISSING':>20} {'MISSING':>20}")

print()
print(f"{'Dataset':<12} {'MLP-Baseline':>20}")
print("-" * 40)
for ds in DATASETS:
    m = results[ds].get("mlp_baseline", {})
    if "mean" in m:
        print(f"{ds:<12} {m['mean']*100:>7.1f} +/- {m['std']*100:.1f}%")
    else:
        print(f"{ds:<12}  MISSING")

print()
print(f"{'Dataset':<12} {'Chronos2-c12 KD (a=0.5)':>25}")
print("-" * 45)
for ds in CHRONOS2_C12_DATASETS:
    c = results[ds].get("attn_chronos2", {})
    if "mean" in c:
        print(f"{ds:<12} {c['mean']*100:>7.2f} +/- {c['std']*100:.2f}%  (n={c['n']})")
    else:
        print(f"{ds:<12}  MISSING")

if missing:
    print(f"\nNote: {len(missing)} /tmp log(s) not found for the energy/EV pass "
          f"(expected -- /tmp is ephemeral; existing recorded values were kept where available).")
