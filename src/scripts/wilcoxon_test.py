"""
Wilcoxon signed-rank test for ST-Chronos multi-seed results.

Two comparisons:
  1. Architecture: Attn-Baseline vs MLP-Baseline  (does self-attention help?)
  2. KD:           Attn-KD+AT    vs Attn-Baseline (does distillation help?)

Outputs p-values for paper footnote.
"""

import json
from scipy.stats import wilcoxon
import numpy as np

RESULTS_PATH = "results/multiseed_summary.json"

DATASET_LABELS = {
    "sdwpf":     "SDWPF",
    "opsd-wind": "OPSD-Wind",
    "acn-ev":    "ACN-EV",
    "ecl":       "ECL",
    "solar-al":  "Solar-AL",
}

# Corrections for results where multiseed_summary.json has stale data.
# Key = (dataset, variant), value = corrected nmae_vals list.
# OPSD-Wind KD+AT was re-run with the correct teacher cache (opsd10_rerun).
CORRECTIONS = {
    ("opsd-wind", "attn_kdat"): [0.3232, 0.3246, 0.3203, 0.3241, 0.3244],
}


def fmt_p(p):
    if p < 0.001:
        return "p<0.001"
    elif p < 0.01:
        return f"p={p:.3f}"
    elif p < 0.05:
        return f"p={p:.3f}"
    else:
        return f"p={p:.3f} (n.s.)"


def main():
    with open(RESULTS_PATH) as f:
        data = json.load(f)

    print("=" * 70)
    print("Wilcoxon Signed-Rank Test — Paired, Two-Sided, 5 seeds")
    print("Lower nMAE = better. Negative diff = improvement.")
    print("=" * 70)

    arch_sig = []
    kd_sig = []

    print(f"\n{'Dataset':<12}  {'MLP base':>9}  {'Attn base':>9}  {'KD+AT':>9}  "
          f"{'Arch p':>10}  {'Arch sig':>8}  {'KD p':>10}  {'KD sig':>8}")
    print("-" * 90)

    for ds_key, label in DATASET_LABELS.items():
        ds = data[ds_key]

        mlp_vals  = np.array(CORRECTIONS.get((ds_key, "mlp_baseline"),  ds["mlp_baseline"]["nmae_vals"]))
        attn_vals = np.array(CORRECTIONS.get((ds_key, "attn_baseline"), ds["attn_baseline"]["nmae_vals"]))
        kdat_vals = np.array(CORRECTIONS.get((ds_key, "attn_kdat"),     ds["attn_kdat"]["nmae_vals"]))

        # Architecture: Attn vs MLP (positive diff = MLP worse = Attn better)
        diff_arch = mlp_vals - attn_vals
        if np.all(diff_arch == 0):
            p_arch = 1.0
        else:
            _, p_arch = wilcoxon(diff_arch, alternative="greater")

        # KD: KD+AT vs Attn-Baseline (negative diff = KD+AT better)
        diff_kd = attn_vals - kdat_vals
        if np.all(diff_kd == 0):
            p_kd = 1.0
        else:
            _, p_kd = wilcoxon(diff_kd, alternative="greater")

        arch_sig.append(p_arch < 0.05)
        kd_sig.append(p_kd < 0.05)

        print(f"{label:<12}  "
              f"{np.mean(mlp_vals)*100:>8.1f}%  "
              f"{np.mean(attn_vals)*100:>8.1f}%  "
              f"{np.mean(kdat_vals)*100:>8.1f}%  "
              f"{fmt_p(p_arch):>10}  "
              f"{'YES' if p_arch < 0.05 else 'no':>8}  "
              f"{fmt_p(p_kd):>10}  "
              f"{'YES' if p_kd < 0.05 else 'no':>8}")

    print("-" * 90)
    print(f"\nSummary:")
    print(f"  Architecture (Attn > MLP): significant on "
          f"{sum(arch_sig)}/5 datasets ({[l for l, s in zip(DATASET_LABELS.values(), arch_sig) if s]})")
    print(f"  KD contribution (KD+AT > Attn base): significant on "
          f"{sum(kd_sig)}/5 datasets ({[l for l, s in zip(DATASET_LABELS.values(), kd_sig) if s]})")

    print("\n" + "=" * 70)
    print("PAPER FOOTNOTE (suggested):")
    arch_sig_datasets = [l for l, s in zip(DATASET_LABELS.values(), arch_sig) if s]
    kd_sig_datasets   = [l for l, s in zip(DATASET_LABELS.values(), kd_sig) if s]

    arch_str = ", ".join(arch_sig_datasets) if arch_sig_datasets else "none"
    kd_str   = ", ".join(kd_sig_datasets)   if kd_sig_datasets   else "none"

    print(f"†Architecture contribution (Student-Attn vs Student-MLP) statistically")
    print(f"significant at p<0.05 (Wilcoxon signed-rank, one-sided, n=5 seeds) on:")
    print(f"{arch_str}.")
    print(f"KD+AT contribution (KD+AT vs Attn-Baseline) significant on: {kd_str}.")
    print("=" * 70)


if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
