#!/usr/bin/env python3
"""AA.4: n=10 statistics for the ACN-EV audit (task-only vs KD+AT).

Methodology replicated from paper3/WTF/scripts/statistical_tests.py
(read-only reference; that script is not run from here) against
results/acnev_audit_n10_multiseed.json.

Output: results/acnev_audit_n10_stats.json
"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root: STC-code/
IN_PATH = os.path.join(BASE_DIR, "results", "acnev_audit_n10_multiseed.json")
OUT_PATH = os.path.join(BASE_DIR, "results", "acnev_audit_n10_stats.json")

# Recorded 5-seed (seeds 0-4) values from results/multiseed_summary.json, for reference.
OLD_TASK_ONLY = np.array([0.7122, 0.7323, 0.7053, 0.6949, 0.7289])
OLD_KDAT = np.array([0.9211, 0.9178, 0.9422, 0.9849, 0.9437])


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    diff = x - y
    return float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 0 else 0.0


def paired_bootstrap_ci(x, y, n_boot=10000, alpha=0.05, seed=42):
    rng = np.random.default_rng(seed)
    n = len(x)
    diff = x - y
    boot_means = np.array([np.mean(rng.choice(diff, size=n, replace=True)) for _ in range(n_boot)])
    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(np.mean(diff)), ci_lower, ci_upper


def d_label(d):
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    if abs_d < 0.5:
        return "small"
    if abs_d < 0.8:
        return "medium"
    return "large"


def main():
    with open(IN_PATH) as f:
        data = json.load(f)
    task_vals = np.array(data["attn_baseline"]["nmae_vals"])
    kd_vals = np.array(data["attn_kdat"]["nmae_vals"])
    n = len(task_vals)
    assert n == 10 and len(kd_vals) == 10

    diff = kd_vals - task_vals
    stat, p_value = wilcoxon(diff, alternative="two-sided")
    d = cohens_d(kd_vals, task_vals)
    mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(kd_vals, task_vals)

    old_diff = OLD_KDAT - OLD_TASK_ONLY
    old_stat, old_p = wilcoxon(old_diff, alternative="two-sided")
    old_d = cohens_d(OLD_KDAT, OLD_TASK_ONLY)
    old_mean_diff, old_ci_lo, old_ci_hi = paired_bootstrap_ci(OLD_KDAT, OLD_TASK_ONLY)

    result = {
        "task": "AA.4 n=10 statistics (ACN-EV), methodology replicated from paper3/WTF/scripts/statistical_tests.py",
        "n": n,
        "task_only_mean": float(np.mean(task_vals)),
        "task_only_std_ddof1": float(np.std(task_vals, ddof=1)),
        "kdat_mean": float(np.mean(kd_vals)),
        "kdat_std_ddof1": float(np.std(kd_vals, ddof=1)),
        "kd_effect_pp": mean_diff * 100,
        "bootstrap_95ci_pp": [ci_lo * 100, ci_hi * 100],
        "bootstrap_n_resamples": 10000,
        "wilcoxon_stat": float(stat),
        "wilcoxon_p_value": float(p_value),
        "wilcoxon_p_floor_n10": 2 / (2 ** 10),
        "cohens_d_paired": d,
        "cohens_d_magnitude": d_label(d),
        "comparison_to_old_5seed_n5": {
            "old_task_only_mean": float(np.mean(OLD_TASK_ONLY)),
            "old_kdat_mean": float(np.mean(OLD_KDAT)),
            "old_kd_effect_pp": old_mean_diff * 100,
            "old_bootstrap_95ci_pp": [old_ci_lo * 100, old_ci_hi * 100],
            "old_wilcoxon_stat": float(old_stat),
            "old_wilcoxon_p_value": float(old_p),
            "old_cohens_d_paired": old_d,
        },
    }

    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
