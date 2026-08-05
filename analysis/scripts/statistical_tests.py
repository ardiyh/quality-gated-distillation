#!/usr/bin/env python3
"""Statistical significance tests for Paper 3.

Computes paired Wilcoxon signed-rank tests and Cohen's d effect sizes
between Student-Attn task-only and Student-Attn KD+AT on the energy
and traffic datasets, using existing multi-seed nMAE values.

Output:
    paper3/analysis/results/statistical_tests.csv
    paper3/analysis/results/statistical_tests_summary.txt
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = SCRIPT_DIR.parent
PAPER3_DIR = ANALYSIS_DIR.parent
ROOT_DIR = PAPER3_DIR.parent


def resolve_paper2_results() -> Path:
    candidates = []
    if os.environ.get("PAPER2_RESULTS_DIR"):
        candidates.append(Path(os.environ["PAPER2_RESULTS_DIR"]).expanduser())
    candidates.extend(
        [
            ROOT_DIR / "paper2_STC" / "STC-code" / "results",
            ROOT_DIR / "STC-code" / "results",
            Path("/workspace/STC-code/results"),
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    searched = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(f"Could not locate Paper 2 results directory. Searched:\n{searched}")


PAPER2_RESULTS = resolve_paper2_results()
OUT_DIR = ANALYSIS_DIR / "results"

ENERGY_DATASETS = ["sdwpf", "opsd-wind", "acn-ev", "ecl", "solar-al"]
TRAFFIC_DATASETS = ["metr-la", "pems-bay", "pems03", "pems04"]
DATASETS = ENERGY_DATASETS + TRAFFIC_DATASETS


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cohen's d for paired samples."""
    diff = x - y
    return float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 0 else 0.0


def paired_bootstrap_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    """Bootstrap CI for mean(x - y). Returns (mean_diff, ci_lower, ci_upper)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    diff = x - y
    boot_means = np.array([np.mean(rng.choice(diff, size=n, replace=True)) for _ in range(n_boot)])
    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(np.mean(diff)), ci_lower, ci_upper


def interpret_effect(mean_diff: float, p_value: float, ci_lo: float, ci_hi: float) -> str:
    """Interpret the KD effect using Wilcoxon first, then bootstrap CI."""
    if p_value < 0.05:
        if mean_diff > 0:
            return "KD significantly HARMS student"
        return "KD significantly HELPS student"

    if ci_lo > 0 or ci_hi < 0:
        if mean_diff > 0:
            return f"Bootstrap CI excludes zero; KD HARMS student (Wilcoxon p={p_value:.4f})"
        return f"Bootstrap CI excludes zero; KD HELPS student (Wilcoxon p={p_value:.4f})"

    return "No significant difference"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    multiseed = load_json(PAPER2_RESULTS / "multiseed_summary.json")
    opsd_rerun = load_json(PAPER2_RESULTS / "opsd_wind_kdat_opsd10_rerun.json")

    rows = []
    lines = [
        "Paper 3 Statistical Tests",
        "=" * 40,
        "",
        "Test: Paired Wilcoxon signed-rank (two-sided)",
        "Effect size: Cohen's d on paired differences",
        "Bootstrap: 10,000 resamples, 95% CI",
        "",
    ]

    for dataset in DATASETS:
        data = multiseed[dataset]
        task_vals = np.array(data["attn_baseline"]["nmae_vals"])

        # Use corrected OPSD-Wind KD+AT values
        if dataset == "opsd-wind":
            kd_vals = np.array(opsd_rerun["values"])
        else:
            kd_vals = np.array(data["attn_kdat"]["nmae_vals"])

        # Wilcoxon signed-rank test
        diff = kd_vals - task_vals
        try:
            stat, p_value = wilcoxon(diff, alternative="two-sided")
        except ValueError:
            # All differences are zero
            stat, p_value = 0.0, 1.0

        # Effect size
        d = cohens_d(kd_vals, task_vals)

        # Bootstrap CI for the KD effect (kd - task, so positive = KD is worse)
        mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(kd_vals, task_vals)

        interpretation = interpret_effect(mean_diff, p_value, ci_lo, ci_hi)

        # Effect size magnitude
        abs_d = abs(d)
        if abs_d < 0.2:
            d_label = "negligible"
        elif abs_d < 0.5:
            d_label = "small"
        elif abs_d < 0.8:
            d_label = "medium"
        else:
            d_label = "large"

        row = {
            "dataset": dataset,
            "n_seeds": len(task_vals),
            "task_mean": f"{np.mean(task_vals):.4f}",
            "kd_mean": f"{np.mean(kd_vals):.4f}",
            "kd_effect_pp": f"{mean_diff * 100:+.2f}",
            "wilcoxon_stat": f"{stat:.1f}",
            "p_value": f"{p_value:.4f}",
            "significant": "Yes" if p_value < 0.05 else "No",
            "cohens_d": f"{d:.3f}",
            "effect_magnitude": d_label,
            "bootstrap_ci_lo": f"{ci_lo * 100:+.2f}",
            "bootstrap_ci_hi": f"{ci_hi * 100:+.2f}",
            "interpretation": interpretation,
        }
        rows.append(row)

        lines.append(f"--- {dataset.upper()} ---")
        lines.append(f"  Task-only nMAE: {task_vals} → mean={np.mean(task_vals):.4f}")
        lines.append(f"  KD+AT nMAE:     {kd_vals} → mean={np.mean(kd_vals):.4f}")
        lines.append(f"  KD effect: {mean_diff * 100:+.2f} pp  [{ci_lo * 100:+.2f}, {ci_hi * 100:+.2f}] 95% CI")
        lines.append(f"  Wilcoxon W={stat:.1f}, p={p_value:.4f}")
        lines.append(f"  Cohen's d={d:.3f} ({d_label})")
        lines.append(f"  → {interpretation}")
        lines.append("")

    # Write CSV
    fieldnames = list(rows[0].keys())
    csv_path = OUT_DIR / "statistical_tests.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Write summary
    summary_path = OUT_DIR / "statistical_tests_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
