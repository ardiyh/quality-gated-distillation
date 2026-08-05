"""Leave-one-out robustness of the teacher-advantage vs. KD-gain correlation.

Reviewer finding: the headline Pearson r=0.987 across all nine datasets may be a
single-point-leverage artifact of ACN-EV (the largest-magnitude point by a wide
margin). This script recomputes the full-sample correlation and every leave-one-out
subset exactly from analysis/results/gate_evidence.csv, rather than trusting a manual
reconstruction.

Output: analysis/results/loo_correlation_robustness.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = SCRIPT_DIR.parent
GATE_EVIDENCE_PATH = ANALYSIS_DIR / "results" / "gate_evidence.csv"
OUT_PATH = ANALYSIS_DIR / "results" / "loo_correlation_robustness.csv"


def load_pairs() -> list[dict[str, object]]:
    with GATE_EVIDENCE_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        {
            "dataset": row["dataset"],
            "teacher_advantage": float(row["teacher_advantage"]),
            "kd_gain": float(row["kd_gain"]),
        }
        for row in rows
    ]


def pearson(rows: list[dict[str, object]]) -> tuple[float, float]:
    x = [r["teacher_advantage"] for r in rows]
    y = [r["kd_gain"] for r in rows]
    r, p = stats.pearsonr(x, y)
    return r, p


def spearman(rows: list[dict[str, object]]) -> tuple[float, float]:
    x = [r["teacher_advantage"] for r in rows]
    y = [r["kd_gain"] for r in rows]
    rho, p = stats.spearmanr(x, y)
    return rho, p


def main() -> None:
    all_rows = load_pairs()
    n = len(all_rows)

    out_rows = []

    r_full, p_full = pearson(all_rows)
    rho_full, prho_full = spearman(all_rows)
    out_rows.append(
        {
            "excluded": "(none)",
            "n": n,
            "pearson_r": f"{r_full:.4f}",
            "pearson_p": f"{p_full:.4g}",
            "spearman_rho": f"{rho_full:.4f}",
            "spearman_p": f"{prho_full:.4g}",
        }
    )

    # single leave-one-out
    for excl in all_rows:
        subset = [r for r in all_rows if r["dataset"] != excl["dataset"]]
        r, p = pearson(subset)
        rho, prho = spearman(subset)
        out_rows.append(
            {
                "excluded": excl["dataset"],
                "n": len(subset),
                "pearson_r": f"{r:.4f}",
                "pearson_p": f"{p:.4g}",
                "spearman_rho": f"{rho:.4f}",
                "spearman_p": f"{prho:.4g}",
            }
        )

    # the two largest-magnitude points (by |kd_gain|) dropped together
    by_magnitude = sorted(all_rows, key=lambda r: abs(r["kd_gain"]), reverse=True)
    top2 = {by_magnitude[0]["dataset"], by_magnitude[1]["dataset"]}
    subset2 = [r for r in all_rows if r["dataset"] not in top2]
    r2, p2 = pearson(subset2)
    rho2, prho2 = spearman(subset2)
    out_rows.append(
        {
            "excluded": "+".join(sorted(top2)),
            "n": len(subset2),
            "pearson_r": f"{r2:.4f}",
            "pearson_p": f"{p2:.4g}",
            "spearman_rho": f"{rho2:.4f}",
            "spearman_p": f"{prho2:.4g}",
        }
    )

    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {OUT_PATH}")
    loo_only = [row for row in out_rows if row["n"] == n - 1]
    loo_rs = [float(row["pearson_r"]) for row in loo_only]
    print(f"\nFull sample (n={n}): r={r_full:.4f}, p={p_full:.4g}")
    print(f"Leave-one-out range (n={n-1} each): r in [{min(loo_rs):.4f}, {max(loo_rs):.4f}]")
    for row in out_rows:
        print(row)


if __name__ == "__main__":
    main()
