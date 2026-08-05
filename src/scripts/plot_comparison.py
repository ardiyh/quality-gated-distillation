"""
Create publication-quality comparison figures for Paper 2.

Outputs:
  - fig_nmae_comparison.pdf/.png
  - fig_pareto.pdf/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.style.use("seaborn-v0_8-whitegrid")


ENERGY_DATASETS = ["acn-ev", "ecl", "opsd-wind", "sdwpf"]
DATASET_DISPLAY = {
    "acn-ev": "ACN-EV",
    "ecl": "ECL",
    "opsd-wind": "OPSD-Wind",
    "sdwpf": "SDWPF",
}

MODEL_DISPLAY = {
    "itransformer": "iTransformer (2024)",
    "staeformer": "STAEformer (2024)",
    "dlinear": "DLinear-ST (2024)",
    "DCRNN (Baseline)": "DCRNN",
    "Teacher (ST-Chronos)": "ST-Chronos (Teacher)",
    "Student-Attn (KD+AT)": "Student-Attn KD+AT",
    "Student-Attn (Baseline)": "Student-Attn Base",
    "Student-MLP (Baseline)": "Student-MLP Base",
    "Student-MLP (KD)": "Student-MLP KD",
}

BAR_MODELS = [
    "itransformer",
    "staeformer",
    "dlinear",
    "DCRNN (Baseline)",
    "Teacher (ST-Chronos)",
    "Student-Attn (KD+AT)",
    "Student-Attn (Baseline)",
    "Student-MLP (Baseline)",
]

SCATTER_MODELS = [
    "itransformer",
    "staeformer",
    "dlinear",
    "DCRNN (Baseline)",
    "Teacher (ST-Chronos)",
    "Student-Attn (KD+AT)",
    "Student-Attn (Baseline)",
    "Student-MLP (Baseline)",
    "Student-MLP (KD)",
]

MODEL_COLORS = {
    "itransformer": "#8c8c8c",
    "staeformer": "#b0b0b0",
    "dlinear": "#c7c7c7",
    "DCRNN (Baseline)": "#4c78a8",
    "Teacher (ST-Chronos)": "#9c755f",
    "Student-Attn (KD+AT)": "#e45756",
    "Student-Attn (Baseline)": "#f28e2b",
    "Student-MLP (Baseline)": "#59a14f",
    "Student-MLP (KD)": "#76b7b2",
}


def load_summary(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["dataset"].isin(ENERGY_DATASETS)].copy()
    for col in ["mae", "rmse", "mape", "nmae", "latency_ms", "params"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def ensure_rows(df: pd.DataFrame, models: list[str]) -> None:
    missing_models = [m for m in models if m not in df["model"].unique()]
    if missing_models:
        raise ValueError(f"Missing expected models in summary_table.csv: {missing_models}")

    missing_pairs = []
    for dataset in ENERGY_DATASETS:
        sub = df[df["dataset"] == dataset]
        for model in models:
            if not ((sub["model"] == model).any()):
                missing_pairs.append((dataset, model))
    if missing_pairs:
        raise ValueError(f"Missing dataset/model rows: {missing_pairs[:10]}")


def plot_grouped_nmae(df: pd.DataFrame, out_dir: Path) -> None:
    ensure_rows(df, BAR_MODELS)

    plot_df = (
        df[df["model"].isin(BAR_MODELS)][["dataset", "model", "nmae"]]
        .pivot(index="dataset", columns="model", values="nmae")
        .loc[ENERGY_DATASETS, BAR_MODELS]
    )

    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    x = np.arange(len(ENERGY_DATASETS))
    width = 0.095

    for idx, model in enumerate(BAR_MODELS):
        values = plot_df[model].values
        offsets = x + (idx - (len(BAR_MODELS) - 1) / 2.0) * width
        is_student_attn = "Student-Attn" in model
        ax.bar(
            offsets,
            values,
            width=width,
            label=MODEL_DISPLAY[model],
            color=MODEL_COLORS[model],
            edgecolor="black" if is_student_attn else "white",
            linewidth=0.8 if is_student_attn else 0.3,
            alpha=1.0 if is_student_attn else 0.92,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_DISPLAY[d] for d in ENERGY_DATASETS], fontsize=8)
    ax.set_ylabel("nMAE", fontsize=8)
    ax.set_title("Energy Dataset Comparison by nMAE", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_axisbelow(True)

    latency_note = (
        "Latency reference:\n"
        "Student-Attn ≈ 1 ms\n"
        "DCRNN ≈ 50 ms\n"
        "Teacher ≈ 10–65 ms"
    )
    ax.text(
        0.985,
        0.98,
        latency_note,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#999999", "alpha": 0.95},
    )

    ax.legend(
        ncol=2,
        fontsize=7,
        title="Model",
        title_fontsize=8,
        frameon=True,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.26),
    )
    fig.tight_layout()

    out_pdf = out_dir / "fig_nmae_comparison.pdf"
    out_png = out_dir / "fig_nmae_comparison.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_pareto_frontier(points: pd.DataFrame) -> pd.DataFrame:
    ordered = points.sort_values(["latency_ms", "nmae"], ascending=[True, True]).reset_index(drop=True)
    frontier = []
    best_nmae = float("inf")
    for _, row in ordered.iterrows():
        if row["nmae"] <= best_nmae:
            frontier.append(row)
            best_nmae = row["nmae"]
    return pd.DataFrame(frontier)


def plot_pareto(df: pd.DataFrame, out_dir: Path) -> None:
    ensure_rows(df, [m for m in SCATTER_MODELS if m in df["model"].unique()])

    agg = (
        df[df["model"].isin(SCATTER_MODELS)]
        .groupby("model", as_index=False)
        .agg({"nmae": "mean", "latency_ms": "mean"})
    )

    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    ax.set_xscale("symlog", linthresh=1.0, linscale=1.0, base=10)

    missing_latency = agg["latency_ms"].isna()
    zero_x = np.zeros(int(missing_latency.sum()))
    if missing_latency.any():
        subset = agg[missing_latency]
        ax.scatter(
            zero_x,
            subset["nmae"],
            s=68,
            facecolors="none",
            edgecolors=[MODEL_COLORS[m] for m in subset["model"]],
            linewidths=1.2,
            marker="o",
            zorder=4,
            label="No latency benchmark",
        )
        for _, row in subset.iterrows():
            ax.annotate(
                MODEL_DISPLAY[row["model"]],
                (0, row["nmae"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.5,
            )

    latency_df = agg[~missing_latency].copy()
    ax.scatter(
        latency_df["latency_ms"],
        latency_df["nmae"],
        s=75,
        c=[MODEL_COLORS[m] for m in latency_df["model"]],
        edgecolors="black",
        linewidths=0.5,
        zorder=5,
    )

    for _, row in latency_df.iterrows():
        ax.annotate(
            MODEL_DISPLAY[row["model"]],
            (row["latency_ms"], row["nmae"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
        )

    frontier = compute_pareto_frontier(latency_df)
    ax.plot(
        frontier["latency_ms"],
        frontier["nmae"],
        linestyle="--",
        linewidth=1.1,
        color="#444444",
        zorder=3,
        label="Pareto frontier",
    )

    ax.set_xlabel("Latency (ms, symlog scale)", fontsize=8)
    ax.set_ylabel("Mean nMAE across 4 energy datasets", fontsize=8)
    ax.set_title("Latency vs nMAE Pareto View", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(fontsize=7, loc="upper right", frameon=True)
    fig.tight_layout()

    out_pdf = out_dir / "fig_pareto.pdf"
    out_png = out_dir / "fig_pareto.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/summary_table.csv", help="Input CSV path")
    parser.add_argument("--out-dir", default="results/figures", help="Output directory")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_summary(csv_path)
    if df.empty:
        raise SystemExit("No rows found for the four target energy datasets.")
    if df["nmae"].isna().all():
        raise SystemExit("nMAE is missing for all energy rows; cannot generate comparison figures.")

    plot_grouped_nmae(df, out_dir)
    plot_pareto(df, out_dir)

    print("[OK] Wrote:")
    for name in [
        "fig_nmae_comparison.pdf",
        "fig_nmae_comparison.png",
        "fig_pareto.pdf",
        "fig_pareto.png",
    ]:
        print(f"  - {out_dir / name}")


if __name__ == "__main__":
    main()
