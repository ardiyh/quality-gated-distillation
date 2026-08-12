#!/usr/bin/env python3
"""Build the figures for Paper 3, and the July 2026 generation of its tables.

**Do not use this to regenerate the evidence ledger.** `build_gate_evidence()`
reads teacher nMAE from a hardcoded table, and running it overwrites
`results/gate_evidence.csv` with the pre-correction generation: an ACN-EV
teacher trained on the unrepaired adjacency graph, and student means from before
the matched-configuration rerun. That is how the shipped ledger drifted from the
manuscript in the first place. `rebuild_ledger.py` is the canonical entry point;
it assembles every CSV from the vendored revision artifacts with a per-row
source. Pass --force if you really do want the old table writers to run.

The script is read-only with respect to Paper 2 artifacts. It copies no
checkpoint and performs no training.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


SCRIPT_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = SCRIPT_DIR.parent
PAPER3_DIR = ANALYSIS_DIR.parent
# Raw training outputs from the ST-Chronos runs are vendored under
# analysis/results/upstream/ so this repository reproduces every table and
# figure without reading a path outside itself. In the authors' working tree
# these came from paper2_STC/STC-code/results/; see README.
PAPER2_RESULTS = ANALYSIS_DIR / "results" / "upstream"
OUT_DIR = ANALYSIS_DIR / "results"
FIG_DIR = PAPER3_DIR / "figures"
SUBMISSION_FIGURE_ALIASES = {}


ENERGY_DATASETS = ["sdwpf", "opsd-wind", "acn-ev", "ecl", "solar-al"]
TRAFFIC_DATASETS = ["metr-la", "pems-bay", "pems03", "pems04"]


# ACN-EV was retrained on the repaired adjacency graph; the value below is
# evaluate_all_test_nmae from
# ../results/upstream/revision_artifacts/rev1_batchA_graphfix.json.
# It supersedes 1.2551182508468628, which came from a teacher trained on the
# pre-fix, near-empty graph (the paper's Section 5.3 and Appendix A).
# The rest of this table is still a hardcoded snapshot: check it against the
# artifacts before trusting it, which is the mistake that produced the ACN-EV
# error in the first place.
TEACHER_NMAE = {
    "sdwpf": 0.37446385622024536,
    "opsd-wind": 0.2978,
    "acn-ev": 1.3148283958435059,
    "ecl": 0.14729107916355133,
    "solar-al": 0.39497867226600647,
    "metr-la": 0.1281018704175949,
    "pems-bay": 0.04115323722362518,
    "pems03": 0.14077647030353546,
    "pems04": 0.1860123872756958,
}


def _load_multiseed_student_nmae():
    """Read Student-Attn task/KD means from STC-code's multiseed_summary.json
    instead of hardcoding a point-in-time snapshot, which previously went stale
    (e.g. pems03 was hand-copied from an old single-seed results_pems03.json
    instead of the 5-seed multiseed aggregate)."""
    with (PAPER2_RESULTS / "multiseed_summary.json").open() as f:
        summary = json.load(f)
    task = {ds: summary[ds]["attn_baseline"]["mean"] for ds in ENERGY_DATASETS + TRAFFIC_DATASETS}
    kd = {ds: summary[ds]["attn_kdat"]["mean"] for ds in ENERGY_DATASETS + TRAFFIC_DATASETS}
    return task, kd


STUDENT_TASK_NMAE, STUDENT_KD_NMAE = _load_multiseed_student_nmae()


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def build_gate_evidence() -> pd.DataFrame:
    rows = []
    for dataset in ENERGY_DATASETS + TRAFFIC_DATASETS:
        teacher = TEACHER_NMAE[dataset]
        task = STUDENT_TASK_NMAE[dataset]
        kd = STUDENT_KD_NMAE[dataset]
        teacher_advantage = task - teacher
        kd_gain = task - kd
        rows.append(
            {
                "dataset": dataset,
                "domain": "energy" if dataset in ENERGY_DATASETS else "traffic",
                "teacher_nmae": teacher,
                "student_task_nmae": task,
                "student_kd_nmae": kd,
                "teacher_advantage": teacher_advantage,
                "kd_gain": kd_gain,
                "gate_pass": teacher_advantage > 0.0,
                "kd_helped": kd_gain > 0.0,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "gate_evidence.csv", index=False)
    return df


def build_ablation_long() -> pd.DataFrame:
    raw = load_json(PAPER2_RESULTS / "ab_sensitivity.json")
    rows = []
    for dataset, values in raw.items():
        for key, nmae in values.items():
            _, alpha_token, beta_token = key.split("_")
            alpha = float(alpha_token[1:])
            beta = float(beta_token[1:])
            rows.append({"dataset": dataset, "alpha": alpha, "beta": beta, "nmae": nmae})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ablation_grid_long.csv", index=False)
    return df


def build_chronos2_candidates() -> pd.DataFrame:
    raw = load_json(PAPER2_RESULTS / "tsfm" / "summary_chronos2_all_c168.json")
    rows = []
    for item in raw:
        if item.get("status") != "ok":
            continue
        dataset = item["dataset"]
        rows.append(
            {
                "dataset": dataset,
                "domain": "energy" if dataset in ENERGY_DATASETS else "traffic",
                "model": item["name"],
                "nmae": item["nmae"],
                "mase": item.get("mase"),
                "latency_ms": item.get("latency_ms"),
                "params": item.get("params"),
                "note": item.get("notes", ""),
            }
        )
    df = pd.DataFrame(rows).sort_values(["domain", "dataset"])
    df.to_csv(OUT_DIR / "chronos2_teacher_candidates.csv", index=False)
    return df


def save_figure(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png", "eps"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight", dpi=300)
        alias = SUBMISSION_FIGURE_ALIASES.get(name)
        if alias:
            fig.savefig(PAPER3_DIR / f"{alias}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_pipeline() -> None:
    """
    Figure 1 is authored as figures/fig1_quality_gate_pipeline_src.tex.
    Keep this function as a no-op so the artifact script cannot overwrite the
    TikZ-rendered submission figure.
    """
    return

    """
    Clean top-down flowchart — four rows, symmetric fork, zero crossings.

    Row 1: [Data] ──────────────────── [Teacher]
                                            │
    Row 2:                         [Quality Gate]
                                   ↙               ↘
    Row 3:              [Enable KD]               [Task-only]
                                   ↘               ↙
    Row 4:                     [Compact student]
                                        │
                              Deployment (inference only)
    """
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ── palette ───────────────────────────────────────────────────────────────
    C_INPUT   = "#dce8f8"
    C_GATE    = "#fff3cd"
    C_PASS    = "#d4edda"
    C_FAIL    = "#fde8e8"
    C_STUDENT = "#ebe0f7"
    E_GATE    = "#c8860a"
    E_PASS    = "#2e7d32"
    E_FAIL    = "#c62828"
    E_BASE    = "#37474f"
    E_STUDENT = "#5e35b1"

    # ── helpers ───────────────────────────────────────────────────────────────
    def box(cx, cy, w, h, fc, ec=E_BASE, lw=1.6):
        ax.add_patch(FancyBboxPatch(
            (cx - w/2, cy - h/2), w, h,
            boxstyle="round,pad=0.025", fc=fc, ec=ec, lw=lw, zorder=3))

    def t(cx, cy, text, fs=10, bold=False, col=E_BASE, style="normal"):
        ax.text(cx, cy, text, ha="center", va="center",
                fontsize=fs, weight="bold" if bold else "normal",
                color=col, style=style, multialignment="center", zorder=4)

    def arrow(x0, y0, x1, y1, col=E_BASE, lw=2.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=lw, color=col,
                                   mutation_scale=17,
                                   connectionstyle="arc3,rad=0"),
                    zorder=5)

    # ── layout ────────────────────────────────────────────────────────────────
    # Row y-centres (top-down)
    R1 = 0.87   # Data + Teacher (horizontal, top row)
    R2 = 0.67   # Gate (centered)
    R3 = 0.44   # PASS branch (left) + FAIL branch (right)
    R4 = 0.21   # Compact student (centered)

    # Column x-centres
    CX_D  = 0.22   # Data
    CX_T  = 0.50   # Teacher
    CX_G  = 0.50   # Gate (centered on canvas)
    CX_P  = 0.27   # Enable KD (PASS — left side)
    CX_F  = 0.73   # Task-only  (FAIL — right side)
    CX_S  = 0.50   # Student (centered)

    # Box dimensions
    BW, BH = 0.21,  0.10   # input boxes (Data, Teacher)
    GW, GH = 0.24,  0.19   # gate (taller for formula)
    SW, SH = 0.21,  0.10   # branch boxes (PASS, FAIL)
    TW, TH = 0.24,  0.10   # student

    # ── light eval-phase band (behind rows 1–2 only, no overlapping text) ────
    ax.add_patch(FancyBboxPatch(
        (0.05, 0.59), 0.90, 0.36,
        boxstyle="round,pad=0.01",
        fc="#f5f8fc", ec="#b0bec5", lw=0.8, linestyle="--", zorder=0))
    ax.text(0.50, 0.965, "Evaluation phase  (training time only)",
            ha="center", va="top", fontsize=8.5,
            color="#78909c", style="italic", zorder=1)

    # ── Row 1: Data → Teacher ─────────────────────────────────────────────────
    box(CX_D, R1, BW, BH, C_INPUT)
    t(CX_D, R1, "Target-domain\nvalidation data")

    box(CX_T, R1, BW, BH, C_INPUT)
    t(CX_T, R1, "Candidate TSFM\nteacher")

    arrow(CX_D + BW/2, R1, CX_T - BW/2, R1)   # Data → Teacher

    # ── Row 2: Gate (centered, taller) ───────────────────────────────────────
    box(CX_G, R2, GW, GH, C_GATE, ec=E_GATE, lw=2.2)
    t(CX_G, R2 + 0.050, "Teacher-quality gate", bold=True, fs=10.5)
    ax.plot([CX_G - GW/2 + 0.015, CX_G + GW/2 - 0.015],
            [R2 + 0.015, R2 + 0.015],
            color=E_GATE, lw=0.9, alpha=0.55, zorder=4)
    t(CX_G, R2 - 0.030, r"$\Delta_T = m(S_{\rm task}) - m(T)$",
      fs=8.8, style="italic")
    t(CX_G, R2 - 0.076, r"Pass if $\;\Delta_T > \tau$", fs=8.8)

    arrow(CX_T, R1 - BH/2, CX_G, R2 + GH/2)   # Teacher → Gate (vertical)

    # ── Row 3: PASS (left) + FAIL (right) ────────────────────────────────────
    box(CX_P, R3, SW, SH, C_PASS, ec=E_PASS, lw=2.0)
    t(CX_P, R3 + 0.018, "Enable KD",      bold=True, col=E_PASS, fs=10)
    t(CX_P, R3 - 0.025, "+ optional AT",  col=E_BASE, fs=9.0)

    box(CX_F, R3, SW, SH, C_FAIL, ec=E_FAIL, lw=2.0)
    t(CX_F, R3 + 0.018, "Task-only",      bold=True, col=E_FAIL, fs=10)
    t(CX_F, R3 - 0.025, "training",       col=E_BASE, fs=9.0)

    # Gate → PASS (diagonal down-left)
    arrow(CX_G, R2 - GH/2, CX_P, R3 + SH/2, col=E_PASS, lw=2.2)
    # Gate → FAIL (diagonal down-right)
    arrow(CX_G, R2 - GH/2, CX_F, R3 + SH/2, col=E_FAIL, lw=2.2)

    # PASS ✓ / FAIL ✗ labels — placed at 60% along their arrows, outer side
    # Gate bottom: (0.50, 0.575).  PASS top: (0.27, 0.49). FAIL top: (0.73, 0.49)
    t60x_p = CX_G + 0.60 * (CX_P - CX_G)        # 0.50 - 0.138 = 0.362
    t60y   = R2 - GH/2 + 0.60 * (R3 + SH/2 - (R2 - GH/2))   # ≈ 0.523
    t60x_f = CX_G + 0.60 * (CX_F - CX_G)        # 0.50 + 0.138 = 0.638
    # nudge outward so labels don't overlap
    t(t60x_p - 0.055, t60y + 0.018, "PASS ✓", bold=True, col=E_PASS, fs=10.5)
    t(t60x_f + 0.055, t60y + 0.018, "FAIL ✗",  bold=True, col=E_FAIL,  fs=10.5)

    # ── Row 4: Compact student ────────────────────────────────────────────────
    box(CX_S, R4, TW, TH, C_STUDENT, ec=E_STUDENT, lw=2.1)
    t(CX_S, R4 + 0.018, "Compact student", bold=True, col=E_STUDENT, fs=10)
    t(CX_S, R4 - 0.025, "(~10 K params)",  col=E_BASE, fs=9.0)

    # PASS → Student (diagonal down-right, converging)
    arrow(CX_P, R3 - SH/2, CX_S - 0.020, R4 + TH/2, col=E_PASS, lw=2.0)
    # FAIL → Student (diagonal down-left, converging)
    arrow(CX_F, R3 - SH/2, CX_S + 0.020, R4 + TH/2, col=E_FAIL, lw=2.0)

    # Student → Deployment
    arrow(CX_S, R4 - TH/2, CX_S, 0.065, col=E_STUDENT, lw=2.0)
    t(CX_S, 0.038, "Deployment  (inference only)",
      bold=True, col="#00695c", fs=9.5)

    # ── "teacher discarded" footnote ─────────────────────────────────────────
    t(CX_S, 0.007,
      "Teacher is used during training only and discarded at inference.",
      col="#90a4ae", fs=7.8, style="italic")

    ax.set_title("Quality-gated distillation protocol",
                 fontsize=13.5, pad=10, weight="bold", color="#263238")
    save_figure(fig, "fig1_quality_gate_pipeline")


def plot_gate_scatter(df: pd.DataFrame) -> None:
    display_names = {
        "sdwpf": "SDWPF",
        "opsd-wind": "OPSD-Wind",
        "acn-ev": "ACN-EV",
        "ecl": "ECL",
        "solar-al": "Solar-AL",
        "metr-la": "METR-LA",
        "pems-bay": "PEMS-BAY",
        "pems03": "PEMS03",
        "pems04": "PEMS04",
    }
    colors = {"energy": "#1f77b4", "traffic": "#d62728"}

    fig, ax = plt.subplots(figsize=(6.6, 4.8))

    # Main axes: full view. The ACN-EV outlier dominates the range and is
    # labelled directly here; the other 8 datasets collapse to the near-origin
    # cluster shown in the inset below.
    for domain, group in df.groupby("domain"):
        ax.scatter(
            group["teacher_advantage"],
            group["kd_gain"],
            s=80,
            label=domain.capitalize(),
            color=colors[domain],
            edgecolor="white",
            linewidth=0.8,
        )
    outlier = df[df["dataset"] == "acn-ev"].iloc[0]
    ax.annotate(
        display_names["acn-ev"],
        (outlier["teacher_advantage"], outlier["kd_gain"]),
        xytext=(8, 4),
        textcoords="offset points",
        fontsize=8,
    )

    ax.axvline(0, color="#333333", lw=1.0, linestyle="--")
    ax.axhline(0, color="#333333", lw=1.0, linestyle="--")
    ax.set_xlabel("Teacher advantage over task-only student (nMAE)")
    ax.set_ylabel("KD gain over task-only student (nMAE)")
    ax.set_title("Teacher advantage is a necessary gate for safe KD")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Inset: zoom on the near-origin cluster (all datasets except ACN-EV).
    # Per-point label offsets keep the 8 labels non-overlapping.
    x0, x1, y0, y1 = -0.09, 0.06, -0.011, 0.006
    axins = ax.inset_axes([0.34, 0.14, 0.50, 0.50])
    for domain, group in df.groupby("domain"):
        axins.scatter(
            group["teacher_advantage"],
            group["kd_gain"],
            s=55,
            color=colors[domain],
            edgecolor="white",
            linewidth=0.8,
        )
    axins.axvline(0, color="#333333", lw=0.8, linestyle="--")
    axins.axhline(0, color="#333333", lw=0.8, linestyle="--")

    # (dx, dy) in offset points, plus horizontal/vertical anchoring.
    label_offsets = {
        "sdwpf":     ((0, 7),   "center", "bottom"),
        "opsd-wind": ((-2, 8),  "center", "bottom"),
        "ecl":       ((0, -11),  "center", "top"),
        "solar-al":  ((7, 3),   "left",   "bottom"),
        "metr-la":   ((-5, 3),  "right",  "bottom"),
        "pems-bay":  ((6, 5),   "left",   "bottom"),
        "pems03":    ((-5, -1), "right",  "center"),
        "pems04":    ((7, -4),  "left",   "top"),
    }
    for _, row in df.iterrows():
        ds = row["dataset"]
        if ds == "acn-ev":
            continue
        (dx, dy), ha, va = label_offsets[ds]
        axins.annotate(
            display_names[ds],
            (row["teacher_advantage"], row["kd_gain"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            ha=ha,
            va=va,
        )
    axins.set_xlim(x0, x1)
    axins.set_ylim(y0, y1)
    axins.tick_params(labelsize=6)
    axins.grid(True, alpha=0.25)
    ax.indicate_inset_zoom(axins, edgecolor="#555555")

    save_figure(fig, "fig4_teacher_advantage_vs_kd_gain")


def plot_ablation_heatmaps(df: pd.DataFrame) -> None:
    datasets = ["ecl", "acn-ev"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), constrained_layout=True)
    for ax, dataset in zip(axes, datasets):
        sub = df[df["dataset"] == dataset]
        pivot = sub.pivot(index="alpha", columns="beta", values="nmae").sort_index(ascending=True)
        matrix = pivot.values * 100.0
        im = ax.imshow(matrix, aspect="auto", cmap="viridis_r")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{b:g}" for b in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{a:g}" for a in pivot.index])
        ax.set_xlabel(r"Attention weight $\beta$")
        ax.set_ylabel(r"Output weight $\alpha$")
        ax.set_title(dataset.upper())
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", color="white" if matrix[i, j] > matrix.mean() else "black", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.85, label="nMAE (%)")
    save_figure(fig, "fig3_ablation_heatmaps")


def plot_pareto() -> None:
    csv_path = PAPER2_RESULTS / "tsfm" / "combined_algorithm_benchmark_with_chronos2.csv"
    df = pd.read_csv(csv_path)
    df = df[df["dataset"].isin(ENERGY_DATASETS)]
    df = df.dropna(subset=["nmae", "latency_ms", "params"])
    # Source CSV still stores the teacher row under its legacy name; only the
    # displayed label is renamed here, the underlying data is untouched.
    raw_teacher_label = "Teacher (ST-Chronos)"
    teacher_display_label = "Teacher (Chronos-GAT)"
    # The manuscript writes the family name as "Chronos-2" throughout; the CSV
    # still stores the legacy "Chronos2-Default" spelling, so rename on display
    # only and keep the c168 context tag, which is meaningful.
    raw_chronos2_label = "Chronos2-Default c168"
    chronos2_display_label = "Chronos-2 (c168)"
    keep_models = [
        raw_chronos2_label,
        raw_teacher_label,
        "Student-Attn (Baseline)",
        "Student-Attn (KD+AT)",
        "Student-MLP (Baseline)",
        "DCRNN (Baseline)",
    ]
    df = df[df["model"].isin(keep_models)]
    df = df.assign(model=df["model"].replace({
        raw_teacher_label: teacher_display_label,
        raw_chronos2_label: chronos2_display_label,
    }))

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    # Fixed, CVD-validated categorical colors (6 slots, worst adjacent CVD
    # deltaE 24.2) carry model identity alone; every model uses the same
    # marker shape rather than a shape-per-model encoding.
    colors = {
        chronos2_display_label: "#2a78d6",
        teacher_display_label: "#4a3aa7",
        "DCRNN (Baseline)": "#eda100",
        "Student-Attn (Baseline)": "#1baf7a",
        "Student-Attn (KD+AT)": "#e34948",
        "Student-MLP (Baseline)": "#008300",
    }
    # Two-tier marker size: large for the foundation-model-backed entries
    # (zero-shot Chronos-2 and the Chronos-GAT teacher), small for the
    # from-scratch compact/baseline models.
    foundation_models = {chronos2_display_label, teacher_display_label}
    size_large, size_small = 240, 90
    # Every model has 5 points (one per energy dataset); label each point
    # with its dataset so the 5-per-color grouping is self-explanatory
    # instead of relying on a caption alone.
    dataset_labels = {"sdwpf": "SDWPF", "opsd-wind": "OPSD", "acn-ev": "ACN-EV", "ecl": "ECL", "solar-al": "SOLAR"}
    # Student-Attn (both variants) and Student-MLP all sit within about one
    # decade of latency and their opsd/sdwpf/solar-al points cluster tightly
    # in nMAE too, so their dataset labels would collide in the main axes;
    # those points are left unlabeled (color still identifies the model)
    # rather than printing overlapping text.
    zoom_x = (0.6, 1.35)
    zoom_y = (13, 41)

    def in_zoom(lat: float, nmae_pct: float) -> bool:
        return zoom_x[0] <= lat <= zoom_x[1] and zoom_y[0] <= nmae_pct <= zoom_y[1]

    for model, group in df.groupby("model"):
        ax.scatter(
            group["latency_ms"],
            group["nmae"] * 100,
            s=size_large if model in foundation_models else size_small,
            marker="D",
            alpha=0.75,
            label=model,
            color=colors.get(model, "#898781"),
            edgecolor="white",
            linewidth=0.6,
        )
        for _, row in group.iterrows():
            if in_zoom(row["latency_ms"], row["nmae"] * 100):
                continue
            ax.annotate(
                dataset_labels[row["dataset"]],
                (row["latency_ms"], row["nmae"] * 100),
                xytext=(5, 3),
                textcoords="offset points",
                fontsize=5.5,
                color="#3a3a3a",
            )
    ax.set_xscale("log")
    ax.set_xlabel("Inference latency (ms, log scale)")
    ax.set_ylabel("nMAE (%)")
    ax.set_title("Accuracy-latency trade-off on energy datasets")
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(fontsize=7, frameon=False, ncol=1, loc="upper right")

    save_figure(fig, "fig5_accuracy_latency_pareto")


def write_summary(gate_df: pd.DataFrame, chronos2_df: pd.DataFrame) -> None:
    pearson = pearsonr(gate_df["teacher_advantage"], gate_df["kd_gain"])
    spearman = spearmanr(gate_df["teacher_advantage"], gate_df["kd_gain"])
    false_pass = gate_df[(gate_df["gate_pass"]) & (~gate_df["kd_helped"])]
    severe_harm = gate_df.sort_values("kd_gain").head(3)
    chronos2_energy = chronos2_df[chronos2_df["domain"] == "energy"].sort_values("nmae").head(5)

    lines = [
        "Paper 3 MLJ artifact summary",
        "============================",
        f"Gate evidence rows: {len(gate_df)}",
        f"Pearson correlation teacher_advantage vs kd_gain: r={pearson.statistic:.3f}, p={pearson.pvalue:.4f}",
        f"Spearman correlation teacher_advantage vs kd_gain: rho={spearman.statistic:.3f}, p={spearman.pvalue:.4f}",
        f"Gate-pass but KD-not-helped rows: {len(false_pass)}",
        "",
        "Most harmful KD cases:",
    ]
    for _, row in severe_harm.iterrows():
        lines.append(f"- {row['dataset']}: teacher_advantage={row['teacher_advantage']:.4f}, kd_gain={row['kd_gain']:.4f}")
    lines.append("")
    lines.append("Best Chronos-2 teacher-candidate nMAE rows among energy datasets:")
    for _, row in chronos2_energy.iterrows():
        lines.append(f"- {row['dataset']}: nMAE={row['nmae']:.4f}, latency={row['latency_ms']:.1f} ms")
    (OUT_DIR / "summary_stats.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    if "--force" not in sys.argv:
        sys.exit(
            "Refusing to run: this would overwrite results/gate_evidence.csv "
            "with the July 2026 generation, which disagrees with the published "
            "tables.\nUse `python3 analysis/scripts/rebuild_ledger.py` to "
            "rebuild the ledger, or pass --force if you know you want the old "
            "writers."
        )
    ensure_dirs()
    gate_df = build_gate_evidence()
    ablation_df = build_ablation_long()
    chronos2_df = build_chronos2_candidates()

    plot_gate_scatter(gate_df)
    plot_ablation_heatmaps(ablation_df)
    plot_pareto()
    write_summary(gate_df, chronos2_df)

    print(f"Wrote figures to {FIG_DIR}")
    print(f"Wrote CSV summaries to {OUT_DIR}")


if __name__ == "__main__":
    main()
