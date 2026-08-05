"""
Comprehensive Evaluation & Visualization for ST-Chronos Experiments.

Generates:
  1. Performance comparison table (MAE, RMSE, MAPE, Latency, Params)
  2. Prediction comparison plot (4 sensor nodes, all models)
  3. Loss curve plot (from training log)
  4. Attention heatmap comparison (Teacher GAT vs Student Self-Attention)
  5. Model size bar chart

Usage (on DGX after training completes):
  python evaluate_all.py                  # Full evaluation
  python evaluate_all.py --skip-teacher   # Skip teacher (if Chronos not available)
  python evaluate_all.py --plots-only     # Only generate plots from saved predictions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless mode for Docker/server
import matplotlib.pyplot as plt
import time
import os
import sys
import json
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root: STC-code/
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from torch.utils.data import DataLoader
from utils.data_loader import load_traffic_data, SlidingWindowDataset, get_scaler, NORM_RECOMMENDATION
from utils.common import remap_legacy_teacher_keys, compute_metrics, compute_mase
from utils.teacher_checkpoints import resolve_teacher_checkpoint, build_teacher_model_kwargs

# =========================================================
# Configuration
# =========================================================
OUTPUT_DIR = os.path.join(BASE_DIR, "results")
PAPER_IMG_DIR = os.path.join(BASE_DIR, "..", "paper2_st_chronos", "images")

MODELS_DIR = os.path.join(BASE_DIR, "models")

BATCH_SIZE = 16
DEFAULT_NODES_TO_PLOT = [0, 50, 100, 150]
SAMPLE_INDEX = 150  # Which test sample to visualize
NODE_PERCENTILES = [10, 40, 60, 90]  # Percentiles for representative node selection

# Dataset-specific labels
DATASET_YLABEL = {
    "metr-la": "Traffic Speed (mph)",
    "pems-bay": "Traffic Speed (mph)",
    "solar-al": "Solar Power (MW)",
    "sdwpf": "Active Power (kW)",
}


# =========================================================
# Metrics (imported from utils.common)
# =========================================================


# =========================================================
# Model Loading Helpers
# =========================================================
def _resolve_model_checkpoint_path(models_dir, ckpt_name):
    """Resolve checkpoint names passed as filenames or explicit paths."""
    if ckpt_name is None:
        return None
    if os.path.isabs(ckpt_name) or os.path.dirname(ckpt_name):
        return ckpt_name
    return os.path.join(models_dir, ckpt_name)


def load_dcrnn(num_nodes, dataset, device, ckpt_name=None):
    """Load DCRNN baseline checkpoint for a given dataset."""
    from models.dcrnn import DCRNNTeacher
    model = DCRNNTeacher(
        num_nodes=num_nodes, in_channels=1, hidden_channels=64,
        out_channels=1, num_layers=2, K=2, prediction_length=12, dropout=0.1,
    ).to(device)
    ckpt_path = _resolve_model_checkpoint_path(MODELS_DIR, ckpt_name or f"dcrnn_{dataset}.pth")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"  ✓ Loaded {os.path.basename(ckpt_path)}")
    else:
        print(f"  ✗ {os.path.basename(ckpt_path)} not found")
    model.eval()
    return model


def _strip_compiled_prefix(state_dict):
    """Remove '_orig_mod.' prefix added by torch.compile() when saving."""
    if any(k.startswith("_orig_mod.") for k in state_dict):
        return {k.replace("_orig_mod.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def resolve_dataset_checkpoint(models_dir, dataset, dataset_ckpt, generic_ckpt):
    """Prefer dataset-specific checkpoints and skip generic fallback.

    Generic student checkpoints are ambiguous once multiple datasets have been
    trained in the same workspace. Silently loading them during evaluation can
    report metrics for the wrong dataset.
    """
    specific_path = os.path.join(models_dir, dataset_ckpt)
    if os.path.exists(specific_path):
        return dataset_ckpt

    generic_path = os.path.join(models_dir, generic_ckpt)
    if os.path.exists(generic_path):
        print(
            f"  ✗ {dataset_ckpt} not found for dataset '{dataset}'. "
            f"Skipping ambiguous legacy checkpoint {generic_ckpt}."
        )
    else:
        print(f"  ✗ {dataset_ckpt} not found for dataset '{dataset}', skipping")
    return None


def resolve_student_attention_checkpoint(models_dir, dataset, teacher_version, explicit_checkpoint=None):
    """Resolve Student-Attention checkpoints without legacy generic fallback."""
    if explicit_checkpoint:
        return explicit_checkpoint

    for candidate in [
        f"best_student_attention_{dataset}_{teacher_version}.pth",
        f"best_student_attention_{dataset}.pth",
    ]:
        if os.path.exists(os.path.join(models_dir, candidate)):
            return candidate

    print(f"  ✗ best_student_attention_{dataset}_{teacher_version}.pth not found for dataset '{dataset}', skipping")
    return None


def load_student_mlp(num_nodes, ckpt_name, device):
    """Load the original LightweightST (MLP+GCN) student."""
    from models.student import LightweightST
    model = LightweightST(num_nodes=num_nodes, in_steps=12, out_steps=12, channels=32).to(device)
    ckpt_path = _resolve_model_checkpoint_path(MODELS_DIR, ckpt_name)
    if os.path.exists(ckpt_path):
        try:
            sd = _strip_compiled_prefix(torch.load(ckpt_path, map_location=device, weights_only=True))
            model.load_state_dict(sd)
            print(f"  ✓ Loaded {ckpt_name}")
        except Exception as e:
            print(f"  ✗ Failed to load {ckpt_name} (size mismatch?): {e}")
            return None
    else:
        print(f"  ✗ {ckpt_name} not found, skipping")
        return None
    model.eval()
    return model


def load_student_attention(num_nodes, ckpt_name, device, allow_missing=False):
    """Load the AttentionST (MLP+GCN+Self-Attention) student."""
    from models.student_attention import AttentionST
    model = AttentionST(num_nodes=num_nodes, in_steps=12, out_steps=12, channels=32, n_heads=4).to(device)
    ckpt_path = _resolve_model_checkpoint_path(MODELS_DIR, ckpt_name)
    if os.path.exists(ckpt_path):
        sd = _strip_compiled_prefix(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.load_state_dict(sd)
        print(f"  ✓ Loaded {ckpt_name}")
    else:
        if allow_missing:
            print(f"  ✗ {ckpt_name} not found, using untrained weights (--allow-untrained)")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Use --allow-untrained to evaluate with random weights.")
    model.eval()
    return model


def load_teacher(
    num_nodes,
    device,
    dataset="metr-la",
    version="v1",
    teacher_checkpoint=None,
    teacher_unfreeze_layers=None,
    teacher_pool_mode=None,
    teacher_gat_layers=None,
    allow_missing=False,
):
    """Load ST-Chronos Teacher (v1 or v2)."""
    from models.teacher import STChronosTeacher

    model_kwargs = build_teacher_model_kwargs(
        version=version,
        teacher_unfreeze_layers=teacher_unfreeze_layers,
        teacher_pool_mode=teacher_pool_mode,
        teacher_gat_layers=teacher_gat_layers,
    )
    model = STChronosTeacher(
        chronos_model_id="amazon/chronos-t5-small",
        num_nodes=num_nodes,
        prediction_length=12,
        context_length=12,
        use_spatial=True,
        unfreeze_layers=model_kwargs["unfreeze_layers"],
        pool_mode=model_kwargs["pool_mode"],
        gat_layers=model_kwargs["gat_layers"],
    ).to(device)

    if teacher_checkpoint:
        ckpt_filename = os.path.basename(teacher_checkpoint)
        ckpt_path = _resolve_model_checkpoint_path(MODELS_DIR, teacher_checkpoint)
    else:
        ckpt_filename = resolve_teacher_checkpoint(
            models_dir=MODELS_DIR,
            dataset=dataset,
            teacher_checkpoint=teacher_checkpoint,
            version=version,
        )
        ckpt_path = os.path.join(MODELS_DIR, ckpt_filename)

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        ckpt = remap_legacy_teacher_keys(ckpt)
        model.load_state_dict(ckpt, strict=False)
        print(f"  ✓ Loaded {ckpt_filename} ({version})")
    else:
        if allow_missing:
            print(f"  ✗ Teacher checkpoint '{ckpt_filename}' not found, using zero-shot (--allow-untrained)")
        else:
            raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}. Use --allow-untrained to evaluate with random weights.")
    model.float()
    model.eval()
    return model


# =========================================================
# 1. Full Evaluation (Metrics + Latency)
# =========================================================
def evaluate_model(model, test_loader, edge_index, device, model_name,
                   return_attention=False, use_teacher_attn=False, scaler=None,
                   train_true=None):
    """Run full test evaluation for a model."""
    preds, trues = [], []
    latencies = []
    attn_sample = None

    with torch.no_grad():
        for i, (x, y) in enumerate(test_loader):
            x, y = x.to(device), y.to(device)

            start = time.time()
            if use_teacher_attn:
                out, attn = model.forward_with_attention(x, edge_index)
                if i == 0:
                    attn_sample = attn.cpu()
            elif return_attention:
                out, attn = model(x, edge_index, return_attention=True)
                if i == 0:
                    attn_sample = attn.cpu()
            else:
                out = model(x, edge_index)
            end = time.time()

            latencies.append((end - start) * 1000)
            preds.append(out.cpu())
            trues.append(y.cpu())

    preds = torch.cat(preds, dim=0).float().numpy()
    trues = torch.cat(trues, dim=0).float().numpy()
    
    if scaler is not None:
        preds = scaler.inverse_transform(preds)
        trues = scaler.inverse_transform(trues)
        
    mae, rmse, mape, nmae = compute_metrics(preds, trues)
    mase = compute_mase(mae, train_true) if train_true is not None else float("nan")
    avg_latency = np.mean(latencies)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    result = {
        "name": model_name,
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "nmae": float(nmae),
        "mase": None if np.isnan(mase) else float(mase),
        "latency_ms": float(avg_latency),
        "params": int(params),
    }

    print(f"  {model_name}: MAE={mae:.4f}, RMSE={rmse:.4f}, MAPE={mape:.2f}%, "
          f"nMAE={nmae:.4f}, MASE={mase:.4f}, Latency={avg_latency:.2f}ms, Params={params:,}")

    return result, preds, trues, attn_sample


# =========================================================
# Node Selection Helper
# =========================================================
def select_representative_nodes(y_true, y_pred, percentiles=None, n=4):
    """
    Select representative nodes based on per-node MAE percentiles.

    Picks nodes at specified percentiles of the MAE distribution to show
    the full range of model performance (best → worst).

    Args:
        y_true: ground truth [N, T_out]
        y_pred: predictions [N, T_out] (from the main model, e.g. Student-Attn)
        percentiles: list of percentile values (default: [10, 40, 60, 90])
        n: number of nodes to select (used if percentiles is None)
    Returns:
        nodes: sorted list of selected node indices
        node_maes: dict mapping node_idx -> MAE value
    """
    if percentiles is None:
        percentiles = NODE_PERCENTILES

    # Per-node MAE
    per_node_mae = np.mean(np.abs(y_true - y_pred), axis=1)  # [N]
    ranked_indices = np.argsort(per_node_mae)
    N = len(per_node_mae)

    selected = []
    for p in percentiles:
        idx_in_rank = int(p / 100.0 * (N - 1))
        node_idx = ranked_indices[idx_in_rank]
        if node_idx not in selected:
            selected.append(int(node_idx))

    # If duplicates reduced the count, fill with evenly spaced from ranking
    while len(selected) < len(percentiles):
        for candidate in ranked_indices:
            if int(candidate) not in selected:
                selected.append(int(candidate))
                break

    selected.sort()
    node_maes = {int(idx): float(per_node_mae[idx]) for idx in selected}
    return selected, node_maes


# =========================================================
# 2. Prediction Comparison Plot
# =========================================================
def plot_prediction_comparison(predictions_dict, x_sample, y_true_sample,
                               nodes_to_plot, save_path, dataset="metr-la",
                               mode="main", node_maes=None):
    """
    Plot prediction comparison for selected sensor nodes.

    Args:
        predictions_dict: {model_name: prediction_array [N, T_out]}
        x_sample: history [N, T_in]
        y_true_sample: ground truth [N, T_out]
        nodes_to_plot: list of node indices
        save_path: output file path
        dataset: dataset name for axis labels
        mode: "main" (GT + Teacher + Student-Attn only) or
              "full" (all models)
        node_maes: optional dict {node_idx: mae_value} for subtitle annotation
    """
    # Filter models based on mode
    if mode == "main":
        show_models = {"Teacher (ST-Chronos)", "Student-Attn (KD+AT)"}
    else:
        show_models = None  # show all

    n_plots = len(nodes_to_plot)
    ncols = min(2, n_plots)
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5 * nrows))
    if n_plots == 1:
        axes = [axes]
    elif n_plots > 1:
        axes = axes.flatten()
    else:
        return

    time_hist = np.arange(12)
    time_fut = np.arange(11, 24)  # connect at last history point

    ylabel = DATASET_YLABEL.get(dataset, "Value")

    # Style definitions: (color, linestyle, marker, markevery, linewidth)
    style_main = {
        "Teacher (ST-Chronos)": ("#9B59B6", "-.", "s", 3, 1.5),
        "Student-Attn (KD+AT)": ("#2980B9", "-", "o", 3, 2.2),
    }
    style_full = {
        "Teacher (ST-Chronos)": ("#9B59B6", "-.", "s", 3, 1.5),
        "Student-MLP (Baseline)": ("#F39C12", "--", None, None, 1.3),
        "Student-MLP (KD)": ("#E74C3C", "--", "^", 4, 1.3),
        "Student-Attn (KD+AT)": ("#2980B9", "-", "o", 3, 2.0),
    }
    styles = style_main if mode == "main" else style_full

    legend_handles = []

    for i, node_idx in enumerate(nodes_to_plot):
        ax = axes[i]
        last_hist = x_sample[node_idx, -1]

        # -- Shading for history region --
        ax.axvspan(0, 11, alpha=0.06, color='gray', zorder=0)
        ax.axvline(x=11, color='gray', linestyle=':', linewidth=1, alpha=0.7, zorder=1)

        # -- Region labels (only on first subplot) --
        if i == 0:
            ylims = ax.get_ylim()  # will adjust after plotting
            ax.text(5.5, 0.97, "History", transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=8, color='gray', fontstyle='italic')
            ax.text(17.5, 0.97, "Forecast", transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=8, color='gray', fontstyle='italic')

        # -- History line --
        h_line, = ax.plot(time_hist, x_sample[node_idx], 'k-',
                          linewidth=1.5, alpha=0.6, zorder=2)

        # -- Ground Truth --
        gt_line = np.concatenate([[last_hist], y_true_sample[node_idx]])
        gt_handle, = ax.plot(time_fut, gt_line, color='#27AE60', linestyle='-',
                             linewidth=1.8, alpha=0.85, zorder=3)

        # -- Model predictions --
        for model_name, pred_arr in predictions_dict.items():
            if pred_arr is None:
                continue
            if show_models is not None and model_name not in show_models:
                continue
            color, ls, marker, mevery, lw = styles.get(
                model_name, ("#333333", "-", None, None, 1.2))
            pred_line = np.concatenate([[last_hist], pred_arr[node_idx]])
            ax.plot(time_fut, pred_line, color=color, linestyle=ls,
                    marker=marker, markevery=mevery, markersize=5,
                    linewidth=lw, zorder=4)

        # -- Title with MAE annotation --
        if node_maes and node_idx in node_maes:
            title = f"Node {node_idx}  (MAE: {node_maes[node_idx]:.2f})"
        else:
            title = f"Node {node_idx}"
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, alpha=0.25, zorder=0)

    # -- Collect legend handles from last subplot --
    # Build legend manually for consistency
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color='k', linewidth=1.5, alpha=0.6, label='History'),
        Line2D([0], [0], color='#27AE60', linewidth=1.8, label='Ground Truth'),
    ]
    for model_name in styles:
        if model_name in predictions_dict and predictions_dict[model_name] is not None:
            color, ls, marker, _, lw = styles[model_name]
            legend_items.append(
                Line2D([0], [0], color=color, linestyle=ls, marker=marker,
                       markersize=5, linewidth=lw, label=model_name)
            )

    # -- Hide unused subplots --
    for j in range(len(nodes_to_plot), len(axes)):
        axes[j].set_visible(False)

    for ax in axes:
        if ax.get_visible():
            ax.set_xlabel("Time Steps", fontsize=10)

    # -- Legend outside plot area (bottom center) --
    fig.legend(handles=legend_items, loc='upper center',
               bbox_to_anchor=(0.5, -0.02), ncol=len(legend_items),
               fontsize='small', frameon=True, fancybox=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Prediction plot saved ({mode}): {save_path}")
    plt.close()


# =========================================================
# 3. Loss Curve Plot
# =========================================================
def plot_loss_curves(log_data, save_path):
    """
    Plot validation loss curves from training log data.
    
    Args:
        log_data: dict with keys like 'student_mlp_kd', 'student_attn_kd_at', etc.
                  each value is a list of (epoch, val_loss) tuples
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    styles = {
        "Student-MLP (KD)": ("#E74C3C", "--", "o"),
        "Student-Attn (KD+AT)": ("#2980B9", "-", "s"),
        "Student-MLP (Baseline)": ("#F39C12", ":", "^"),
        "Student-Attn (Baseline)": ("#27AE60", "-.", "D"),
    }

    for name, data in log_data.items():
        if data:
            epochs = [d[0] for d in data]
            losses = [d[1] for d in data]
            color, ls, marker = styles.get(name, ("#333", "-", "o"))
            ax.plot(epochs, losses, color=color, linestyle=ls, marker=marker,
                    label=name, linewidth=2, markersize=5, alpha=0.8)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Validation Loss (MSE)", fontsize=12)
    ax.set_title("Validation Loss Convergence", fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Loss curve saved: {save_path}")
    plt.close()


# =========================================================
# 4. Attention Heatmap Comparison
# =========================================================
def plot_attention_heatmaps(teacher_attn, student_attn, save_path, 
                             top_n=30):
    """
    Compare Teacher GAT attention vs Student Self-Attention as heatmaps.
    Shows top_n x top_n submatrix for visibility.
    
    Args:
        teacher_attn: [B, heads, N, N] or None
        student_attn: [B, heads, N, N]
        top_n: number of nodes to show (full NxN is too dense)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Average across heads, take first batch
    def prepare_attn(attn):
        if attn is None:
            return None
        a = attn[0].mean(dim=0).float().numpy()  # [N, N]
        return a[:top_n, :top_n]

    t_attn = prepare_attn(teacher_attn)
    s_attn = prepare_attn(student_attn)

    # Teacher
    if t_attn is not None:
        im1 = axes[0].imshow(t_attn, cmap='YlOrRd', aspect='auto')
        axes[0].set_title("Teacher (GAT Attention)", fontsize=13, fontweight='bold')
        axes[0].set_xlabel("Target Node")
        axes[0].set_ylabel("Source Node")
        plt.colorbar(im1, ax=axes[0], fraction=0.046)
    else:
        axes[0].text(0.5, 0.5, "Teacher attention\nnot available",
                     ha='center', va='center', fontsize=14)
        axes[0].set_title("Teacher (GAT Attention)", fontsize=13)

    # Student
    if s_attn is not None:
        im2 = axes[1].imshow(s_attn, cmap='YlOrRd', aspect='auto')
        axes[1].set_title("Student (Self-Attention)", fontsize=13, fontweight='bold')
        axes[1].set_xlabel("Target Node")
        axes[1].set_ylabel("Source Node")
        plt.colorbar(im2, ax=axes[1], fraction=0.046)

    plt.suptitle(f"Spatial Attention Maps (Top {top_n} Nodes)", 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Attention heatmap saved: {save_path}")
    plt.close()


# =========================================================
# 5. Model Size Comparison Bar Chart  
# =========================================================
def plot_model_comparison(results, save_path):
    """Bar chart comparing MAE vs Params for all models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    names = [r["name"] for r in results]
    maes = [r["mae"] for r in results]
    params = [r["params"] for r in results]
    latencies = [r["latency_ms"] for r in results]
    
    colors = ['#9B59B6', '#F39C12', '#E74C3C', '#2980B9'][:len(results)]

    # MAE comparison
    bars1 = ax1.bar(range(len(names)), maes, color=colors, alpha=0.85, edgecolor='white')
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
    ax1.set_ylabel("MAE ↓", fontsize=12)
    ax1.set_title("Forecasting Accuracy (MAE)", fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars1, maes):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                 f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Params comparison (log scale)
    bars2 = ax2.bar(range(len(names)), params, color=colors, alpha=0.85, edgecolor='white')
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
    ax2.set_ylabel("Parameters (log scale)", fontsize=12)
    ax2.set_title("Model Size", fontsize=13, fontweight='bold')
    ax2.set_yscale('log')
    ax2.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars2, params):
        if val >= 1e6:
            label = f'{val/1e6:.1f}M'
        elif val >= 1e3:
            label = f'{val/1e3:.1f}K'
        else:
            label = str(val)
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() * 1.2,
                 label, ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Model comparison saved: {save_path}")
    plt.close()


# =========================================================
# 6. Parse training log to extract loss curves  
# =========================================================
def parse_training_log(log_text):
    """
    Parse training log text to extract per-epoch validation losses.
    
    Handles multiple formats:
      - Epoch X/Y | ... | Val: 191.5155 | MAE: 8.17 ...
      - (with or without leading whitespace/indentation)
    
    Returns: list of (epoch, val_loss, mae) tuples
    """
    import re
    results = []
    # Flexible pattern: handles optional whitespace, pipes, and varied spacing
    pattern = r'Epoch\s+(\d+)/\d+.*?Val:\s*([\d.]+).*?MAE:\s*([\d.]+)'
    
    for line in log_text.strip().split('\n'):
        match = re.search(pattern, line.strip())
        if match:
            epoch = int(match.group(1))
            val_loss = float(match.group(2))
            mae = float(match.group(3))
            results.append((epoch, val_loss, mae))
    
    return results


# =========================================================
# CLI / Checkpoint Resolution
# =========================================================
def build_arg_parser():
    parser = argparse.ArgumentParser(description="ST-Chronos Full Evaluation Suite")
    parser.add_argument("--skip-teacher", action="store_true",
                        help="Skip teacher model evaluation")
    parser.add_argument("--plots-only", action="store_true",
                        help="Only generate plots from saved results (skip inference)")
    parser.add_argument("--log-file", type=str, default=None,
                        help="Path to training log file for loss curve extraction")
    parser.add_argument("--dataset", type=str, default="metr-la",
                        choices=["metr-la", "pems-bay", "solar-al", "sdwpf", "acn-ev", "pems04", "pems03", "ecl", "gefcom-wind", "opsd-wind", "opsd-solar", "ercot"],
                        help="Dataset to evaluate")
    parser.add_argument("--teacher-version", type=str, default="v1",
                        choices=["v1", "v2"],
                        help="Teacher version: v1 (frozen+meanpool+1GAT) or v2 (unfreeze+attnpool+2GAT)")
    parser.add_argument("--teacher-checkpoint", type=str, default=None,
                        help="Explicit teacher checkpoint filename to evaluate")
    parser.add_argument("--teacher-unfreeze-layers", type=int, default=None,
                        help="Explicit teacher encoder unfreeze depth for candidate evaluation")
    parser.add_argument("--teacher-pool-mode", type=str, default=None, choices=["mean", "attention"],
                        help="Explicit teacher pooling mode for candidate evaluation")
    parser.add_argument("--teacher-gat-layers", type=int, default=None,
                        help="Explicit teacher GAT depth for candidate evaluation")
    parser.add_argument("--teacher-only", action="store_true",
                        help="Evaluate only the teacher model")
    parser.add_argument("--dcrnn-checkpoint", type=str, default=None,
                        help="Explicit DCRNN checkpoint filename to evaluate")
    parser.add_argument("--student-baseline-checkpoint", type=str, default=None,
                        help="Explicit Student-MLP baseline checkpoint filename to evaluate")
    parser.add_argument("--student-kd-checkpoint", type=str, default=None,
                        help="Explicit Student-MLP KD checkpoint filename to evaluate")
    parser.add_argument("--student-attn-kd-checkpoint", type=str, default=None,
                        help="Explicit Student-Attention KD checkpoint filename to evaluate")
    parser.add_argument("--student-attn-baseline-checkpoint", type=str, default=None,
                        help="Explicit Student-Attention baseline checkpoint filename to evaluate")
    parser.add_argument("--allow-untrained", action="store_true",
                        help="Allow loading untrained/random weights when checkpoint missing (for debugging)")
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip plot/image generation")
    parser.add_argument("--results-json", type=str, default=None,
                        help="Optional output path for the evaluation JSON")
    parser.add_argument("--sample-idx", type=int, default=SAMPLE_INDEX,
                        help="Test sample index to visualize")
    parser.add_argument("--normalize", action="store_true",
                        help="Apply Z-score normalization inversely for plots and metrics")
    parser.add_argument("--per-node-norm", action="store_true",
                        help="Use per-node Z-score (recommended for heterogeneous nodes)")
    return parser


def parse_args(argv=None):
    return build_arg_parser().parse_args(argv)


def resolve_checkpoint_paths(args, models_dir=MODELS_DIR):
    teacher_checkpoint = args.teacher_checkpoint
    dcrnn_checkpoint = args.dcrnn_checkpoint or f"dcrnn_{args.dataset}.pth"

    baseline_path = args.student_baseline_checkpoint or resolve_dataset_checkpoint(
        models_dir=models_dir,
        dataset=args.dataset,
        dataset_ckpt=f"student_baseline_{args.dataset}.pth",
        generic_ckpt="student_baseline.pth",
    )
    kd_path = args.student_kd_checkpoint or resolve_dataset_checkpoint(
        models_dir=models_dir,
        dataset=args.dataset,
        dataset_ckpt=f"best_student_{args.dataset}.pth",
        generic_ckpt="best_student.pth",
    )

    attn_path = resolve_student_attention_checkpoint(
        models_dir=models_dir,
        dataset=args.dataset,
        teacher_version=args.teacher_version,
        explicit_checkpoint=args.student_attn_kd_checkpoint,
    )

    attn_baseline_path = args.student_attn_baseline_checkpoint or f"student_attention_baseline_{args.dataset}.pth"

    return {
        "teacher_checkpoint": teacher_checkpoint,
        "dcrnn_checkpoint": dcrnn_checkpoint,
        "student_baseline_checkpoint": baseline_path,
        "student_kd_checkpoint": kd_path,
        "student_attn_kd_checkpoint": attn_path,
        "student_attn_baseline_checkpoint": attn_baseline_path,
    }


# =========================================================
# Main
# =========================================================
def main():
    args = parse_args()
    checkpoint_paths = resolve_checkpoint_paths(args)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PAPER_IMG_DIR, exist_ok=True)

    print("=" * 60)
    print("ST-Chronos Comprehensive Evaluation Suite")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Dataset: {args.dataset}")
    print(f"Output: {OUTPUT_DIR}")
    print()

    # =====================================================
    # Load Data
    # =====================================================
    print("[1/6] Loading Data...")
    data_tensor, edge_index, edge_weight, _ = load_traffic_data(args.dataset)
    num_nodes = data_tensor.shape[1]

    if getattr(args, "normalize", False):
        print("  Normalizing data using StandardScaler (fitted on train split only)...")
        scaler = get_scaler(data_tensor, train_ratio=0.7, per_node=args.per_node_norm)
        data_tensor = scaler.transform(data_tensor)
    else:
        scaler = None

    L = len(data_tensor)
    train_end = int(L * 0.7)
    test_start = int(L * 0.8)
    train_true = data_tensor[:train_end]
    if scaler is not None:
        train_true = scaler.inverse_transform(train_true)
    train_true = train_true.squeeze(-1) if train_true.ndim == 3 and train_true.shape[-1] == 1 else train_true
    test_data = data_tensor[test_start:]
    
    test_dataset = SlidingWindowDataset(test_data, input_len=12, output_len=12)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    edge_index = edge_index.to(DEVICE)
    
    # Clamp sample_idx to valid range
    sample_idx = min(args.sample_idx, len(test_dataset) - 1)
    
    print(f"  Nodes: {num_nodes}, Test samples: {len(test_dataset)}")
    print(f"  Sample index: {sample_idx}")

    # Get a specific sample for visualization
    viz_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    viz_iter = iter(viz_loader)
    for _ in range(sample_idx):
        next(viz_iter)
    x_viz, y_viz = next(viz_iter)
    x_viz_np = x_viz[0].float().numpy()   # [N, 12]
    y_viz_np = y_viz[0].float().numpy()   # [N, 12]
    
    if scaler is not None:
        x_viz_np = scaler.inverse_transform(x_viz_np)
        y_viz_np = scaler.inverse_transform(y_viz_np)

    # =====================================================
    # Load & Evaluate Models
    # =====================================================
    print("\n[2/6] Loading & Evaluating Models...")
    
    all_results = []
    predictions = {}
    teacher_attn = None
    student_attn = None

    # --- DCRNN Baseline ---
    dcrnn_filename = checkpoint_paths["dcrnn_checkpoint"]
    dcrnn_ckpt = _resolve_model_checkpoint_path(MODELS_DIR, dcrnn_filename)
    if not args.teacher_only and os.path.exists(dcrnn_ckpt):
        print("  Loading DCRNN (Baseline)...")
        dcrnn_model = load_dcrnn(num_nodes, args.dataset, DEVICE, dcrnn_filename)
        result, _, _, _ = evaluate_model(
            dcrnn_model, test_loader, edge_index, DEVICE, "DCRNN (Baseline)", scaler=scaler,
            train_true=train_true
        )
        all_results.append(result)
        with torch.no_grad():
            p, _ = dcrnn_model.forward_with_attention(x_viz.to(DEVICE), edge_index)
            p_np = p[0].cpu().float().numpy()
            if scaler is not None:
                p_np = scaler.inverse_transform(p_np)
            predictions["DCRNN (Baseline)"] = p_np

    # --- Teacher ---
    if not args.skip_teacher:
        try:
            print("  Loading Teacher...")
            teacher = load_teacher(
                num_nodes,
                DEVICE,
                args.dataset,
                version=args.teacher_version,
                teacher_checkpoint=args.teacher_checkpoint,
                teacher_unfreeze_layers=args.teacher_unfreeze_layers,
                teacher_pool_mode=args.teacher_pool_mode,
                teacher_gat_layers=args.teacher_gat_layers,
            )
            result, preds, trues, t_attn = evaluate_model(
                teacher, test_loader, edge_index, DEVICE, "Teacher (ST-Chronos)",
                use_teacher_attn=True, scaler=scaler, train_true=train_true
            )
            all_results.append(result)
            teacher_attn = t_attn
            
            # Get viz prediction
            with torch.no_grad():
                p, _ = teacher.forward_with_attention(x_viz.to(DEVICE), edge_index)
                p_np = p[0].cpu().float().numpy()
                if scaler is not None:
                    p_np = scaler.inverse_transform(p_np)
                predictions["Teacher (ST-Chronos)"] = p_np
        except Exception as e:
            print(f"  ✗ Teacher evaluation failed: {e}")
    else:
        print("  Skipping Teacher (--skip-teacher)")

    # --- Student-MLP (Baseline) ---
    baseline_path = checkpoint_paths["student_baseline_checkpoint"]
    if not args.teacher_only and baseline_path is not None:
        print("  Loading Student-MLP (Baseline)...")
        student_base = load_student_mlp(num_nodes, baseline_path, DEVICE)
        if student_base is not None:
            result, _, _, _ = evaluate_model(
                student_base, test_loader, edge_index, DEVICE, "Student-MLP (Baseline)",
                scaler=scaler, train_true=train_true
            )
            all_results.append(result)
            with torch.no_grad():
                p = student_base(x_viz.to(DEVICE), edge_index)
                p_np = p[0].cpu().float().numpy()
                if scaler is not None:
                    p_np = scaler.inverse_transform(p_np)
                predictions["Student-MLP (Baseline)"] = p_np

    # --- Student-MLP (KD) ---
    kd_path = checkpoint_paths["student_kd_checkpoint"]
    if not args.teacher_only and kd_path is not None:
        print("  Loading Student-MLP (KD)...")
        student_kd = load_student_mlp(num_nodes, kd_path, DEVICE)
        if student_kd is not None:
            result, _, _, _ = evaluate_model(
                student_kd, test_loader, edge_index, DEVICE, "Student-MLP (KD)",
                scaler=scaler, train_true=train_true
            )
            all_results.append(result)
            with torch.no_grad():
                p = student_kd(x_viz.to(DEVICE), edge_index)
                p_np = p[0].cpu().float().numpy()
                if scaler is not None:
                    p_np = scaler.inverse_transform(p_np)
                predictions["Student-MLP (KD)"] = p_np

    # --- Student-Attention (KD+AT) ---
    # Training script saves as: best_student_attention_{dataset}_{tag}.pth
    # where tag = "v1" (default chronos) or "dcrnn_v1" etc.
    attn_candidates = [args.student_attn_kd_checkpoint] if args.student_attn_kd_checkpoint else [
        f"best_student_attention_{args.dataset}_{args.teacher_version}.pth",
        f"best_student_attention_{args.dataset}.pth",
    ]
    attn_path = checkpoint_paths["student_attn_kd_checkpoint"]
    if not args.teacher_only and attn_path is not None:
        print("  Loading Student-Attention (KD+AT)...")
        student_attn_model = load_student_attention(num_nodes, attn_path, DEVICE)
        result, _, _, s_attn = evaluate_model(
            student_attn_model, test_loader, edge_index, DEVICE, "Student-Attn (KD+AT)",
            return_attention=True, scaler=scaler, train_true=train_true
        )
        all_results.append(result)
        student_attn = s_attn
        with torch.no_grad():
            p, _ = student_attn_model(x_viz.to(DEVICE), edge_index, return_attention=True)
            p_np = p[0].cpu().float().numpy()
            if scaler is not None:
                p_np = scaler.inverse_transform(p_np)
            predictions["Student-Attn (KD+AT)"] = p_np
    else:
        print(f"  ✗ Student-Attention checkpoint not found. Tried: {attn_candidates}")

    # --- Student-Attention (Baseline, no KD) ---
    attn_baseline_path = checkpoint_paths["student_attn_baseline_checkpoint"]
    if not args.teacher_only and os.path.exists(_resolve_model_checkpoint_path(MODELS_DIR, attn_baseline_path)):
        print("  Loading Student-Attention (Baseline)...")
        student_attn_base = load_student_attention(num_nodes, attn_baseline_path, DEVICE)
        result, _, _, _ = evaluate_model(
            student_attn_base, test_loader, edge_index, DEVICE, "Student-Attn (Baseline)",
            scaler=scaler, train_true=train_true
        )
        all_results.append(result)
        with torch.no_grad():
            p = student_attn_base(x_viz.to(DEVICE), edge_index)
            if isinstance(p, tuple):
                p = p[0]
            p_np = p[0].cpu().float().numpy()
            if scaler is not None:
                p_np = scaler.inverse_transform(p_np)
            predictions["Student-Attn (Baseline)"] = p_np

    # =====================================================
    # Print Results Table
    # =====================================================
    print("\n[3/6] Results Summary")
    print("=" * 90)
    print(f"{'Model':<30} {'MAE':>8} {'RMSE':>8} {'MAPE%':>8} {'nMAE':>7} {'MASE':>7} {'Latency':>10} {'Params':>12}")
    print("-" * 100)
    for r in all_results:
        nmae_val = r.get("nmae", float("nan"))
        mase_val = r.get("mase")
        mase_str = f"{mase_val:>6.4f}" if mase_val is not None else "   N/A"
        print(f"{r['name']:<30} {r['mae']:>8.4f} {r['rmse']:>8.4f} {r['mape']:>7.2f}% "
              f"{nmae_val:>6.4f} {mase_str} {r['latency_ms']:>8.2f}ms {r['params']:>11,}")
    print("=" * 100)

    # Save results as JSON
    json_path = args.results_json or os.path.join(OUTPUT_DIR, f"results_{args.dataset}.json")
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"  ✓ Results saved: {json_path}")

    # =====================================================
    # Generate Plots
    # =====================================================
    if args.skip_plots:
        print("\n[4/6] Plot generation skipped (--skip-plots)")
        print("\n" + "=" * 60)
        print("EVALUATION COMPLETE")
        print(f"All outputs saved to: {OUTPUT_DIR}")
        print("=" * 60)
        return

    print("\n[4/6] Generating Prediction Comparison Plots...")
    import shutil

    # Select representative nodes based on Student-Attn MAE
    # (fallback to evenly-spaced if Student-Attn not available)
    node_maes = None
    if "Student-Attn (KD+AT)" in predictions and predictions["Student-Attn (KD+AT)"] is not None:
        nodes_to_plot, node_maes = select_representative_nodes(
            y_viz_np, predictions["Student-Attn (KD+AT)"])
        print(f"  Selected nodes (by MAE percentile): {nodes_to_plot}")
        for nid, mae_val in node_maes.items():
            print(f"    Node {nid}: MAE = {mae_val:.3f}")
    else:
        # Fallback to evenly spaced
        nodes_to_plot = [int(i * num_nodes / 4) for i in range(4)]
        print(f"  Fallback nodes (evenly spaced): {nodes_to_plot}")

    # Main figure (paper body): GT + Teacher + Student-Attn only
    pred_main_path = os.path.join(OUTPUT_DIR, f"prediction_comparison_{args.dataset}.png")
    plot_prediction_comparison(predictions, x_viz_np, y_viz_np, nodes_to_plot,
                               pred_main_path, dataset=args.dataset,
                               mode="main", node_maes=node_maes)

    # Full figure (supplementary): all models
    pred_full_path = os.path.join(OUTPUT_DIR, f"prediction_comparison_{args.dataset}_full.png")
    plot_prediction_comparison(predictions, x_viz_np, y_viz_np, nodes_to_plot,
                               pred_full_path, dataset=args.dataset,
                               mode="full", node_maes=node_maes)

    # Copy main figure to paper images
    pred_paper = os.path.join(PAPER_IMG_DIR, f"prediction_comparison_{args.dataset}.png")
    shutil.copy2(pred_main_path, pred_paper)
    print(f"  ✓ Copied main figure to paper: {pred_paper}")

    print("\n[5/6] Generating Attention Heatmaps...")
    if student_attn is not None:
        attn_path_out = os.path.join(OUTPUT_DIR, "attention_heatmap.png")
        plot_attention_heatmaps(teacher_attn, student_attn, attn_path_out)
        attn_paper = os.path.join(PAPER_IMG_DIR, "attention_heatmap.png")
        shutil.copy2(attn_path_out, attn_paper)
    else:
        print("  ⊘ Student attention not available (skipping)")

    print("\n[6/6] Generating Model Comparison Charts...")
    if len(all_results) >= 2:
        comp_path = os.path.join(OUTPUT_DIR, "model_comparison.png")
        plot_model_comparison(all_results, comp_path)
        comp_paper = os.path.join(PAPER_IMG_DIR, "model_comparison.png")
        shutil.copy2(comp_path, comp_paper)
    
    # Loss curve from log file
    log_file = args.log_file
    
    # Auto-detect log file if not specified
    if log_file is None:
        for candidate in ["train.log", "training.log", "nohup.out"]:
            candidate_path = os.path.join(BASE_DIR, candidate)
            if os.path.exists(candidate_path):
                log_file = candidate_path
                print(f"\n  Auto-detected log file: {log_file}")
                break
    
    if log_file:
        if os.path.exists(log_file):
            print(f"  Parsing training log: {log_file}")
            with open(log_file) as f:
                log_text = f.read()
            
            print(f"  Log file: {len(log_text)} chars, {log_text.count(chr(10))} lines")
            parsed = parse_training_log(log_text)
            print(f"  Parsed {len(parsed)} epoch entries")
            
            if parsed:
                log_data = {"Student-Attn (KD+AT)": [(e, v) for e, v, _ in parsed]}
                loss_path = os.path.join(OUTPUT_DIR, "loss_curve.png")
                plot_loss_curves(log_data, loss_path)
                loss_paper = os.path.join(PAPER_IMG_DIR, "loss_curve.png")
                shutil.copy2(loss_path, loss_paper)
            else:
                print("  ✗ No epoch entries found! Showing first 3 lines:")
                for line in log_text.strip().split('\n')[:3]:
                    print(f"    > {line[:120]}")
                print("  Expected: 'Epoch X/Y ... Val: 123.45 ... MAE: 7.89'")
        else:
            print(f"  ✗ Log file not found: {log_file}")
    else:
        print("\n  ⊘ No --log-file specified and no log file auto-detected")
        print("    To generate loss curve, save training output to a file:")
        print("    python train_distill_attention.py 2>&1 | tee train.log")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print(f"Paper images copied to: {PAPER_IMG_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
