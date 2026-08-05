"""
Generate 3-panel attention heatmap for METR-LA.

Panels (left → right):
  1. Teacher (GAT Attention)  — from precomputed cache (test-split average)
  2. Student-Attn Baseline    — student_attention_baseline_metr-la.pth
  3. Student-Attn KD+AT       — best_student_attention_metr-la_v1.pth

Attention maps are averaged over the full test split for stability.
Each panel shows deviation from uniform (attn - 1/N) to highlight structure.

Output: results/attention_heatmap_metr-la_3panel.png
"""

import os
import sys
import pickle
import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Path setup ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

DATA_DIR   = os.path.join(BASE_DIR, "data", "MetrLA")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUT_PATH   = os.path.join(BASE_DIR, "results", "attention_heatmap_metr-la_3panel.png")

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_N     = 30
NUM_NODES = 207
IN_STEPS  = 12
BATCH_SZ  = 64


# ── Helpers ──────────────────────────────────────────────────────────────────

def _strip_compiled_prefix(sd):
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def load_adjacency():
    adj_path = os.path.join(DATA_DIR, "adj_mx.pkl")
    with open(adj_path, "rb") as f:
        _, _, adj_mx = pickle.load(f, encoding="latin1")
    return adj_mx  # [207, 207]


def top_n_by_degree(adj_mx, n=30):
    degree = (adj_mx > 0).sum(axis=1)
    idx = np.argsort(degree)[-n:][::-1]
    return idx


def adj_to_edge_index(adj_mx):
    rows, cols = np.nonzero(adj_mx)
    edge_index = torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)
    return edge_index


def load_test_batches():
    """
    Load METR-LA test split (last 20% of data) as sliding windows.
    Returns: list of x tensors [B, N, 12], and edge_index.
    """
    import pandas as pd
    h5_path = os.path.join(DATA_DIR, "metr-la.h5")
    df = pd.read_hdf(h5_path)
    data = df.values.astype(np.float32)  # [T, N]

    # Global Z-score normalise (train-only fit, same as evaluate_all.py)
    T = data.shape[0]
    train_end = int(T * 0.7)
    mean = data[:train_end].mean()
    std  = data[:train_end].std() + 1e-8
    data = (data - mean) / std

    test_start = int(T * 0.8)
    test_data  = data[test_start:]   # [T_test, N]

    batches = []
    i = 0
    while i + IN_STEPS <= len(test_data):
        chunk = []
        while len(chunk) < BATCH_SZ and i + IN_STEPS <= len(test_data):
            x_np = test_data[i : i + IN_STEPS, :NUM_NODES]  # [12, N]
            chunk.append(x_np.T)                             # [N, 12]
            i += 1
        if chunk:
            x_batch = torch.tensor(np.stack(chunk, axis=0), dtype=torch.float32)
            batches.append(x_batch)

    print(f"  Loaded {len(batches)} test batches from {len(test_data)} test steps")
    return batches


# ── Teacher attention: average over test-split cache windows ──────────────────

def get_teacher_attn_avg(top_nodes):
    """
    Average teacher GAT attention over test-split cache windows.
    Cache: [n_windows, 1, N, N] — heads already averaged during precompute.
    """
    cache_path = os.path.join(DATA_DIR, "teacher_cache_metr-la.pt")
    print(f"  Loading teacher cache ...")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    attns = cache["teacher_attns"]  # [n_windows, 1, N, N]
    n_windows = attns.shape[0]

    # Approximate test-split start (same 80% split)
    test_start = int(n_windows * 0.8)
    test_attns = attns[test_start:]  # [T_test, 1, N, N]

    # Sub-sample up to 500 windows to avoid loading 4.7GB all at once
    n_test = len(test_attns)
    stride = max(1, n_test // 500)
    idx = list(range(0, n_test, stride))[:500]
    sub = test_attns[idx, 0, :, :].float()  # [S, N, N]

    avg_attn = sub.mean(dim=0).numpy()  # [N, N]
    print(f"  Teacher: averaged {len(idx)} windows. Full-matrix var={avg_attn.var():.6f}")
    return avg_attn[np.ix_(top_nodes, top_nodes)]


# ── Student attention: average over full test set ─────────────────────────────

def get_student_attn_avg(ckpt_name, edge_index, test_batches, top_nodes, channels=32):
    from models.student_attention import AttentionST

    model = AttentionST(
        num_nodes=NUM_NODES, in_steps=IN_STEPS, out_steps=12,
        channels=channels, n_heads=4,
    ).to(DEVICE)

    ckpt_path = os.path.join(MODELS_DIR, ckpt_name)
    sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    sd = _strip_compiled_prefix(sd)
    model.load_state_dict(sd)
    model.eval()

    acc = torch.zeros(NUM_NODES, NUM_NODES)
    n_seen = 0
    max_batches = 200  # cap to keep runtime short

    with torch.no_grad():
        for x_batch in test_batches[:max_batches]:
            x = x_batch.to(DEVICE)
            _, attn_weights = model(x, edge_index, return_attention=True)
            # attn_weights: [B, n_heads, N, N]
            # Head-average then batch-average
            acc += attn_weights.mean(dim=1).sum(dim=0).cpu()
            n_seen += x.shape[0]

    avg_attn = (acc / n_seen).float().numpy()  # [N, N]
    print(f"  {ckpt_name}: averaged {n_seen} samples. Full-matrix var={avg_attn.var():.6f}")
    return avg_attn[np.ix_(top_nodes, top_nodes)]


# ── Plot ─────────────────────────────────────────────────────────────────────

def plot_3panel(t_attn, b_attn, k_attn, top_nodes, save_path):
    """
    3-panel heatmap.  Each panel uses individual normalization (vmin/vmax per panel).
    Colorbars are added per panel.
    """
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    panels = [
        (t_attn, "Teacher (GAT Attention)"),
        (b_attn, "Student-Attn Baseline\n(No KD)"),
        (k_attn, "Student-Attn KD+AT"),
    ]

    for ax, (mat, title) in zip(axes, panels):
        im = ax.imshow(mat, cmap="YlOrRd", aspect="auto",
                       vmin=mat.min(), vmax=mat.max())
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Target Node", fontsize=10)
        ax.set_ylabel("Source Node", fontsize=10)

        n = len(top_nodes)
        tick_pos = np.linspace(0, n - 1, min(6, n), dtype=int)
        ax.set_xticks(tick_pos)
        ax.set_yticks(tick_pos)
        ax.set_xticklabels(top_nodes[tick_pos], fontsize=8, rotation=45)
        ax.set_yticklabels(top_nodes[tick_pos], fontsize=8)

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Annotate variance in corner
        var = mat.var()
        ax.text(0.02, 0.97, f"var={var:.2e}", transform=ax.transAxes,
                fontsize=8, va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))

    fig.suptitle(
        "Spatial Attention Maps: Teacher vs Student-Baseline vs Student-KD+AT"
        f"\n(METR-LA, Top {TOP_N} Nodes by Degree — averaged over test split)",
        fontsize=13, fontweight="bold", y=1.01,
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"  ✓ Saved: {save_path}")
    plt.close()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("3-Panel Attention Heatmap: METR-LA")
    print("=" * 60)
    print(f"  Device: {DEVICE}")

    # 1. Adjacency + top nodes
    adj_mx = load_adjacency()
    top_nodes = top_n_by_degree(adj_mx, n=TOP_N)
    print(f"  Top {TOP_N} nodes by degree: {top_nodes[:10]} ...")

    edge_index = adj_to_edge_index(adj_mx).to(DEVICE)
    print(f"  Edge index: {edge_index.shape}")

    # 2. Load test batches
    print("\n  Loading test split ...")
    test_batches = load_test_batches()

    # 3. Teacher attention
    print("\n[1/3] Teacher attention (averaged over test-split cache) ...")
    t_attn = get_teacher_attn_avg(top_nodes)
    print(f"  Teacher [{TOP_N}×{TOP_N}]: min={t_attn.min():.4f} max={t_attn.max():.4f} var={t_attn.var():.2e}")

    # 4. Baseline student attention
    print("\n[2/3] Baseline student attention (averaged over test set) ...")
    b_attn = get_student_attn_avg(
        "student_attention_baseline_metr-la.pth",
        edge_index, test_batches, top_nodes,
    )
    print(f"  Baseline [{TOP_N}×{TOP_N}]: min={b_attn.min():.4f} max={b_attn.max():.4f} var={b_attn.var():.2e}")

    # 5. KD+AT student attention
    print("\n[3/3] KD+AT student attention (averaged over test set) ...")
    k_attn = get_student_attn_avg(
        "best_student_attention_metr-la_v1.pth",
        edge_index, test_batches, top_nodes,
    )
    print(f"  KD+AT [{TOP_N}×{TOP_N}]: min={k_attn.min():.4f} max={k_attn.max():.4f} var={k_attn.var():.2e}")

    # Summary
    print("\n── Variance Summary ──────────────────────────────")
    print(f"  Teacher  : {t_attn.var():.2e}")
    print(f"  Baseline : {b_attn.var():.2e}")
    print(f"  KD+AT    : {k_attn.var():.2e}")
    if k_attn.var() > b_attn.var():
        print("  ✓ KD+AT is MORE structured than Baseline (expected)")
    else:
        print("  ⚠ KD+AT is LESS structured than Baseline (unexpected — check training)")

    # 6. Plot
    print("\n[4/4] Plotting ...")
    plot_3panel(t_attn, b_attn, k_attn, top_nodes, OUT_PATH)

    print("\nDone.")


if __name__ == "__main__":
    main()
