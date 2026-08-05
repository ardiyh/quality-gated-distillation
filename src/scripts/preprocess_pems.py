"""
Preprocess PEMS03/PEMS04 datasets for ST-Chronos framework.

Input  (data/PEMS04/ or data/PEMS03/):
  pems04.npz       — (T, N, C) array; we use channel 0 (traffic flow)
  pems04_adj.csv   — adjacency list: from_id, to_id, cost

Output:
  pems04.h5        — HDF5 [Time × Nodes] traffic flow
  adj_mx_pems04.pkl — [sensor_ids, sensor_id_to_ind, adj_mx] Gaussian-kernel adj

Usage:
  python scripts/preprocess_pems.py --dataset pems04
  python scripts/preprocess_pems.py --dataset pems03
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import pickle


def report_normalization_stats(df, dataset_name, train_ratio=0.7):
    """Report per-node stats and recommend global vs per-node normalization."""
    data = df.values.astype(np.float32)
    n_train = int(len(data) * train_ratio)
    train = data[:n_train]

    node_mean = train.mean(axis=0)
    node_std  = train.std(axis=0)
    cv_mean   = node_mean.std() / (abs(node_mean.mean()) + 1e-8)
    cv_std    = node_std.std()  / (node_std.mean() + 1e-8)

    print("\n" + "-" * 55)
    print(f"  NORMALIZATION STATS: {dataset_name}")
    print(f"  Train timesteps : {n_train:,} / {len(data):,}")
    print(f"  Global mean/std : {train.mean():.4f} / {train.std():.4f}")
    print(f"  Per-node mean   : [{node_mean.min():.4f}, {node_mean.max():.4f}]  CV={cv_mean:.2f}")
    print(f"  Per-node std    : [{node_std.min():.4f},  {node_std.max():.4f}]  CV={cv_std:.2f}")
    if cv_mean > 0.5 or cv_std > 0.5:
        print(f"  ► Recommendation: --normalize --per-node-norm  (heterogeneous nodes)")
    else:
        print(f"  ► Recommendation: --normalize  (nodes are homogeneous)")
    print("-" * 55)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PEMS_INFO = {
    "pems04": {
        "data_dir":  os.path.join(BASE_DIR, "data", "PEMS04"),
        "npz_file":  "pems04.npz",
        "adj_file":  "pems04_adj.csv",
        "h5_file":   "pems04.h5",
        "pkl_file":  "adj_mx_pems04.pkl",
        "start":     "2018-01-01",
        "freq":      "5T",
        "n_nodes":   307,
        "target_ch": 0,     # 0=flow, 1=occupancy, 2=speed
        "col_prefix":"sensor",
    },
    "pems03": {
        "data_dir":  os.path.join(BASE_DIR, "data", "PEMS03"),
        "npz_file":  "pems03.npz",
        "adj_file":  "pems03_adj.csv",
        "h5_file":   "pems03.h5",
        "pkl_file":  "adj_mx_pems03.pkl",
        "start":     "2018-09-01",
        "freq":      "5T",
        "n_nodes":   358,
        "target_ch": 0,
        "col_prefix":"sensor",
    },
}


def build_adj_from_csv(adj_csv_path, n_nodes, sigma2=0.1, epsilon=0.5):
    """
    Build normalized adjacency from edge-list CSV (from_id, to_id, cost).
    Uses Gaussian kernel weighting: w = exp(-d^2 / sigma^2).
    Follows the approach from DCRNN / STAEformer.
    """
    df = pd.read_csv(adj_csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Detect column names flexibly
    from_col = [c for c in df.columns if "from" in c or "origin" in c][0]
    to_col   = [c for c in df.columns if "to" in c or "dest" in c][0]
    cost_col   = [c for c in df.columns if "cost" in c or "dist" in c or "weight" in c or "distance" in c]
    cost_col = cost_col[0] if cost_col else None

    adj_mx = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    # Check if IDs need mapping (PEMS03 uses sensor IDs > n_nodes)
    max_id = max(df[from_col].max(), df[to_col].max())
    needs_mapping = max_id >= n_nodes
    
    if needs_mapping:
        # Map sensor IDs to 0-indexed indices
        unique_ids = sorted(set(df[from_col].unique()) | set(df[to_col].unique()))
        id_to_idx = {old_id: new_idx for new_idx, old_id in enumerate(unique_ids)}
        n_actual = len(unique_ids)
        print(f"  Mapping {len(unique_ids)} unique sensor IDs to indices 0-{n_actual-1}")
        if n_actual != n_nodes:
            print(f"  ⚠ Warning: unique sensors ({n_actual}) != declared nodes ({n_nodes})")
    else:
        id_to_idx = None

    if cost_col is not None:
        distances = df[cost_col].values.astype(np.float32)
        std = distances.std()
        if std == 0:
            std = 1.0
        for _, row in df.iterrows():
            if id_to_idx is not None:
                i = id_to_idx.get(int(row[from_col]))
                j = id_to_idx.get(int(row[to_col]))
            else:
                i, j = int(row[from_col]), int(row[to_col])
            
            if i is not None and j is not None and i < n_nodes and j < n_nodes:
                d = float(row[cost_col])
                adj_mx[i, j] = np.exp(-d ** 2 / (std ** 2))
    else:
        # No cost column — binary adjacency
        for _, row in df.iterrows():
            if id_to_idx is not None:
                i = id_to_idx.get(int(row[from_col]))
                j = id_to_idx.get(int(row[to_col]))
            else:
                i, j = int(row[from_col]), int(row[to_col])
            
            if i is not None and j is not None and i < n_nodes and j < n_nodes:
                adj_mx[i, j] = 1.0

    # Remove self-loops
    np.fill_diagonal(adj_mx, 0)
    return adj_mx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["pems03", "pems04"])
    args = parser.parse_args()

    info = PEMS_INFO[args.dataset]
    data_dir  = info["data_dir"]
    npz_path  = os.path.join(data_dir, info["npz_file"])
    adj_path  = os.path.join(data_dir, info["adj_file"])
    h5_path   = os.path.join(data_dir, info["h5_file"])
    pkl_path  = os.path.join(data_dir, info["pkl_file"])

    print("=" * 60)
    print(f"{args.dataset.upper()} Preprocessing")
    print("=" * 60)

    # ── 1. Load NPZ ───────────────────────────────────────────────
    print("\n[1/4] Loading NPZ...")
    if not os.path.exists(npz_path):
        print(f"  ✗ Not found: {npz_path}")
        print(f"  Run: python scripts/download_pems.py --dataset {args.dataset}")
        sys.exit(1)

    raw = np.load(npz_path)
    print(f"  Keys: {list(raw.keys())}")
    data_key = [k for k in raw.keys() if "data" in k.lower() or k == "x"][0]
    arr = raw[data_key]  # (T, N, C) or (T, N)
    print(f"  Shape: {arr.shape}")

    if arr.ndim == 3:
        arr = arr[:, :, info["target_ch"]]  # keep flow channel
    # arr is now (T, N)

    T, N = arr.shape
    print(f"  Using: {T} timesteps × {N} nodes (channel {info['target_ch']}=flow)")
    print(f"  Value range: [{arr.min():.2f}, {arr.max():.2f}]")
    print(f"  Zero fraction: {(arr == 0).mean():.2%}")

    # ── 2. Build HDF5 ─────────────────────────────────────────────
    print("\n[2/4] Building HDF5...")
    timestamps = pd.date_range(start=info["start"], periods=T, freq=info["freq"])
    columns    = [f"{info['col_prefix']}_{i}" for i in range(N)]
    df = pd.DataFrame(arr.astype(np.float32), index=timestamps, columns=columns)

    df.to_hdf(h5_path, key="data", mode="w", complevel=5)
    size_mb = os.path.getsize(h5_path) / (1024 * 1024)
    print(f"  ✓ Saved: {h5_path} ({size_mb:.1f} MB)")
    print(f"  Time range: {timestamps[0]} → {timestamps[-1]}")

    # ── 3. Build adjacency ────────────────────────────────────────
    print("\n[3/4] Building adjacency matrix...")
    if os.path.exists(adj_path):
        adj_mx = build_adj_from_csv(adj_path, N)
        n_edges = (adj_mx > 0).sum()
        print(f"  From CSV edge-list: {n_edges} edges "
              f"({n_edges / (N*(N-1)):.1%} density)")
    else:
        print(f"  ⚠ Adjacency CSV not found: {adj_path}")
        print("  Falling back to correlation-based adjacency...")
        corr = np.corrcoef(arr.T)
        corr = np.nan_to_num(corr, nan=0.0)
        adj_mx = np.where(corr >= 0.8, corr, 0.0)
        np.fill_diagonal(adj_mx, 0)
        n_edges = (adj_mx > 0).sum()
        print(f"  Correlation adj (thr=0.8): {n_edges} edges")

    # ── 4. Save PKL ───────────────────────────────────────────────
    print("\n[4/4] Saving pickle...")
    sensor_ids      = columns
    sensor_id_to_ind = {sid: i for i, sid in enumerate(sensor_ids)}
    with open(pkl_path, "wb") as f:
        pickle.dump([sensor_ids, sensor_id_to_ind, adj_mx], f)
    print(f"  ✓ Saved: {pkl_path}")

    report_normalization_stats(df, args.dataset)
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Dataset:    {args.dataset.upper()}")
    print(f"  Nodes:      {N}")
    print(f"  Timesteps:  {T:,}")
    print(f"  Interval:   {info['freq']}")
    print(f"  Edges:      {(adj_mx > 0).sum()}")
    print(f"  Files:      {h5_path}")
    print(f"              {pkl_path}")
    print(f"\n  Next: python scripts/train_teacher.py --dataset {args.dataset} --normalize")
    print("=" * 60)


if __name__ == "__main__":
    main()
