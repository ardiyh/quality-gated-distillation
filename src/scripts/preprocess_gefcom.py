"""
Preprocess GEFCom2014-Wind dataset for ST-Chronos framework.

Input  (data/GEFCom2014/):
  Task 1.csv … Task 15.csv  — hourly wind power + features per zone

Each task CSV columns:
  ZONEID  — wind zone ID (1–10)
  TIMESTAMP — datetime (hourly)
  TARGETVAR — normalized wind power output [0, 1]
  U10, V10  — wind components at 10m
  U100, V100 — wind components at 100m

Output (data/GEFCom2014/):
  gefcom_wind.h5       — HDF5 [Time × 10 zones], TARGETVAR (wind power)
  adj_mx_gefcom.pkl    — Correlation-based adjacency (threshold=0.5)
  gefcom_zones.csv     — Zone list with node indices

Notes:
  - Zones do NOT have public GPS coords → correlation adjacency (like Solar-AL)
  - Threshold=0.5 (lower than solar because wind patterns are more independent)
  - TARGETVAR is normalized [0,1], we keep it as-is (no further normalization at
    preprocessing stage; StandardScaler applied at training time via --normalize)

Usage:
  python scripts/preprocess_gefcom.py
  python scripts/preprocess_gefcom.py --corr-threshold 0.5
"""

import os
import sys
import argparse
import glob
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
DATA_DIR = os.path.join(BASE_DIR, "data", "GEFCom2014")

H5_FILE  = os.path.join(DATA_DIR, "gefcom_wind.h5")
ADJ_FILE = os.path.join(DATA_DIR, "adj_mx_gefcom.pkl")
ZON_FILE = os.path.join(DATA_DIR, "gefcom_zones.csv")

DEFAULT_CORR_THR = 0.5
TARGET_COL       = "TARGETVAR"
ZONE_COL         = "ZONEID"
TIME_COL         = "TIMESTAMP"


def load_and_stack_tasks(data_dir):
    """Load all Task*.csv files and concatenate into a single DataFrame."""
    task_files = sorted(glob.glob(os.path.join(data_dir, "Task*.csv")) +
                        glob.glob(os.path.join(data_dir, "task*.csv")))
    if not task_files:
        raise FileNotFoundError(f"No Task*.csv files in {data_dir}")

    print(f"  Found {len(task_files)} task files")
    dfs = []
    for fpath in task_files:
        try:
            df = pd.read_csv(fpath)
            # Normalize column names
            df.columns = [c.strip().upper() for c in df.columns]
            dfs.append(df)
        except Exception as e:
            print(f"  ⚠ Could not read {os.path.basename(fpath)}: {e}")

    df_all = pd.concat(dfs, ignore_index=True)
    print(f"  Total rows after concat: {len(df_all):,}")
    return df_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corr-threshold", type=float, default=DEFAULT_CORR_THR)
    args = parser.parse_args()

    print("=" * 60)
    print("GEFCom2014-Wind Preprocessing")
    print("=" * 60)

    # ── 1. Load all task files ─────────────────────────────────────
    print("\n[1/5] Loading task files...")
    try:
        df_all = load_and_stack_tasks(DATA_DIR)
    except FileNotFoundError as e:
        print(f"  ✗ {e}")
        print("  Run: python scripts/download_gefcom.py")
        sys.exit(1)

    print(f"  Columns: {list(df_all.columns)}")
    print(f"  Zones:   {sorted(df_all[ZONE_COL].unique())}")

    # ── 2. Parse timestamps ────────────────────────────────────────
    print("\n[2/5] Parsing timestamps...")
    # GEFCom timestamps are sometimes integers (hours from epoch) or datetime strings
    if df_all[TIME_COL].dtype == object:
        df_all[TIME_COL] = pd.to_datetime(df_all[TIME_COL], infer_datetime_format=True)
    else:
        # Integer hour index → convert to datetime (base 2012-01-01)
        base = pd.Timestamp("2012-01-01")
        df_all[TIME_COL] = base + pd.to_timedelta(df_all[TIME_COL].astype(int) - 1, unit="h")

    df_all = df_all.sort_values([ZONE_COL, TIME_COL])
    print(f"  Time range: {df_all[TIME_COL].min()} → {df_all[TIME_COL].max()}")

    # ── 3. Pivot to [Time, Zones] ──────────────────────────────────
    print("\n[3/5] Pivoting to wide format...")
    df_pivot = df_all.pivot_table(
        index=TIME_COL,
        columns=ZONE_COL,
        values=TARGET_COL,
        aggfunc="mean",
    )
    df_pivot.index.name = None
    df_pivot.columns = [f"zone_{z}" for z in df_pivot.columns]
    df_pivot = df_pivot.sort_index()

    # Fill small gaps (short missing streaks) with linear interpolation
    df_pivot = df_pivot.interpolate(method="linear", limit=6).fillna(0.0)
    df_pivot = df_pivot.clip(lower=0.0, upper=1.0)  # TARGETVAR is in [0,1]

    n_timesteps, n_zones = df_pivot.shape
    print(f"  Pivot shape: {n_timesteps:,} timesteps × {n_zones} zones")
    print(f"  Value range: [{df_pivot.values.min():.4f}, {df_pivot.values.max():.4f}]")
    print(f"  Zero fraction: {(df_pivot.values == 0).mean():.2%}")

    # ── 4. Save HDF5 ──────────────────────────────────────────────
    print("\n[4/5] Saving HDF5...")
    df_pivot.to_hdf(H5_FILE, key="data", mode="w", complevel=5)
    size_mb = os.path.getsize(H5_FILE) / (1 << 20)
    print(f"  ✓ Saved: {H5_FILE} ({size_mb:.1f} MB)")

    # Zone list
    zone_df = pd.DataFrame({
        "zone_id":  df_pivot.columns,
        "node_idx": range(n_zones),
    })
    zone_df.to_csv(ZON_FILE, index=False)
    print(f"  ✓ Saved: {ZON_FILE}")

    # ── 5. Build correlation adjacency ────────────────────────────
    print(f"\n[5/5] Building adjacency (corr ≥ {args.corr_threshold})...")
    corr = np.corrcoef(df_pivot.values.T)
    corr = np.nan_to_num(corr, nan=0.0)

    adj_mx = np.where(corr >= args.corr_threshold, corr, 0.0).astype(np.float32)
    np.fill_diagonal(adj_mx, 0)

    n_edges  = (adj_mx > 0).sum()
    max_edges = n_zones * (n_zones - 1)
    print(f"  Edges: {n_edges} / {max_edges} ({n_edges/max_edges:.1%} density)")
    print(f"  Avg degree: {n_edges / n_zones:.1f}")

    sensor_ids       = list(df_pivot.columns)
    sensor_id_to_ind = {sid: i for i, sid in enumerate(sensor_ids)}
    with open(ADJ_FILE, "wb") as f:
        pickle.dump([sensor_ids, sensor_id_to_ind, adj_mx], f)
    print(f"  ✓ Saved: {ADJ_FILE}")

    report_normalization_stats(df_pivot, "gefcom-wind")
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Dataset:      GEFCom2014-Wind")
    print(f"  Nodes:        {n_zones} wind zones")
    print(f"  Timesteps:    {n_timesteps:,}")
    print(f"  Interval:     1 hour")
    print(f"  Target:       TARGETVAR (normalized wind power, [0,1])")
    print(f"  Time range:   {df_pivot.index[0]} → {df_pivot.index[-1]}")
    print(f"  Edges:        {n_edges} (corr ≥ {args.corr_threshold})")
    print(f"  Files:")
    print(f"    {H5_FILE}")
    print(f"    {ADJ_FILE}")
    print(f"\n  Next: python scripts/train_teacher.py --dataset gefcom-wind --normalize")
    print("=" * 60)


if __name__ == "__main__":
    main()
