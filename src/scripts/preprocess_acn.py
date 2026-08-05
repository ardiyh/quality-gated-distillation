"""
Preprocess ACN-Data EV charging dataset for ST-Chronos framework.

Input  (data/ACN-EV/):
  raw_sessions_caltech.csv   — output of download_acn.py

Output (data/ACN-EV/):
  acn-ev.h5                  — HDF5 [Time × Stations] power demand (kW)
  adj_mx_acn.pkl             — Correlation-based adjacency matrix
  station_list.csv           — Active station IDs and index mapping

Design decisions:
  - Temporal resolution: 5-minute intervals (standard for EV/grid ST papers)
  - Power estimation: uniform rate = kWhDelivered / duration_h  (kW per slot)
  - Adjacency: Pearson correlation on charging patterns (similar to Solar-AL)
    Threshold = 0.6 (lower than Solar-AL 0.9 because EV charging is noisier)
  - Stations with < MIN_SESSIONS sessions are excluded (sparse nodes)

Usage:
  python scripts/preprocess_acn.py
  python scripts/preprocess_acn.py --site caltech --freq 5T --corr-threshold 0.6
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
DATA_DIR = os.path.join(BASE_DIR, "data", "ACN-EV")

# Defaults
DEFAULT_SITE       = "caltech"
DEFAULT_FREQ       = "5T"      # 5-minute intervals
DEFAULT_CORR_THR   = 0.6       # Pearson correlation threshold for edges
MIN_SESSIONS       = 20        # Min sessions per station to keep it


def compute_power_matrix(df, freq, start, end):
    """
    For each session, distribute charging load uniformly over its duration.
    Returns a DataFrame [Time, Stations] with power in kW.
    """
    time_index = pd.date_range(start=start, end=end, freq=freq)
    slot_hours = pd.Timedelta(freq).total_seconds() / 3600.0  # hours per slot

    stations = sorted(df["station_id"].unique())
    n_slots  = len(time_index)
    n_sta    = len(stations)

    sta_to_idx = {s: i for i, s in enumerate(stations)}
    power_mx   = np.zeros((n_slots, n_sta), dtype=np.float32)

    # Map time index to integer position for fast lookup
    idx_map = pd.Series(np.arange(n_slots), index=time_index)

    print(f"  Building power matrix: {n_slots} slots × {n_sta} stations ...")

    for _, row in df.iterrows():
        sta_idx  = sta_to_idx[row["station_id"]]
        avg_kw   = row["kwh_delivered"] / row["duration_h"]   # kW (uniform)
        # Slots occupied by this session
        slot_arr = time_index.searchsorted(row["arrival"],   side="left")
        slot_dep = time_index.searchsorted(row["departure"], side="right")
        slot_arr = max(0, slot_arr)
        slot_dep = min(n_slots, slot_dep)
        if slot_dep > slot_arr:
            power_mx[slot_arr:slot_dep, sta_idx] += avg_kw * slot_hours

    df_power = pd.DataFrame(power_mx, index=time_index, columns=stations)
    return df_power


def build_correlation_adjacency(data, threshold):
    """
    Pearson correlation adjacency, same approach as Solar-AL preprocess.
    Only use time slots with any activity to avoid spurious correlation from zeros.
    """
    active_mask = data.sum(axis=1) > 0
    active_data = data[active_mask].values

    n = data.shape[1]
    if active_data.shape[0] < 2:
        print("  ✗ Not enough active samples for correlation — using identity adj")
        return np.eye(n)

    corr = np.corrcoef(active_data.T)
    corr = np.nan_to_num(corr, nan=0.0)

    adj_mx = np.zeros_like(corr)
    adj_mx[corr >= threshold] = corr[corr >= threshold]
    np.fill_diagonal(adj_mx, 0)

    if (adj_mx > 0).sum() == 0:
        upper = corr[np.triu_indices_from(corr, k=1)]
        positive = upper[upper > 0]
        if positive.size > 0:
            fallback_thr = np.percentile(positive, 95)
            print(
                f"  ⚠ No edges at corr >= {threshold:.2f}; "
                f"falling back to 95th percentile positive corr "
                f"({fallback_thr:.3f})"
            )
            adj_mx[corr >= fallback_thr] = corr[corr >= fallback_thr]
            np.fill_diagonal(adj_mx, 0)
    return adj_mx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", default=DEFAULT_SITE, choices=["caltech", "jpl"])
    parser.add_argument("--freq", default=DEFAULT_FREQ,
                        help="Temporal resolution (default: 5T = 5 minutes)")
    parser.add_argument("--corr-threshold", type=float, default=DEFAULT_CORR_THR,
                        help="Pearson correlation threshold for edges (default: 0.6)")
    parser.add_argument("--min-sessions", type=int, default=MIN_SESSIONS,
                        help="Min sessions per station to retain it (default: 20)")
    args = parser.parse_args()

    RAW_CSV  = os.path.join(DATA_DIR, f"raw_sessions_{args.site}.csv")
    H5_FILE  = os.path.join(DATA_DIR, "acn-ev.h5")
    ADJ_FILE = os.path.join(DATA_DIR, "adj_mx_acn.pkl")
    STA_FILE = os.path.join(DATA_DIR, "station_list.csv")

    print("=" * 60)
    print("ACN-Data EV Charging Preprocessing")
    print("=" * 60)

    # ── 1. Load sessions ───────────────────────────────────────────
    print("\n[1/5] Loading raw sessions...")
    if not os.path.exists(RAW_CSV):
        print(f"  ✗ Not found: {RAW_CSV}")
        print("  Run: python scripts/download_acn.py --api-key YOUR_KEY")
        sys.exit(1)

    df = pd.read_csv(RAW_CSV, parse_dates=["arrival", "departure"])
    print(f"  Raw sessions: {len(df)}")

    # Recompute duration in case CSV lost it
    df["duration_h"] = (df["departure"] - df["arrival"]).dt.total_seconds() / 3600.0
    df = df[(df["duration_h"] > 0) & (df["kwh_delivered"] > 0)]
    print(f"  Valid sessions: {len(df)}")

    # ── 2. Filter low-activity stations ───────────────────────────
    print(f"\n[2/5] Filtering stations (min {args.min_sessions} sessions)...")
    session_counts = df["station_id"].value_counts()
    active_stations = session_counts[session_counts >= args.min_sessions].index
    df = df[df["station_id"].isin(active_stations)]
    n_nodes = len(active_stations)
    print(f"  Active stations: {n_nodes} / {session_counts.shape[0]}")

    if n_nodes < 10:
        print(f"  ⚠ Very few stations ({n_nodes}). Consider lowering --min-sessions.")

    # ── 3. Build power demand matrix ──────────────────────────────
    print(f"\n[3/5] Aggregating to {args.freq} power matrix...")
    start = df["arrival"].min().floor("D")
    end   = df["departure"].max().ceil("D")
    print(f"  Time range: {start.date()} → {end.date()}")

    df_power = compute_power_matrix(df, args.freq, start, end)
    n_timesteps, n_stations = df_power.shape
    print(f"  Power matrix: {n_timesteps} timesteps × {n_stations} stations")
    print(f"  Mean power:   {df_power.values.mean():.4f} kW")
    print(f"  Max power:    {df_power.values.max():.4f} kW")
    zero_frac = (df_power.values == 0).sum() / df_power.values.size
    print(f"  Zero fraction: {zero_frac:.2%} (expected high: EV charging is sparse)")

    # ── 4. Save HDF5 ──────────────────────────────────────────────
    print("\n[4/5] Saving HDF5...")
    df_power.to_hdf(H5_FILE, key="data", mode="w", complevel=5)
    size_mb = os.path.getsize(H5_FILE) / (1024 * 1024)
    print(f"  ✓ Saved: {H5_FILE} ({size_mb:.1f} MB)")

    # Station list
    station_df = pd.DataFrame({
        "station_id": df_power.columns,
        "node_idx":   range(n_stations),
        "n_sessions": [session_counts.get(s, 0) for s in df_power.columns],
    })
    station_df.to_csv(STA_FILE, index=False)
    print(f"  ✓ Saved: {STA_FILE}")

    # ── 5. Build adjacency matrix ──────────────────────────────────
    print(f"\n[5/5] Building correlation adjacency (threshold={args.corr_threshold})...")
    adj_mx = build_correlation_adjacency(df_power, args.corr_threshold)

    n_edges = (adj_mx > 0).sum()
    max_edges = n_stations * (n_stations - 1)
    print(f"  Edges: {n_edges} / {max_edges} ({n_edges/max_edges:.1%} density)")
    print(f"  Avg degree: {n_edges / n_stations:.1f}")

    sensor_ids = list(df_power.columns)
    sensor_id_to_ind = {sid: i for i, sid in enumerate(sensor_ids)}
    with open(ADJ_FILE, "wb") as f:
        pickle.dump([sensor_ids, sensor_id_to_ind, adj_mx], f)
    print(f"  ✓ Saved: {ADJ_FILE}")

    # ── Summary ────────────────────────────────────────────────────
    slot_hours = pd.Timedelta(args.freq).total_seconds() / 3600.0
    duration_days = n_timesteps * slot_hours / 24
    report_normalization_stats(df_power, "acn-ev")
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Dataset:      ACN-EV ({args.site.upper()}, EV Charging)")
    print(f"  Nodes:        {n_stations} EVSE stations")
    print(f"  Timesteps:    {n_timesteps:,}")
    print(f"  Interval:     {args.freq}")
    print(f"  Duration:     ~{duration_days:.0f} days ({duration_days/365:.1f} years)")
    print(f"  Edges:        {n_edges} (corr ≥ {args.corr_threshold})")
    print(f"  Files:")
    print(f"    {H5_FILE}")
    print(f"    {ADJ_FILE}")
    print(f"    {STA_FILE}")
    print(f"\n  Next: python scripts/train_teacher.py --dataset acn-ev --normalize")
    print("=" * 60)


if __name__ == "__main__":
    main()
