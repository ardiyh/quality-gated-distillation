"""
Preprocess ERCOT Texas Grid hourly load for ST-Chronos framework.

Input  (data/ERCOT/ercot_load_<year>.csv):
  ERCOT Native Load by Weather Zone — hourly, MW per zone
  Typical columns: Hour_End, COAST, EAST, FAR_WEST, NORTH, NORTH_C, SOUTHERN, SOUTH_C, WEST

Output (data/ERCOT/):
  ercot.h5          — HDF5 [Time × 8 zones] electricity demand (MW)
  adj_mx_ercot.pkl  — geographic distance adjacency (Haversine between zone centroids)
  ercot_zones.csv   — zone metadata (name, centroid lat/lon)

Spatial graph:
  Nodes = 8 ERCOT weather zones
  Adjacency = Gaussian kernel on Haversine distance between zone centroids

Usage:
  python scripts/preprocess_ercot.py
"""

import os, sys, argparse, glob
import numpy as np
import pandas as pd
import pickle
from math import radians, sin, cos, sqrt, atan2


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
DATA_DIR = os.path.join(BASE_DIR, "data", "ERCOT")

H5_FILE   = os.path.join(DATA_DIR, "ercot.h5")
ADJ_FILE  = os.path.join(DATA_DIR, "adj_mx_ercot.pkl")
ZONE_FILE = os.path.join(DATA_DIR, "ercot_zones.csv")

# ERCOT 8 weather zones with approximate geographic centroids (lat, lon)
# Source: ERCOT Nodal Protocols + public zone maps
ZONE_COORDS = {
    "COAST":    (29.75, -95.37),   # Houston / Gulf Coast
    "EAST":     (31.00, -95.00),   # East Texas (Beaumont area)
    "FAR_WEST": (30.50,-102.00),   # El Paso / Permian Basin
    "NORTH":    (33.50, -97.50),   # North Texas (Wichita Falls area)
    "NORTH_C":  (32.78, -97.29),   # DFW Metroplex
    "SOUTHERN": (27.80, -97.40),   # Corpus Christi / Rio Grande Valley
    "SOUTH_C":  (29.42, -98.49),   # San Antonio
    "WEST":     (31.50,-100.50),   # Abilene / West Texas
}

DIST_THRESHOLD_PERCENTILE = 30   # More connected than SDWPF (8 zones only)


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = radians(lat1), radians(lat2)
    a = sin((lat2-lat1)*radians(1)/2)**2 + \
        cos(phi1)*cos(phi2)*sin((lon2-lon1)*radians(1)/2)**2
    return 2*R*atan2(sqrt(a), sqrt(1-a))


def build_geographic_adjacency(zone_coords, threshold_pct):
    zones = list(zone_coords.keys())
    n = len(zones)
    dist_mx = np.zeros((n, n), dtype=np.float32)
    for i, zi in enumerate(zones):
        for j, zj in enumerate(zones):
            if i != j:
                dist_mx[i, j] = haversine_km(*zone_coords[zi], *zone_coords[zj])
    upper = dist_mx[np.triu_indices(n, k=1)]
    threshold = np.percentile(upper, threshold_pct)
    sigma = upper.std()
    adj_mx = np.exp(-dist_mx**2 / sigma**2)
    adj_mx[dist_mx > threshold] = 0.0
    np.fill_diagonal(adj_mx, 0.0)
    return adj_mx, dist_mx


def parse_ercot_csv(filepath):
    """
    Parse one ERCOT annual CSV file. Returns a DataFrame indexed by datetime,
    columns = zone names (COAST, EAST, ...).
    ERCOT format variations handled:
      - HourEnding / Hour_End column
      - Date + Hour separately
      - Datetime as single column
    """
    df = pd.read_csv(filepath, low_memory=False)
    df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]

    # Find datetime column
    time_col = None
    for candidate in ["HOUR_END", "HOURENDING", "OPERDAY", "DATE", "DATETIME", "TIMESTAMP"]:
        if candidate in df.columns:
            time_col = candidate
            break
    if time_col is None:
        # Guess first column is time
        time_col = df.columns[0]

    # Parse datetime (ERCOT uses MM/DD/YYYY HH:MM format or similar)
    try:
        df[time_col] = pd.to_datetime(df[time_col], infer_datetime_format=True)
    except Exception:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")

    df = df.dropna(subset=[time_col])
    df = df.set_index(time_col).sort_index()

    # Find zone columns
    available_zones = [z for z in ZONE_COORDS.keys() if z in df.columns]
    if not available_zones:
        # Try to find columns that look like zone names
        available_zones = [c for c in df.columns
                           if c in ZONE_COORDS or
                           any(z in c for z in ZONE_COORDS)]
    if not available_zones:
        raise ValueError(f"No zone columns found. Available: {list(df.columns)}")

    df = df[available_zones].astype(np.float32)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist-threshold-pct", type=int,
                        default=DIST_THRESHOLD_PERCENTILE)
    args = parser.parse_args()

    print("=" * 60)
    print("ERCOT Texas Grid Preprocessing")
    print("8 weather zones · hourly · electricity demand (MW)")
    print("=" * 60)

    # ── 1. Load all year CSV files ────────────────────────────────
    print("\n[1/4] Loading annual CSV files...")
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "ercot_load_*.csv")))
    if not csv_files:
        print(f"  ✗ No ercot_load_*.csv files in {DATA_DIR}")
        print("  Run: python scripts/download_ercot.py")
        sys.exit(1)

    dfs = []
    for f in csv_files:
        print(f"  Loading: {os.path.basename(f)}")
        try:
            df_year = parse_ercot_csv(f)
            print(f"    Shape: {df_year.shape}, zones: {list(df_year.columns)}")
            dfs.append(df_year)
        except Exception as e:
            print(f"    ✗ Failed: {e}")

    if not dfs:
        print("  ✗ No data loaded successfully")
        sys.exit(1)

    df = pd.concat(dfs).sort_index()
    # Remove duplicate timestamps (if any from overlapping files)
    df = df[~df.index.duplicated(keep="first")]

    # Ensure consistent zone columns across years
    zone_cols = [z for z in ZONE_COORDS.keys() if z in df.columns]
    df = df[zone_cols]

    n_timesteps, n_zones = df.shape
    print(f"\n  Combined shape: {n_timesteps:,} timesteps × {n_zones} zones")
    print(f"  Zones: {zone_cols}")
    print(f"  Time range: {df.index[0]} → {df.index[-1]}")

    # Fill small gaps
    df = df.interpolate(method="linear", limit=6).fillna(method="ffill").fillna(0.0)
    df = df.clip(lower=0.0)
    print(f"  Mean load: {df.values.mean():.1f} MW")
    print(f"  Max load:  {df.values.max():.1f} MW")

    # ── 2. Save HDF5 ──────────────────────────────────────────────
    print("\n[2/4] Saving HDF5...")
    df.to_hdf(H5_FILE, key="data", mode="w", complevel=5)
    size_mb = os.path.getsize(H5_FILE) / (1 << 20)
    print(f"  ✓ Saved: {H5_FILE} ({size_mb:.1f} MB)")

    zone_df = pd.DataFrame({
        "zone":     zone_cols,
        "node_idx": range(n_zones),
        "lat":      [ZONE_COORDS[z][0] for z in zone_cols],
        "lon":      [ZONE_COORDS[z][1] for z in zone_cols],
    })
    zone_df.to_csv(ZONE_FILE, index=False)
    print(f"  ✓ Saved: {ZONE_FILE}")

    # ── 3. Build adjacency ────────────────────────────────────────
    print(f"\n[3/4] Building geographic adjacency...")
    present_coords = {z: ZONE_COORDS[z] for z in zone_cols}
    adj_mx, dist_mx = build_geographic_adjacency(
        present_coords, args.dist_threshold_pct
    )
    n_edges = (adj_mx > 0).sum()
    print(f"  Threshold pct: {args.dist_threshold_pct}th → "
          f"{np.percentile(dist_mx[dist_mx>0], args.dist_threshold_pct):.1f} km")
    print(f"  Edges: {n_edges} / {n_zones*(n_zones-1)}")

    # ── 4. Save PKL ───────────────────────────────────────────────
    print("\n[4/4] Saving adjacency pickle...")
    sensor_ids       = zone_cols
    sensor_id_to_ind = {sid: i for i, sid in enumerate(sensor_ids)}
    with open(ADJ_FILE, "wb") as f:
        pickle.dump([sensor_ids, sensor_id_to_ind, adj_mx], f)
    print(f"  ✓ Saved: {ADJ_FILE}")

    duration_years = n_timesteps / (365.25 * 24)
    report_normalization_stats(df, "ercot")
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Dataset:    ERCOT (Texas Grid)")
    print(f"  Nodes:      {n_zones} weather zones")
    print(f"  Timesteps:  {n_timesteps:,}")
    print(f"  Interval:   1 hour")
    print(f"  Duration:   {duration_years:.1f} years")
    print(f"  Variable:   electricity demand (MW)")
    print(f"  Adj type:   Haversine distance (GPS zone centroids)")
    print(f"  Edges:      {n_edges}")
    print(f"  Files:")
    print(f"    {H5_FILE}")
    print(f"    {ADJ_FILE}")
    print(f"\n  Next: python scripts/train_teacher.py --dataset ercot --normalize")
    print("=" * 60)


if __name__ == "__main__":
    main()
