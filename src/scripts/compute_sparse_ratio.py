"""Compute fraction of near-zero timesteps per dataset (sparse ratio).

Output columns: dataset, sparse_pct, threshold, n_timesteps, n_nodes
"""
import sys, os, csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_traffic_data

DATASETS = ["sdwpf", "solar-al", "opsd-wind", "ecl", "acn-ev"]
THRESHOLD = 0.1  # fraction of global mean treated as "near-zero"

rows = []
for ds_key in DATASETS:
    data, *_ = load_traffic_data(ds_key)
    arr = data.numpy() if hasattr(data, "numpy") else np.array(data)
    y = arr[..., 0] if arr.ndim == 3 else arr  # [T, N]
    abs_y = np.abs(y)
    thresh_val = THRESHOLD * abs_y.mean()
    # mean fraction of nodes near-zero per timestep, averaged over time
    zero_mask = (abs_y < thresh_val).mean(axis=1)  # [T] fraction of nodes near-zero
    sparse_pct = float(zero_mask.mean() * 100)
    n_t, n_n = y.shape
    print(f"{ds_key:<12}  sparse={sparse_pct:5.1f}%  thresh={thresh_val:.4f}  T={n_t}  N={n_n}")
    rows.append({
        "dataset": ds_key,
        "sparse_pct": round(sparse_pct, 2),
        "threshold": round(float(thresh_val), 6),
        "n_timesteps": n_t,
        "n_nodes": n_n,
    })

out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "sparse_ratio.txt")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    f.write("dataset,sparse_pct,threshold,n_timesteps,n_nodes\n")
    for r in rows:
        f.write(f"{r['dataset']},{r['sparse_pct']},{r['threshold']},{r['n_timesteps']},{r['n_nodes']}\n")

print(f"\nSaved: {out_path}")
