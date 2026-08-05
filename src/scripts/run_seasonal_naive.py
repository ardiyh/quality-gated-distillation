"""
Seasonal Naive Baseline: predict next H steps = last H observed steps.
Evaluates on all 5 energy datasets using the same normalization as main pipeline.

Output: results/seasonal_naive_results.json
"""
import sys, os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.data_loader import load_traffic_data, SlidingWindowDataset, get_scaler
from utils.common import compute_metrics

DATASETS = [
    ("sdwpf",     False),   # (dataset_name, per_node_norm)
    ("opsd-wind", True),
    ("acn-ev",    True),
    ("ecl",       True),
    ("solar-al",  False),
    ("metr-la",   False),
    ("pems-bay",  False),
    ("pems03",    True),
    ("pems04",    False),
]

results = {}

for ds_name, per_node in DATASETS:
    print(f"\n{'='*50}")
    print(f"  {ds_name}  (per_node_norm={per_node})")
    print(f"{'='*50}")
    try:
        data, edge_index, edge_weight, _ = load_traffic_data(ds_name)
        # data: [T, N, 1]

        T = data.shape[0]
        n_train = int(T * 0.7)
        n_val   = int(T * 0.1)
        test_start = n_train + n_val

        scaler = get_scaler(data, train_ratio=0.7, per_node=per_node)
        data_norm = scaler.transform(data)

        test_data_raw = data_norm[test_start:]
        test_dataset  = SlidingWindowDataset(test_data_raw, input_len=12, output_len=12)
        test_loader   = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=4)

        preds_list, trues_list = [], []
        for x, y in test_loader:
            # x: [B, N, 12], y: [B, N, 12]
            # Seasonal naive: predict = last window (x)
            preds_list.append(x.numpy())
            trues_list.append(y.numpy())

        preds = np.concatenate(preds_list, axis=0)  # [T, N, 12]
        trues = np.concatenate(trues_list, axis=0)

        # Inverse transform
        preds_inv = scaler.inverse_transform(preds)
        trues_inv = scaler.inverse_transform(trues)

        mae, rmse, mape, nmae = compute_metrics(preds_inv, trues_inv)
        results[ds_name] = {
            "model": "SeasonalNaive",
            "mae":   float(mae),
            "rmse":  float(rmse),
            "mape":  float(mape),
            "nmae":  float(nmae),
            "params": 0,
            "latency_ms": 0.0,
        }
        print(f"  nMAE={nmae*100:.2f}%  MAE={mae:.4f}  RMSE={rmse:.4f}  MAPE={mape:.2f}%")

    except Exception as e:
        import traceback
        results[ds_name] = {"error": str(e)}
        print(f"  ERROR: {e}")
        traceback.print_exc()

out_path = os.path.join(BASE_DIR, "results", "seasonal_naive_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n✓ Saved: {out_path}")

print("\n=== Seasonal Naive Summary ===")
for ds, r in results.items():
    if "nmae" in r:
        print(f"  {ds:<12}: nMAE={r['nmae']*100:.1f}%  MAE={r['mae']:.4f}")
    else:
        print(f"  {ds:<12}: ERROR — {r.get('error','?')}")
