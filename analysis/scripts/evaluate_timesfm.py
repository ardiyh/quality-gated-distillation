#!/usr/bin/env python3
"""Evaluate TimesFM 2.5 on target datasets.

This script runs zero-shot forecasting using google/timesfm-2.5-200m-pytorch.
It follows the data splitting and metric computation of the ST-Chronos project.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path

# Add STC-code to path to use metrics
STC_DIR = Path("/workspace/STC-code")
if str(STC_DIR) not in sys.path:
    sys.path.insert(0, str(STC_DIR))

from utils.common import compute_metrics, compute_mase

# Dataset mapping (from utils.data_loader.DATASETS)
DATASETS = {
    "acn-ev": {"h5_file": "acn-ev.h5", "subdir": "ACN-EV"},
    "ecl": {"h5_file": "ecl.h5", "subdir": "ECL"},
    "opsd-wind": {"h5_file": "opsd_wind.h5", "subdir": "OPSD"},
    "sdwpf": {"h5_file": "sdwpf.h5", "subdir": "SDWPF"},
    "solar-al": {"h5_file": "solar_al.h5", "subdir": "SolarAl"},
}

def load_data(dataset_name):
    info = DATASETS[dataset_name]
    path = STC_DIR / "data" / info["subdir"] / info["h5_file"]
    print(f"Loading {dataset_name} from {path}")
    return pd.read_hdf(path)

def evaluate(args):
    import timesfm
    
    # 1. Load data
    df = load_data(args.dataset)
    values = df.to_numpy(dtype=np.float32) # [Time, Nodes]
    num_nodes = values.shape[1]
    
    # 2. Split data (80% test start as per evaluate_chronos2_default.py)
    total_len = len(df)
    train_end = int(total_len * 0.7)
    test_start = int(total_len * 0.8)
    test_values = values[test_start:]
    
    # 3. Initialize model
    print(f"Loading TimesFM 2.5 model: {args.model_id}")
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(args.model_id)
    model.compile(
        timesfm.ForecastConfig(
            max_context=32,
            max_horizon=32,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
        )
    )
    
    # 4. Generate rolling windows
    # available_windows = test_len - context - horizon + 1
    test_len = len(test_values)
    available_windows = test_len - args.context_length - args.horizon_length + 1
    
    if args.max_windows and args.max_windows < available_windows:
        available_windows = args.max_windows
        
    print(f"Running evaluation on {available_windows} windows for {num_nodes} nodes.")
    
    all_preds = []
    all_trues = []
    
    t0 = time.perf_counter()
    
    # Optimization: Process window-by-window. Each window has num_nodes series.
    # This ensures model.forecast() gets a manageable batch size and we can easily stack for cache.
    
    batch_size_windows = args.batch_size_windows # Optimized for A100
    for i in range(0, available_windows, batch_size_windows):
        batch_end = min(i + batch_size_windows, available_windows)
        
        # Prepare inputs for this batch of windows
        batch_inputs = []
        batch_trues = []
        
        for w_idx in range(i, batch_end):
            start = w_idx
            # For each window, we add all nodes
            for n in range(num_nodes):
                batch_inputs.append(test_values[start : start + args.context_length, n])
                batch_trues.append(test_values[start + args.context_length : start + args.context_length + args.horizon_length, n])
        
        # Run forecast: returns [batch_size_windows * num_nodes, horizon]
        outputs = model.forecast(inputs=batch_inputs, horizon=args.horizon_length)
        if isinstance(outputs, tuple):
            preds = outputs[0] 
        else:
            preds = outputs

        # Reshape to [window_in_batch, num_nodes, horizon]
        preds = preds.reshape(batch_end - i, num_nodes, args.horizon_length)
        all_preds.append(preds)
        all_trues.append(np.stack(batch_trues).reshape(batch_end - i, num_nodes, args.horizon_length))
        
        if (batch_end) % 10 == 0 or batch_end == available_windows:
            elapsed = time.perf_counter() - t0
            print(f"Progress: {batch_end}/{available_windows} windows (Elapsed: {elapsed:.1f}s)")

    # [windows, nodes, horizon]
    final_preds = np.concatenate(all_preds, axis=0)
    final_trues = np.concatenate(all_trues, axis=0)
    
    # 5. Export Cache if requested
    if args.export_cache:
        cache_dir = Path("analysis/results/rescue_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"timesfm_{args.dataset}_w{available_windows}.pt"
        torch.save(torch.from_numpy(final_preds), cache_path)
        print(f"Exported soft targets to {cache_path}")

    # 6. Compute metrics
    # compute_metrics expects [B, T, N]
    preds_m = final_preds.transpose(0, 2, 1) # [B, T, N]
    trues_m = final_trues.transpose(0, 2, 1) # [B, T, N]

    mae, rmse, mape, nmae = compute_metrics(preds_m, trues_m)
    train_values = values[:train_end]
    mase = compute_mase(mae, train_values, m=1)
    
    elapsed = time.perf_counter() - t0
    result = {
        "dataset": args.dataset,
        "model": "TimesFM-2.5-200M",
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "nmae": float(nmae),
        "mase": float(mase),
        "latency_ms": (elapsed * 1000.0) / (available_windows * num_nodes),
        "params": 200000000, # Approx
        "context_length": args.context_length,
        "horizon_length": args.horizon_length,
        "windows": available_windows
    }
    
    print("\nResults:")
    print(json.dumps(result, indent=2))
    
    # Save result
    output_path = Path(f"analysis/results/timesfm_{args.dataset}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="acn-ev")
    parser.add_argument("--model-id", type=str, default="google/timesfm-2.5-200m-pytorch")
    parser.add_argument("--context-length", type=int, default=12)
    parser.add_argument("--horizon-length", type=int, default=12)
    parser.add_argument("--batch-size-windows", type=int, default=32)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--export-cache", action="store_true", help="Export predictions to rescue cache")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    evaluate(args)
