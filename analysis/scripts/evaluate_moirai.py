#!/usr/bin/env python3
"""Evaluate Salesforce MOIRAI on target datasets.

This script runs zero-shot forecasting using Salesforce/moirai-1.0-R-base.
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
from gluonts.dataset.common import ListDataset

# Add STC-code to path to use metrics
STC_DIR = Path("/workspace/STC-code")
if str(STC_DIR) not in sys.path:
    sys.path.insert(0, str(STC_DIR))

from utils.common import compute_metrics, compute_mase

# Dataset mapping
DATASETS = {
    "acn-ev": {"h5_file": "acn-ev.h5", "subdir": "ACN-EV", "freq": "5min"},
    "ecl": {"h5_file": "ecl.h5", "subdir": "ECL", "freq": "1h"},
    "opsd-wind": {"h5_file": "opsd_wind.h5", "subdir": "OPSD", "freq": "1h"},
    "sdwpf": {"h5_file": "sdwpf.h5", "subdir": "SDWPF", "freq": "10min"},
    "solar-al": {"h5_file": "solar_al.h5", "subdir": "SolarAl", "freq": "10min"},
}

def load_data(dataset_name):
    info = DATASETS[dataset_name]
    path = STC_DIR / "data" / info["subdir"] / info["h5_file"]
    print(f"Loading {dataset_name} from {path}")
    return pd.read_hdf(path)

def evaluate(args):
    from uni2ts.model.moirai import MoiraiModule, MoiraiForecast
    
    # 1. Load data
    df = load_data(args.dataset)
    values = df.to_numpy(dtype=np.float32)
    num_nodes = values.shape[1]
    
    # 2. Split data
    total_len = len(df)
    train_end = int(total_len * 0.7)
    test_start = int(total_len * 0.8)
    test_values = values[test_start:]
    
    # 3. Initialize model
    print(f"Loading MOIRAI model: {args.model_id}")
    module = MoiraiModule.from_pretrained(args.model_id)
    model = MoiraiForecast(
        module=module,
        prediction_length=args.horizon_length,
        context_length=args.context_length,
        patch_size="auto",
        num_samples=100,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )
    predictor = model.create_predictor(batch_size=args.batch_size)
    
    # 4. Prepare GluonTS dataset for rolling evaluation
    test_len = len(test_values)
    available_windows = test_len - args.context_length - args.horizon_length + 1
    
    if args.max_windows and args.max_windows < available_windows:
        available_windows = args.max_windows
        
    print(f"Running evaluation on {available_windows} windows for {num_nodes} nodes.")
    
    all_series_data = []
    freq = DATASETS[args.dataset]["freq"].replace("H", "h")
    
    for w_idx in range(available_windows):
        start_idx = w_idx
        for node_idx in range(num_nodes):
            all_series_data.append({
                "start": pd.Period(df.index[test_start + start_idx], freq=freq),
                "target": test_values[start_idx : start_idx + args.context_length, node_idx]
            })
            
    dataset = ListDataset(all_series_data, freq=freq)
    
    t0 = time.perf_counter()
    
    # Generate Forecasts
    print("Generating forecasts...")
    forecast_it = predictor.predict(dataset)
    
    preds_list = []
    for f in forecast_it:
        preds_list.append(f.median)
    
    elapsed = time.perf_counter() - t0
    
    # Extract median predictions
    preds_raw = np.stack(preds_list)
    
    # Shape [Windows * Nodes, Horizon] -> [Windows, Nodes, Horizon]
    cache_preds = preds_raw.reshape(available_windows, num_nodes, args.horizon_length)
    
    if args.export_cache:
        cache_dir = Path("analysis/results/rescue_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"moirai_{args.dataset}_w{available_windows}.pt"
        print(f"Exporting cache to {cache_path}")
        torch.save(torch.from_numpy(cache_preds), cache_path)
    
    # True values
    trues_list = []
    for w_idx in range(available_windows):
        start_idx = w_idx
        for node_idx in range(num_nodes):
            trues_list.append(test_values[start_idx + args.context_length : start_idx + args.context_length + args.horizon_length, node_idx])
    trues_raw = np.stack(trues_list)
    
    # Reshape to [Total_Windows, Horizon, Nodes] for metrics
    preds = cache_preds.transpose(0, 2, 1)
    trues = trues_raw.reshape(available_windows, num_nodes, args.horizon_length).transpose(0, 2, 1)
    
    # 5. Compute metrics
    mae, rmse, mape, nmae = compute_metrics(preds, trues)
    train_values = values[:train_end]
    mase = compute_mase(mae, train_values, m=1)
    
    result = {
        "dataset": args.dataset,
        "model": "MOIRAI-1.0-R-base",
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "nmae": float(nmae),
        "mase": float(mase),
        "latency_ms": (elapsed * 1000.0) / (available_windows * num_nodes),
        "params": 311000000,
        "context_length": args.context_length,
        "horizon_length": args.horizon_length,
        "windows": available_windows
    }
    
    print("\nResults:")
    print(json.dumps(result, indent=2))
    
    # Save result
    output_path = Path(f"analysis/results/moirai_{args.dataset}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="acn-ev")
    parser.add_argument("--model-id", type=str, default="Salesforce/moirai-1.0-R-base")
    parser.add_argument("--context-length", type=int, default=12)
    parser.add_argument("--horizon-length", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--export-cache", action="store_true", help="Export soft targets to cache")
    args = parser.parse_args()
    
    evaluate(args)
