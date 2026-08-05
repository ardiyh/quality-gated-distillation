#!/usr/bin/env python3
"""Cache frozen Chronos2 forecasts for post-adapter training."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.data_loader import SlidingWindowDataset, load_traffic_data  # noqa: E402


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Cache Chronos2 forecasts for train/val/test splits")
    parser.add_argument("--dataset", default="ecl", choices=["acn-ev", "ecl", "metr-la", "opsd-wind", "pems-bay", "pems03", "pems04", "sdwpf", "solar-al"])
    parser.add_argument("--model-id", default="amazon/chronos-2")
    parser.add_argument("--input-len", type=int, default=168)
    parser.add_argument("--output-len", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chronos-batch-size", type=int, default=512)
    parser.add_argument(
        "--splits",
        default="train,val,test",
        help="Comma-separated split names to cache: train,val,test.",
    )
    parser.add_argument(
        "--window-start",
        type=int,
        default=0,
        help="Start window offset within each selected split.",
    )
    parser.add_argument(
        "--window-count",
        type=int,
        default=0,
        help="If >0, number of windows to cache from --window-start.",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=0,
        help="If >0, cap windows per split for smoke tests.",
    )
    parser.add_argument("--device-map", default="cuda")
    parser.add_argument(
        "--quantile-levels",
        type=float,
        nargs="+",
        default=[0.1, 0.5, 0.9],
    )
    parser.add_argument("--output", default="results/tsfm/cache_chronos2_ecl_c168_trainvaltest.pt")
    return parser


def build_batched_context_df(contexts, timestamps, node_ids):
    contexts = np.asarray(contexts, dtype=np.float32)
    timestamps = np.asarray(timestamps, dtype="datetime64[ns]")
    if contexts.ndim != 3:
        raise ValueError(f"contexts must be [B, L, N], got {contexts.shape}")
    if timestamps.shape != contexts.shape[:2]:
        raise ValueError(f"timestamps must be {contexts.shape[:2]}, got {timestamps.shape}")

    batch_size, context_length, num_nodes = contexts.shape
    if num_nodes != len(node_ids):
        raise ValueError(f"context node count {num_nodes} != node_ids {len(node_ids)}")

    series_ids = np.array(
        [f"w{batch_idx}::{node_id}" for batch_idx in range(batch_size) for node_id in node_ids],
        dtype=str,
    )
    ids = np.repeat(series_ids, context_length)
    ts = np.repeat(timestamps[:, None, :], num_nodes, axis=1).reshape(-1)
    targets = contexts.transpose(0, 2, 1).reshape(-1)
    return pd.DataFrame({"id": ids, "timestamp": pd.to_datetime(ts), "target": targets})


def median_column(pred_df):
    for candidate in ("0.5", 0.5, "predictions", "mean"):
        if candidate in pred_df.columns:
            return candidate
    raise ValueError(f"Cannot find median prediction column in {list(pred_df.columns)}")


def extract_batched_predictions(pred_df, node_ids, prediction_length, batch_size):
    value_col = median_column(pred_df)
    series_ids = [f"w{batch_idx}::{node_id}" for batch_idx in range(batch_size) for node_id in node_ids]

    work = pred_df[["id", "timestamp", value_col]].copy()
    work["id"] = pd.Categorical(work["id"].astype(str), categories=series_ids, ordered=True)
    if work["id"].isna().any():
        bad_ids = pred_df.loc[work["id"].isna(), "id"].astype(str).unique()[:5]
        raise ValueError(f"Unexpected prediction ids: {bad_ids}")

    counts = work.groupby("id", observed=False).size()
    bad_counts = counts[counts != prediction_length]
    if not bad_counts.empty:
        first_bad = str(bad_counts.index[0])
        raise ValueError(
            f"Series {first_bad} expected {prediction_length} rows, got {int(bad_counts.iloc[0])}"
        )

    values = work.sort_values(["id", "timestamp"])[value_col].to_numpy(dtype=np.float32)
    return values.reshape(batch_size, len(node_ids), prediction_length)


def infer_regular_offset(timestamps):
    timestamps = pd.DatetimeIndex(timestamps)
    if len(timestamps) < 2:
        return pd.Timedelta(hours=1)
    diffs = timestamps.to_series().diff().dropna()
    if diffs.empty:
        return pd.Timedelta(hours=1)
    return diffs.median()


def synthetic_context_timestamps(batch_size, context_length, offset):
    base = pd.Timestamp("2000-01-01")
    stride = context_length + 32
    rows = []
    for batch_idx in range(batch_size):
        start = base + batch_idx * stride * offset
        rows.append(
            pd.date_range(start=start, periods=context_length, freq=offset).to_numpy(dtype="datetime64[ns]")
        )
    return np.stack(rows, axis=0)


def compute_context_features(x):
    last = x[:, :, -1:]
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cat([last, mean, std], dim=-1)


def cache_split(name, split_data, split_timestamps, node_ids, pipeline, args):
    base_dataset = SlidingWindowDataset(split_data, input_len=args.input_len, output_len=args.output_len)
    if len(base_dataset) <= 0:
        raise ValueError(f"Split {name} has no windows")
    window_start = max(0, int(args.window_start))
    if window_start >= len(base_dataset):
        raise ValueError(f"window_start={window_start} outside split {name} windows={len(base_dataset)}")

    if args.max_windows and args.max_windows > 0:
        requested_windows = args.max_windows
    elif args.window_count and args.window_count > 0:
        requested_windows = args.window_count
    else:
        requested_windows = len(base_dataset) - window_start

    max_windows = min(requested_windows, len(base_dataset) - window_start)
    window_end = window_start + max_windows
    dataset = torch.utils.data.Subset(base_dataset, range(window_start, window_end))

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    forecasts = []
    targets = []
    context_features = []
    latencies = []

    regular_offset = infer_regular_offset(split_timestamps)
    for batch_idx, (x, y) in enumerate(loader):
        batch_size = x.shape[0]
        start_idx = window_start + batch_idx * args.batch_size
        window_offsets = np.arange(start_idx, start_idx + batch_size)
        ts_batch = synthetic_context_timestamps(batch_size, args.input_len, regular_offset)
        context_df = build_batched_context_df(
            x.transpose(1, 2).numpy(),
            ts_batch,
            node_ids,
        )

        t0 = time.perf_counter()
        pred_df = pipeline.predict_df(
            context_df,
            prediction_length=args.output_len,
            quantile_levels=args.quantile_levels,
            id_column="id",
            timestamp_column="timestamp",
            target="target",
            batch_size=args.chronos_batch_size,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pred = extract_batched_predictions(pred_df, node_ids, args.output_len, batch_size)
        forecasts.append(torch.from_numpy(pred))
        targets.append(y.float())
        context_features.append(compute_context_features(x.float()))
        latencies.extend([elapsed_ms / batch_size] * batch_size)

        print(
            f"  {name}: batch {batch_idx + 1}/{len(loader)} "
            f"({window_start + min((batch_idx + 1) * args.batch_size, max_windows)}/{window_end} windows), "
            f"{elapsed_ms / batch_size:.2f} ms/window"
        )

    return {
        "forecast": torch.cat(forecasts, dim=0).contiguous(),
        "target": torch.cat(targets, dim=0).contiguous(),
        "context_features": torch.cat(context_features, dim=0).contiguous(),
        "chronos_latency_ms": float(np.mean(latencies)) if latencies else None,
        "window_start": int(window_start),
        "window_count": int(max_windows),
        "available_windows": int(len(base_dataset)),
    }


def main(argv=None):
    args = build_arg_parser().parse_args(argv)

    from chronos import Chronos2Pipeline

    data, _edge_index, _edge_weight, timestamps = load_traffic_data(args.dataset)
    data = data.squeeze(-1)
    timestamps = pd.DatetimeIndex(timestamps)
    node_ids = [str(i) for i in range(data.shape[1])]

    n = data.shape[0]
    n_train = int(n * 0.7)
    n_val = int(n * 0.8)
    splits = {
        "train": (data[:n_train], timestamps[:n_train]),
        "val": (data[n_train:n_val], timestamps[n_train:n_val]),
        "test": (data[n_val:], timestamps[n_val:]),
    }

    print(f"Loading Chronos2 model: {args.model_id}")
    pipeline = Chronos2Pipeline.from_pretrained(args.model_id, device_map=args.device_map)
    print(f"Dataset: {args.dataset} | nodes={data.shape[1]} | input={args.input_len} | output={args.output_len}")

    selected_splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    unknown_splits = sorted(set(selected_splits) - set(splits))
    if unknown_splits:
        raise ValueError(f"Unknown split(s): {unknown_splits}")

    cached_splits = {}
    for split_name in selected_splits:
        split_data, split_timestamps = splits[split_name]
        print(f"Caching split: {split_name}")
        cached_splits[split_name] = cache_split(
            split_name,
            split_data,
            split_timestamps,
            node_ids,
            pipeline,
            args,
        )

    cache = {
        "dataset": args.dataset,
        "model_id": args.model_id,
        "input_len": int(args.input_len),
        "output_len": int(args.output_len),
        "splits": cached_splits,
    }
    output_path = BASE_DIR / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output_path)
    print(f"Saved cache: {output_path}")
    for split_name, payload in cached_splits.items():
        print(
            f"  {split_name}: forecast={tuple(payload['forecast'].shape)} "
            f"target={tuple(payload['target'].shape)} "
            f"context_features={tuple(payload['context_features'].shape)}"
        )


if __name__ == "__main__":
    main()
