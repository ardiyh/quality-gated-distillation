#!/usr/bin/env python3
"""Evaluate pure Chronos2 default forecasts on one dataset."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.common import compute_mase, compute_metrics  # noqa: E402
from utils.data_loader import DATASETS, load_traffic_data  # noqa: E402


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Evaluate pure Chronos2 default on one dataset")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--model-id", default="amazon/chronos-2")
    parser.add_argument("--context-length", type=int, default=168)
    parser.add_argument("--prediction-length", type=int, default=12)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--window-start", type=int, default=0)
    parser.add_argument("--window-batch-size", type=int, default=64)
    parser.add_argument("--chronos-batch-size", type=int, default=512)
    parser.add_argument("--device-map", default="cuda")
    parser.add_argument("--quantile-levels", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--mape-threshold", type=float, default=None)
    parser.add_argument("--output-json", required=True)
    return parser


def build_batched_context_df(contexts, context_timestamps, node_ids):
    contexts = np.asarray(contexts, dtype=np.float32)
    context_timestamps = np.asarray(context_timestamps, dtype="datetime64[ns]")
    if contexts.ndim != 3:
        raise ValueError(f"contexts must have shape [B, L, N], got {contexts.shape}")
    if context_timestamps.shape != contexts.shape[:2]:
        raise ValueError(
            f"context_timestamps must have shape {contexts.shape[:2]}, got {context_timestamps.shape}"
        )

    batch_size, context_length, num_nodes = contexts.shape
    if num_nodes != len(node_ids):
        raise ValueError(f"context node count {num_nodes} != node_ids {len(node_ids)}")

    series_ids = np.array(
        [f"w{window_idx}::{node_id}" for window_idx in range(batch_size) for node_id in node_ids],
        dtype=str,
    )
    ids = np.repeat(series_ids, context_length)
    timestamps = np.repeat(context_timestamps[:, None, :], len(node_ids), axis=1).reshape(-1)
    targets = contexts.transpose(0, 2, 1).reshape(-1)
    return pd.DataFrame({"id": ids, "timestamp": pd.to_datetime(timestamps), "target": targets})


def median_column(pred_df):
    for candidate in ("0.5", 0.5, "predictions", "mean"):
        if candidate in pred_df.columns:
            return candidate
    raise ValueError(f"Cannot find median prediction column in {list(pred_df.columns)}")


def extract_batched_predictions(pred_df, node_ids, prediction_length, batch_size):
    value_col = median_column(pred_df)
    series_ids = [f"w{window_idx}::{node_id}" for window_idx in range(batch_size) for node_id in node_ids]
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


def synthetic_context_timestamps(window_indices, context_length, offset):
    base = pd.Timestamp("2000-01-01")
    rows = []
    stride = context_length + 32
    for window_idx in window_indices:
        start = base + int(window_idx) * stride * offset
        rows.append(pd.date_range(start=start, periods=context_length, freq=offset).to_numpy(dtype="datetime64[ns]"))
    return np.stack(rows, axis=0)


def count_parameters(pipeline):
    model = getattr(pipeline, "model", None)
    if model is None or not hasattr(model, "parameters"):
        return None
    return int(sum(param.numel() for param in model.parameters()))


def aggregate_stats(pred, true, mape_threshold=None):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    abs_error = np.abs(pred - true)
    threshold = np.percentile(np.abs(true), 50) if mape_threshold is None else float(mape_threshold)
    mask = np.abs(true) > max(threshold, 1e-3)
    return {
        "num_points": int(true.size),
        "abs_error_sum": float(abs_error.sum()),
        "squared_error_sum": float(np.square(pred - true).sum()),
        "true_abs_sum": float(np.abs(true).sum()),
        "mape_abs_pct_sum": float((np.abs((pred[mask] - true[mask]) / (np.abs(true[mask]) + 1e-8))).sum() * 100.0)
        if np.sum(mask) > 0
        else 0.0,
        "mape_count": int(np.sum(mask)),
    }


def resolve_window_range(available_windows, window_start, max_windows):
    window_start = max(0, int(window_start))
    if window_start >= available_windows:
        raise ValueError(f"window_start={window_start} outside available_windows={available_windows}")
    if max_windows and max_windows > 0:
        count = min(int(max_windows), available_windows - window_start)
    else:
        count = available_windows - window_start
    return window_start, count


def build_row(args, preds, trues, train_true, latency_ms, params, available_windows, evaluated_windows):
    mae, rmse, mape, nmae = compute_metrics(preds, trues)
    mase = compute_mase(mae, train_true, m=1)
    row = {
        "name": "Chronos2-Default",
        "dataset": args.dataset,
        "model_id": args.model_id,
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "nmae": float(nmae),
        "mase": None if np.isnan(mase) else float(mase),
        "latency_ms": float(latency_ms),
        "params": params,
        "context_length": int(args.context_length),
        "prediction_length": int(args.prediction_length),
        "window_start": int(args.window_start),
        "max_windows": int(evaluated_windows),
        "available_windows": int(available_windows),
        "status": "ok",
        "notes": "Pure Chronos2 default predict_df on original-scale data; no spatial adapter.",
    }
    row.update(aggregate_stats(preds, trues, mape_threshold=args.mape_threshold))
    return row


def evaluate(args):
    from chronos import Chronos2Pipeline

    data, _edge_index, _edge_weight, timestamps = load_traffic_data(args.dataset)
    values = data.squeeze(-1).numpy().astype(np.float32)
    timestamps = pd.DatetimeIndex(timestamps)
    regular_offset = infer_regular_offset(timestamps)
    node_ids = [str(idx) for idx in range(values.shape[1])]

    total_len = values.shape[0]
    train_end = int(total_len * 0.7)
    test_start = int(total_len * 0.8)
    test_len = total_len - test_start
    available_windows = test_len - args.context_length - args.prediction_length + 1
    if available_windows <= 0:
        raise ValueError(
            f"Not enough test data for context={args.context_length}, prediction={args.prediction_length}"
        )
    window_start, n_windows = resolve_window_range(
        available_windows, args.window_start, args.max_windows
    )

    print(f"Loading Chronos2 model: {args.model_id}")
    pipeline = Chronos2Pipeline.from_pretrained(args.model_id, device_map=args.device_map)
    params = count_parameters(pipeline)

    preds = []
    trues = []
    latencies = []
    total_batches = int(np.ceil(n_windows / args.window_batch_size))

    for batch_idx, relative_start in enumerate(range(0, n_windows, args.window_batch_size)):
        relative_end = min(relative_start + args.window_batch_size, n_windows)
        current_batch = relative_end - relative_start
        batch_start = window_start + relative_start
        batch_end = window_start + relative_end

        context_batch = []
        true_batch = []
        window_indices = []
        for window_idx in range(batch_start, batch_end):
            start = test_start + window_idx
            context_batch.append(values[start : start + args.context_length])
            true_batch.append(
                values[start + args.context_length : start + args.context_length + args.prediction_length]
            )
            window_indices.append(window_idx)

        context_batch = np.stack(context_batch, axis=0)
        true_batch = np.stack(true_batch, axis=0).transpose(0, 2, 1)
        timestamp_batch = synthetic_context_timestamps(
            window_indices, args.context_length, regular_offset
        )
        context_df = build_batched_context_df(context_batch, timestamp_batch, node_ids)

        t0 = time.perf_counter()
        pred_df = pipeline.predict_df(
            context_df,
            prediction_length=args.prediction_length,
            quantile_levels=args.quantile_levels,
            id_column="id",
            timestamp_column="timestamp",
            target="target",
            batch_size=args.chronos_batch_size,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pred_batch = extract_batched_predictions(
            pred_df, node_ids, args.prediction_length, current_batch
        )
        preds.append(pred_batch)
        trues.append(true_batch)
        latencies.extend([elapsed_ms / current_batch] * current_batch)
        print(
            f"{args.dataset}: batch {batch_idx + 1}/{total_batches} "
            f"windows {batch_start + 1}-{batch_end}/{available_windows}, "
            f"{elapsed_ms / current_batch:.2f} ms/window"
        )

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    train_true = values[:train_end]
    return build_row(
        args=args,
        preds=preds,
        trues=trues,
        train_true=train_true,
        latency_ms=float(np.mean(latencies)),
        params=params,
        available_windows=available_windows,
        evaluated_windows=n_windows,
    )


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    row = evaluate(args)
    output_path = BASE_DIR / args.output_json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump([row], f, indent=2)
        f.write("\n")
    print(json.dumps(row, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
