#!/usr/bin/env python3
"""Run pure Chronos2 default benchmark for all datasets available locally."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.common import compute_mase  # noqa: E402
from utils.data_loader import DATASETS, load_traffic_data  # noqa: E402


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run pure Chronos2 benchmark across datasets")
    parser.add_argument("--datasets", nargs="+", default=sorted(DATASETS))
    parser.add_argument("--context-length", type=int, default=168)
    parser.add_argument("--prediction-length", type=int, default=12)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--window-batch-size", type=int, default=64)
    parser.add_argument("--chronos-batch-size", type=int, default=512)
    parser.add_argument("--model-id", default="amazon/chronos-2")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output-csv", default="results/tsfm/summary_chronos2_all_c168.csv")
    parser.add_argument("--output-json", default="results/tsfm/summary_chronos2_all_c168.json")
    parser.add_argument("--shard-dir", default="results/tsfm/chronos2_shards")
    return parser


def dataset_available(dataset):
    try:
        data, _edge_index, _edge_weight, _timestamps = load_traffic_data(dataset)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc).splitlines()[0], None
    return True, "", data


def available_windows(data, context_length, prediction_length):
    total_len = data.shape[0]
    test_len = total_len - int(total_len * 0.8)
    return test_len - context_length - prediction_length + 1


def mape_threshold_for_test(data, context_length, prediction_length):
    values = data.squeeze(-1).numpy()
    total_len = values.shape[0]
    test_start = int(total_len * 0.8)
    windows = available_windows(data, context_length, prediction_length)
    targets = []
    for window_idx in range(windows):
        start = test_start + window_idx + context_length
        targets.append(values[start : start + prediction_length])
    true = np.stack(targets, axis=0).transpose(0, 2, 1)
    return float(np.percentile(np.abs(true), 50))


def existing_result_path(dataset, context_length):
    return BASE_DIR / f"results/tsfm/results_chronos2_{dataset}_c{context_length}.json"


def shard_ranges(total_windows, workers):
    workers = max(1, min(int(workers), int(total_windows)))
    chunk = math.ceil(total_windows / workers)
    ranges = []
    start = 0
    while start < total_windows:
        count = min(chunk, total_windows - start)
        ranges.append((start, count))
        start += count
    return ranges


def run_command(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            command,
            cwd=BASE_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return proc


def combine_rows(dataset, rows, train_true, context_length, prediction_length, model_id):
    num_points = sum(int(row["num_points"]) for row in rows)
    abs_error_sum = sum(float(row["abs_error_sum"]) for row in rows)
    squared_error_sum = sum(float(row["squared_error_sum"]) for row in rows)
    true_abs_sum = sum(float(row["true_abs_sum"]) for row in rows)
    mape_abs_pct_sum = sum(float(row["mape_abs_pct_sum"]) for row in rows)
    mape_count = sum(int(row["mape_count"]) for row in rows)
    window_count = sum(int(row["max_windows"]) for row in rows)

    mae = abs_error_sum / num_points
    rmse = math.sqrt(squared_error_sum / num_points)
    nmae = mae / (true_abs_sum / num_points) if true_abs_sum > 1e-8 else 0.0
    mape = mape_abs_pct_sum / mape_count if mape_count > 0 else 0.0
    mase = compute_mase(mae, train_true, m=1)
    latency_ms = sum(float(row["latency_ms"]) * int(row["max_windows"]) for row in rows) / window_count
    params = rows[0].get("params")

    return {
        "name": "Chronos2-Default",
        "dataset": dataset,
        "model_id": model_id,
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "nmae": float(nmae),
        "mase": None if math.isnan(mase) else float(mase),
        "latency_ms": float(latency_ms),
        "params": params,
        "context_length": int(context_length),
        "prediction_length": int(prediction_length),
        "max_windows": int(window_count),
        "available_windows": int(window_count),
        "status": "ok",
        "notes": "Pure Chronos2 default predict_df on original-scale data; no spatial adapter.",
    }


def run_dataset(dataset, data, args):
    result_path = existing_result_path(dataset, args.context_length)
    if result_path.exists() and not args.force:
        with result_path.open("r", encoding="utf-8") as f:
            row = json.load(f)[0]
        row["status"] = row.get("status", "ok")
        row["result_json"] = str(result_path.relative_to(BASE_DIR))
        row["reused"] = True
        return row

    windows = available_windows(data, args.context_length, args.prediction_length)
    if windows <= 0:
        return {
            "dataset": dataset,
            "status": "not_enough_windows",
            "error": f"available_windows={windows}",
        }

    ranges = shard_ranges(windows, args.workers)
    mape_threshold = mape_threshold_for_test(data, args.context_length, args.prediction_length)
    shard_dir = BASE_DIR / args.shard_dir / dataset
    shard_dir.mkdir(parents=True, exist_ok=True)
    processes = []
    shard_paths = []
    print(f"{dataset}: running {len(ranges)} worker shard(s), windows={windows}")

    for shard_idx, (start, count) in enumerate(ranges):
        shard_json = shard_dir / f"result_{shard_idx:03d}.json"
        shard_log = shard_dir / f"result_{shard_idx:03d}.log"
        command = [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            "tsfm_env",
            "python",
            "-u",
            "scripts/evaluate_chronos2_default.py",
            "--dataset",
            dataset,
            "--model-id",
            args.model_id,
            "--context-length",
            str(args.context_length),
            "--prediction-length",
            str(args.prediction_length),
            "--window-start",
            str(start),
            "--max-windows",
            str(count),
            "--window-batch-size",
            str(args.window_batch_size),
            "--chronos-batch-size",
            str(args.chronos_batch_size),
            "--mape-threshold",
            str(mape_threshold),
            "--output-json",
            str(shard_json.relative_to(BASE_DIR)),
        ]
        processes.append((shard_idx, run_command(command, shard_log), shard_log))
        shard_paths.append(shard_json)

    failed = []
    for shard_idx, proc, shard_log in processes:
        code = proc.wait()
        if code != 0:
            failed.append(f"shard={shard_idx} exit={code} log={shard_log}")
    if failed:
        return {"dataset": dataset, "status": "failed", "error": "; ".join(failed)}

    rows = []
    for shard_path in shard_paths:
        with shard_path.open("r", encoding="utf-8") as f:
            rows.append(json.load(f)[0])

    n_train = int(data.shape[0] * 0.7)
    train_true = data[:n_train].squeeze(-1).numpy()
    row = combine_rows(
        dataset=dataset,
        rows=rows,
        train_true=train_true,
        context_length=args.context_length,
        prediction_length=args.prediction_length,
        model_id=args.model_id,
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", encoding="utf-8") as f:
        json.dump([row], f, indent=2)
        f.write("\n")
    row["result_json"] = str(result_path.relative_to(BASE_DIR))
    row["reused"] = False
    return row


def write_summary(rows, output_csv, output_json):
    json_path = BASE_DIR / output_json
    csv_path = BASE_DIR / output_csv
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")

    fieldnames = [
        "dataset",
        "status",
        "mae",
        "rmse",
        "mape",
        "nmae",
        "mase",
        "latency_ms",
        "params",
        "context_length",
        "prediction_length",
        "max_windows",
        "result_json",
        "reused",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    rows = []
    for dataset in args.datasets:
        ok, error, data = dataset_available(dataset)
        if not ok:
            print(f"{dataset}: missing_data: {error}")
            rows.append({"dataset": dataset, "status": "missing_data", "error": error})
            continue
        row = run_dataset(dataset, data, args)
        rows.append(row)
        print(f"{dataset}: {row['status']} nMAE={row.get('nmae')} MAE={row.get('mae')}")

    write_summary(rows, args.output_csv, args.output_json)
    print(f"Saved: {BASE_DIR / args.output_csv}")
    print(f"Saved: {BASE_DIR / args.output_json}")


if __name__ == "__main__":
    main()
