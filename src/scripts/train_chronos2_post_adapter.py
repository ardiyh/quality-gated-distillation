#!/usr/bin/env python3
"""Train residual post-adapters on cached Chronos2 forecasts."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.chronos2_post_adapter import GraphResidualAdapter, LinearResidualCalibrator  # noqa: E402
from utils.common import compute_mase, compute_metrics  # noqa: E402
from utils.data_loader import load_traffic_data  # noqa: E402


class CachedChronos2Dataset(Dataset):
    def __init__(self, split_payload):
        self.forecast = split_payload["forecast"].float()
        self.target = split_payload["target"].float()
        self.context_features = split_payload["context_features"].float()
        if not (
            self.forecast.shape == self.target.shape
            and self.forecast.shape[:2] == self.context_features.shape[:2]
        ):
            raise ValueError(
                "Cache shape mismatch: "
                f"forecast={tuple(self.forecast.shape)}, "
                f"target={tuple(self.target.shape)}, "
                f"context_features={tuple(self.context_features.shape)}"
            )

    def __len__(self):
        return self.forecast.shape[0]

    def __getitem__(self, idx):
        return {
            "forecast": self.forecast[idx],
            "target": self.target[idx],
            "context_features": self.context_features[idx],
        }


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Train Chronos2 residual post-adapter")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--dataset", default="ecl", choices=["ecl"])
    parser.add_argument("--adapter", choices=["linear", "gat"], required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--checkpoint", required=True)
    return parser


def count_trainable_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def make_model(args, horizon, context_dim):
    if args.adapter == "linear":
        return LinearResidualCalibrator(horizon=horizon, context_dim=context_dim)
    return GraphResidualAdapter(
        horizon=horizon,
        context_dim=context_dim,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
    )


def run_epoch(model, loader, edge_index, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    criterion = nn.L1Loss()
    total_loss = 0.0
    batches = 0

    for batch in loader:
        forecast = batch["forecast"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        context_features = batch["context_features"].to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        pred = model(forecast, context_features, edge_index)
        loss = criterion(pred, target)

        if is_train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += float(loss.item())
        batches += 1

    return total_loss / max(1, batches)


@torch.no_grad()
def predict_all(model, loader, edge_index, device):
    model.eval()
    preds = []
    targets = []
    latencies = []

    for batch in loader:
        forecast = batch["forecast"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        context_features = batch["context_features"].to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model(forecast, context_features, edge_index)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        preds.append(pred.cpu())
        targets.append(target.cpu())
        latencies.extend([elapsed_ms / forecast.shape[0]] * forecast.shape[0])

    return torch.cat(preds, dim=0), torch.cat(targets, dim=0), float(np.mean(latencies))


def build_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_path = BASE_DIR / args.cache
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if cache["dataset"] != args.dataset:
        raise ValueError(f"Cache dataset {cache['dataset']} != args.dataset {args.dataset}")

    train_ds = CachedChronos2Dataset(cache["splits"]["train"])
    val_ds = CachedChronos2Dataset(cache["splits"]["val"])
    test_ds = CachedChronos2Dataset(cache["splits"]["test"])

    horizon = train_ds.forecast.shape[-1]
    context_dim = train_ds.context_features.shape[-1]
    model = make_model(args, horizon, context_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    _data, edge_index, _edge_weight, _timestamps = load_traffic_data(args.dataset)
    edge_index = edge_index.to(device)

    train_loader = build_loader(train_ds, args.batch_size, True, args.num_workers)
    val_loader = build_loader(val_ds, args.batch_size, False, args.num_workers)
    test_loader = build_loader(test_ds, args.batch_size, False, args.num_workers)

    checkpoint_path = BASE_DIR / args.checkpoint
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    patience_counter = 0
    print(
        f"Training Chronos2 {args.adapter} post-adapter on {args.dataset} "
        f"device={device} params={count_trainable_params(model):,}"
    )

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_loss = run_epoch(model, train_loader, edge_index, device, optimizer)
        val_pred, val_true, _lat = predict_all(model, val_loader, edge_index, device)
        val_mae, _rmse, _mape, _nmae = compute_metrics(val_pred, val_true)
        epoch_time = time.time() - epoch_start

        print(
            f"Epoch {epoch}/{args.epochs} | train_l1={train_loss:.6f} "
            f"| val_mae={val_mae:.4f} | time={epoch_time:.1f}s"
        )

        if val_mae < best_val:
            best_val = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Saved best adapter (val_mae={best_val:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch} (patience={args.patience})")
                break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    test_pred, test_true, latency_ms = predict_all(model, test_loader, edge_index, device)
    mae, rmse, mape, nmae = compute_metrics(test_pred, test_true)

    raw_data, _edge_index, _edge_weight, _timestamps = load_traffic_data(args.dataset)
    n_train = int(raw_data.shape[0] * 0.7)
    train_true = raw_data[:n_train].squeeze(-1).numpy()
    mase = compute_mase(mae, train_true, m=1)

    display = "Linear Calibrator" if args.adapter == "linear" else "GAT Post-Adapter"
    row = {
        "name": f"Chronos2 + {display}",
        "dataset": args.dataset,
        "adapter": args.adapter,
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "nmae": float(nmae),
        "mase": None if np.isnan(mase) else float(mase),
        "latency_ms": float(latency_ms),
        "params": count_trainable_params(model),
        "context_length": int(cache["input_len"]),
        "prediction_length": int(cache["output_len"]),
        "cache": args.cache,
        "checkpoint": args.checkpoint,
        "notes": "Adapter latency excludes frozen Chronos2 cache generation.",
    }

    output_path = BASE_DIR / args.output_json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump([row], f, indent=2)
        f.write("\n")

    print(json.dumps(row, indent=2))
    print(f"Saved results: {output_path}")
    print(f"Saved checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
