"""
Train 2024-era baseline models for ST-Chronos comparison.

Supported models:
  itransformer  — iTransformer (Liu et al., ICLR 2024)
  staeformer    — STAEformer   (Liu et al., ACM MM 2023)
  dlinear       — DLinear-ST   (Zeng et al., AAAI 2023)

Usage:
  python scripts/train_baseline.py --model itransformer --dataset metr-la --normalize
  python scripts/train_baseline.py --model staeformer   --dataset pems04  --normalize
  python scripts/train_baseline.py --model itransformer --dataset ercot   --normalize --per-node-norm

  # Run all models on all datasets (DGX batch mode):
  for MODEL in itransformer staeformer dlinear; do
    for DS in metr-la pems-bay solar-al sdwpf pems04 pems03 gefcom-wind opsd-wind ercot ecl; do
      python scripts/train_baseline.py --model $MODEL --dataset $DS --normalize
    done
  done
"""

import os
import sys
import argparse
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.data_loader import (
    load_traffic_data, SlidingWindowDataset, DATASETS,
    get_scaler, NORM_RECOMMENDATION,
)
from utils.common import compute_metrics

torch.backends.cudnn.benchmark = True


# ── Model registry ────────────────────────────────────────────────────────────

def load_model(model_name, num_nodes, in_steps, out_steps, device):
    name = model_name.lower()
    if name == "itransformer":
        from models.itransformer import iTransformer
        return iTransformer(num_nodes=num_nodes, in_steps=in_steps,
                            out_steps=out_steps).to(device)
    elif name == "staeformer":
        from models.staeformer import STAEformer
        return STAEformer(num_nodes=num_nodes, in_steps=in_steps,
                          out_steps=out_steps).to(device)
    elif name in ("dlinear", "dlinear_st"):
        from models.dlinear_st import DLinearST
        return DLinearST(num_nodes=num_nodes, in_steps=in_steps,
                         out_steps=out_steps).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}. "
                         f"Choices: itransformer, staeformer, dlinear")


# ── Training loop ─────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"Baseline: {args.model.upper()}  |  Dataset: {args.dataset}")
    print(f"Device: {device}  |  Horizon: {args.out_steps}")
    print("=" * 60)

    # ── Data ─────────────────────────────────────────────────────────────────
    data, edge_index, edge_weight, timestamps = load_traffic_data(args.dataset)
    num_nodes = data.shape[1]
    print(f"  Data shape: {data.shape}  |  Nodes: {num_nodes}")

    scaler = None
    if args.normalize:
        rec = NORM_RECOMMENDATION.get(args.dataset, "global")
        per_node = args.per_node_norm or (rec == "per_node")
        print(f"  Normalize: True (per-node={per_node}, rec={rec})")
        scaler = get_scaler(data, train_ratio=0.7, per_node=per_node)
        data = scaler.transform(data)

    # 70/10/20 split
    L = len(data)
    n_train = int(L * 0.7)
    n_val   = int(L * 0.1)
    train_data = data[:n_train]
    val_data   = data[n_train:n_train + n_val]
    test_data  = data[n_train + n_val:]

    in_steps  = args.in_steps
    out_steps = args.out_steps

    def make_loader(d, shuffle):
        ds = SlidingWindowDataset(d, in_steps, out_steps)
        return DataLoader(ds, batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.num_workers,
                          pin_memory=(device.type == "cuda"))

    train_loader = make_loader(train_data, shuffle=True)
    val_loader   = make_loader(val_data,   shuffle=False)
    test_loader  = make_loader(test_data,  shuffle=False)

    print(f"  Train/Val/Test windows: "
          f"{len(train_loader.dataset)} / {len(val_loader.dataset)} / {len(test_loader.dataset)}")

    # ── Model ────────────────────────────────────────────────────────────────
    model = load_model(args.model, num_nodes, in_steps, out_steps, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: {args.model}  |  Params: {n_params:,}")

    edge_index  = edge_index.to(device)  if edge_index  is not None else None
    edge_weight = edge_weight.to(device) if edge_weight is not None else None

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5, min_lr=1e-6)
    criterion = nn.MSELoss()

    # AMP for A100
    amp_enabled = (device.type == "cuda")
    amp_dtype   = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler_amp  = torch.cuda.amp.GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)

    # ── Train loop ────────────────────────────────────────────────────────────
    ckpt_dir = os.path.join(BASE_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{args.model}_{args.dataset}_best.pt")

    best_val_loss = float("inf")
    patience_ctr  = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        # — Train —
        model.train()
        train_loss = 0.0
        t0 = time.time()
        for x, y in train_loader:
            x = x.to(device)  # [B, N, T]
            y = y.to(device)  # [B, N, H]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_enabled):
                pred = model(x, edge_index, edge_weight)  # [B, N, H]
                loss = criterion(pred, y)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # — Validate —
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred  = model(x, edge_index, edge_weight)
                val_loss += criterion(pred, y).item()
        val_loss /= len(val_loader)

        scheduler.step(val_loss)
        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{args.epochs} | "
                  f"train={train_loss:.4f} val={val_loss:.4f} | "
                  f"{elapsed:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr  = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_ctr += 1
            if patience_ctr >= args.patience:
                print(f"  Early stop at epoch {epoch}")
                break

    # ── Test evaluation ───────────────────────────────────────────────────────
    print("\n  Loading best checkpoint for test eval...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Latency measurement (warmup + timed)
    print("  Measuring inference latency...")
    warmup_iters = 20
    timed_iters = 100
    dummy_x = torch.randn(1, num_nodes, in_steps).to(device)
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(dummy_x, edge_index, edge_weight)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(timed_iters):
            _ = model(dummy_x, edge_index, edge_weight)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    latency_ms = (t1 - t0) / timed_iters * 1000

    preds_list, truth_list = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            pred = model(x, edge_index, edge_weight)
            preds_list.append(pred.cpu())
            truth_list.append(y)

    preds = torch.cat(preds_list, dim=0)  # [T, N, H]
    truth = torch.cat(truth_list, dim=0)

    if scaler is not None:
        preds = scaler.inverse_transform(preds)
        truth = scaler.inverse_transform(truth)

    mae, rmse, mape, nmae = compute_metrics(preds.numpy(), truth.numpy())

    print("\n" + "=" * 60)
    print(f"TEST RESULTS — {args.model.upper()} on {args.dataset}")
    print("=" * 60)
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAPE : {mape:.2f}%")
    print(f"  nMAE : {nmae:.4f}")
    print(f"  Latency: {latency_ms:.2f}ms")
    print("=" * 60)

    # ── Save results JSON ────────────────────────────────────────────────────
    results_dir = os.path.join(BASE_DIR, "results", "baselines")
    os.makedirs(results_dir, exist_ok=True)
    result = {
        "model":      args.model,
        "dataset":    args.dataset,
        "in_steps":   in_steps,
        "out_steps":  out_steps,
        "normalize":  args.normalize,
        "per_node":   args.per_node_norm,
        "params":     n_params,
        "best_val_loss": best_val_loss,
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "nmae": float(nmae),
        "latency_ms": float(latency_ms),
    }
    out_path = os.path.join(results_dir, f"{args.model}_{args.dataset}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: {out_path}")

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=["itransformer", "staeformer", "dlinear"],
                        help="Baseline model to train")
    parser.add_argument("--dataset", type=str, default="metr-la",
                        choices=list(DATASETS.keys()),
                        help="Dataset name")
    parser.add_argument("--in-steps",   type=int, default=12,
                        help="Input sequence length")
    parser.add_argument("--out-steps",  type=int, default=12,
                        help="Prediction horizon")
    parser.add_argument("--epochs",     type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--patience",   type=int, default=10)
    parser.add_argument("--num-workers",type=int, default=8)
    parser.add_argument("--normalize",  action="store_true",
                        help="Apply Z-score normalization")
    parser.add_argument("--per-node-norm", action="store_true",
                        help="Use per-node Z-score (for heterogeneous datasets)")
    args = parser.parse_args()
    train(args)
