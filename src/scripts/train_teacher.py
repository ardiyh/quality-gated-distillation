"""
Train ST-Chronos Teacher Model.

Supports v1 (frozen Chronos + single GAT) and v2 (selective unfreeze +
attention pooling + multi-layer GAT).

Usage:
    # v1 (original)
    python -u train_teacher.py --dataset metr-la

    # v2 (improved)
    python -u train_teacher.py --dataset metr-la \
        --unfreeze-layers 2 --pool-mode attention --gat-layers 2 \
        --lr-backbone 1e-5

    # v2 with gradient checkpointing (maximises batch size on A100)
    python -u train_teacher.py --dataset metr-la \
        --unfreeze-layers 2 --gradient-checkpointing --batch-size 128

    # Ablation: random-init encoder (proves pretrained weights matter)
    python -u train_teacher.py --dataset metr-la \
        --random-init-encoder --unfreeze-layers 6
"""

import torch
import torch.nn as nn
import numpy as np
import os
import sys
import argparse
import time
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root: STC-code/
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from torch.utils.data import DataLoader
from models.teacher import STChronosTeacher
from utils.common import compute_mase, compute_metrics
from utils.data_loader import load_traffic_data, SlidingWindowDataset, get_scaler, NORM_RECOMMENDATION
from utils.teacher_checkpoints import build_teacher_checkpoint_name

# A100 optimisation: auto-tunes conv/matmul kernels after first batch
torch.backends.cudnn.benchmark = True


def train(args):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # BF16 on A100: hardware-native, no loss-scaling needed
    use_amp = DEVICE == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    # Version tag for checkpoint naming
    version = "v2" if (args.unfreeze_layers > 0 or args.pool_mode == "attention" or args.gat_layers > 1) else "v1"
    randinit_tag = "_randinit" if args.random_init_encoder else ""

    print("=" * 60)
    print(f"Training ST-Chronos Teacher ({version}{randinit_tag})")
    print("=" * 60)
    print(f"  Dataset:              {args.dataset}")
    print(f"  Device:               {DEVICE}")
    print(f"  Epochs:               {args.epochs}")
    print(f"  Batch size:           {args.batch_size}")
    print(f"  Input length:         {args.input_len}")
    print(f"  Output length:        {args.output_len}")
    print(f"  Grad accum steps:     {args.grad_accum_steps}")
    print(f"  Effective batch size: {args.batch_size * args.grad_accum_steps}")
    print(f"  LR (adapter):         {args.lr}")
    print(f"  LR (backbone):        {args.lr_backbone}")
    print(f"  Unfreeze layers:      {args.unfreeze_layers}")
    print(f"  Pool mode:            {args.pool_mode}")
    print(f"  GAT layers:           {args.gat_layers}")
    print(f"  Grad checkpointing:   {args.gradient_checkpointing}")
    print(f"  Random init:          {args.random_init_encoder}")
    print(f"  Normalize:            {args.normalize} (per-node={args.per_node_norm})")
    print(f"  AMP dtype:            {amp_dtype}")
    print(f"  Version:              {version}{randinit_tag}")
    print("=" * 60)

    # =========================================================
    # 1. Load Data
    # =========================================================
    print("\n[1/4] Loading data...")
    data, edge_index, edge_weight, timestamps = load_traffic_data(args.dataset)
    num_nodes = data.shape[1]
    edge_index = edge_index.to(DEVICE)

    if args.normalize:
        print("  Normalizing data using StandardScaler (fitted on train split only)...")
        scaler = get_scaler(data, train_ratio=0.7, per_node=args.per_node_norm)
        data = scaler.transform(data)
    else:
        scaler = None

    n = data.shape[0]
    n_train = int(n * 0.7)
    n_val = int(n * 0.1)

    train_data = data[:n_train]
    val_data = data[n_train:n_train + n_val]

    train_dataset = SlidingWindowDataset(train_data, input_len=args.input_len, output_len=args.output_len)
    val_dataset = SlidingWindowDataset(val_data, input_len=args.input_len, output_len=args.output_len)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    print(f"  Data shape: {data.shape}")
    print(f"  Train windows: {len(train_dataset)}")
    print(f"  Val windows:   {len(val_dataset)}")

    # =========================================================
    # 2. Build Model
    # =========================================================
    print("\n[2/4] Building model...")
    model = STChronosTeacher(
        chronos_model_id="amazon/chronos-t5-small",
        num_nodes=num_nodes,
        prediction_length=args.output_len,
        context_length=args.input_len,
        use_spatial=True,
        unfreeze_layers=args.unfreeze_layers,
        pool_mode=args.pool_mode,
        gat_layers=args.gat_layers,
        gradient_checkpointing=args.gradient_checkpointing,
        random_init=args.random_init_encoder,
    ).to(DEVICE)

    # =========================================================
    # 3. Optimizer with separate LR for backbone vs adapter
    # =========================================================
    backbone_params = []
    adapter_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "t5_model" in name or "chronos_wrapper" in name:
            backbone_params.append(param)
        else:
            adapter_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.lr_backbone})
        print(f"  Backbone params: {sum(p.numel() for p in backbone_params):,} (lr={args.lr_backbone})")
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": args.lr})
        print(f"  Adapter params:  {sum(p.numel() for p in adapter_params):,} (lr={args.lr})")

    optimizer = torch.optim.Adam(param_groups)
    criterion = nn.MSELoss()
    print(f"  AMP (bfloat16): {'enabled' if use_amp else 'disabled'}")

    # =========================================================
    # 4. Training Loop
    # =========================================================
    print(f"\n[3/4] Training for {args.epochs} epochs...")

    checkpoint_name = build_teacher_checkpoint_name(
        dataset=args.dataset,
        unfreeze_layers=args.unfreeze_layers,
        pool_mode=args.pool_mode,
        gat_layers=args.gat_layers,
        random_init_encoder=args.random_init_encoder,
        checkpoint_tag=args.checkpoint_tag,
    )
    checkpoint_path = os.path.join(BASE_DIR, "models", checkpoint_name)

    best_val_loss = float("inf")
    best_val_mae  = float("inf")
    patience_counter = 0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        num_batches = 0
        epoch_start = time.time()

        optimizer.zero_grad()

        for batch_idx, (x, y) in enumerate(train_loader):
            if args.max_train_batches > 0 and batch_idx >= args.max_train_batches:
                break
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                pred = model(x, edge_index)
                loss = criterion(pred, y) / args.grad_accum_steps

            loss.backward()

            if (batch_idx + 1) % args.grad_accum_steps == 0:
                if args.unfreeze_layers > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item() * args.grad_accum_steps
            num_batches += 1

            if (batch_idx + 1) % 50 == 0:
                print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {loss.item() * args.grad_accum_steps:.6f}")

        # Flush any leftover accumulated gradient
        if num_batches % args.grad_accum_steps != 0:
            if args.unfreeze_layers > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        avg_train_loss = train_loss / num_batches

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        val_batches = 0
        all_preds = []
        all_targets = []

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            for val_batch_idx, (x, y) in enumerate(val_loader):
                if args.max_val_batches > 0 and val_batch_idx >= args.max_val_batches:
                    break
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                pred = model(x, edge_index)
                loss = criterion(pred, y)
                val_loss += loss.item()
                val_batches += 1
                all_preds.append(pred.cpu())
                all_targets.append(y.cpu())

        avg_val_loss = val_loss / val_batches

        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        if args.normalize and scaler is not None:
            all_preds = scaler.inverse_transform(all_preds)
            all_targets = scaler.inverse_transform(all_targets)

        mae = torch.mean(torch.abs(all_preds - all_targets)).item()

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {avg_train_loss:.6f} | "
              f"Val Loss: {avg_val_loss:.6f} | "
              f"Val MAE: {mae:.4f} | "
              f"Time: {epoch_time:.1f}s")

        # Use val_MAE for early stopping: robust against per-node-norm scale explosions
        # (val_loss can overflow to large constant when some nodes have near-zero std)
        monitor = mae if args.normalize else avg_val_loss
        if monitor < best_val_mae:
            best_val_loss = avg_val_loss
            best_val_mae  = monitor
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  → Saved best model (val_mae={best_val_mae:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch+1} (patience={args.patience})")
                break

    # =========================================================
    # 5. Final Evaluation
    # =========================================================
    print(f"\n[4/4] Final evaluation...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
    model.eval()

    test_data = data[n_train + n_val:]
    test_dataset = SlidingWindowDataset(test_data, input_len=args.input_len, output_len=args.output_len)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    all_preds = []
    all_targets = []

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
        for test_batch_idx, (x, y) in enumerate(test_loader):
            if args.max_test_batches > 0 and test_batch_idx >= args.max_test_batches:
                break
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            pred = model(x, edge_index)
            all_preds.append(pred.cpu())
            all_targets.append(y.cpu())

    all_preds = torch.cat(all_preds, dim=0).float().numpy()
    all_targets = torch.cat(all_targets, dim=0).float().numpy()

    if args.normalize and scaler is not None:
        all_preds = scaler.inverse_transform(all_preds)
        all_targets = scaler.inverse_transform(all_targets)

    train_true = data[:n_train]
    if args.normalize and scaler is not None:
        train_true = scaler.inverse_transform(train_true)
    train_true = train_true.squeeze(-1) if train_true.ndim == 3 and train_true.shape[-1] == 1 else train_true

    mae, rmse, mape, nmae = compute_metrics(all_preds, all_targets)
    mase = compute_mase(mae, train_true, m=1)

    print("=" * 60)
    print(f"FINAL TEST RESULTS ({version}{randinit_tag})")
    print("=" * 60)
    print(f"  Dataset: {args.dataset}")
    print(f"  MAE:     {mae:.4f}")
    print(f"  RMSE:    {rmse:.4f}")
    print(f"  MAPE:    {mape:.2f}%")
    print(f"  nMAE:    {nmae:.4f}")
    print(f"  MASE:    {mase:.4f}")
    print(f"  Saved:   {checkpoint_path}")
    print("=" * 60)

    if args.results_json:
        result = {
            "name": "Teacher (ST-Chronos)",
            "dataset": args.dataset,
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "nmae": float(nmae),
            "mase": None if np.isnan(mase) else float(mase),
            "params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "input_len": int(args.input_len),
            "output_len": int(args.output_len),
            "batch_size": int(args.batch_size),
            "grad_accum_steps": int(args.grad_accum_steps),
            "epochs_requested": int(args.epochs),
            "checkpoint": checkpoint_path,
        }
        output_path = os.path.join(BASE_DIR, args.results_json)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump([result], f, indent=2)
            f.write("\n")
        print(f"  Results JSON: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ST-Chronos Teacher")

    parser.add_argument("--dataset", type=str, default="metr-la",
                        choices=["metr-la", "pems-bay", "solar-al", "sdwpf", "acn-ev", "pems04", "pems03", "ecl", "gefcom-wind", "opsd-wind", "opsd-solar", "ercot"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Per-step batch size (A100 default: 64)")
    parser.add_argument("--input-len", type=int, default=12,
                        help="Input context length. Canonical ST-Chronos uses 12.")
    parser.add_argument("--output-len", type=int, default=12,
                        help="Forecast horizon length.")
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Gradient accumulation steps (effective_bs = batch_size * grad_accum_steps)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate for adapter/head params")
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience")
    parser.add_argument("--normalize", action="store_true",
                        help="Apply Z-score normalization")
    parser.add_argument("--per-node-norm", action="store_true",
                        help="Use per-node Z-score (recommended for heterogeneous nodes)")

    # v2 args
    parser.add_argument("--unfreeze-layers", type=int, default=0,
                        help="Number of T5 encoder layers to unfreeze (0=fully frozen)")
    parser.add_argument("--pool-mode", type=str, default="mean",
                        choices=["mean", "attention"],
                        help="Temporal pooling mode")
    parser.add_argument("--gat-layers", type=int, default=1,
                        help="Number of GATv2 layers in spatial adapter")
    parser.add_argument("--lr-backbone", type=float, default=1e-5,
                        help="Learning rate for unfrozen T5 layers (should be << lr)")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Enable gradient checkpointing on T5 encoder (saves VRAM, "
                             "allows larger batch sizes when --unfreeze-layers > 0)")

    # Ablation args
    parser.add_argument("--random-init-encoder", action="store_true",
                        help="Reinitialize T5 encoder with random weights (ablation)")
    parser.add_argument("--checkpoint-tag", type=str, default=None,
                        help="Optional explicit checkpoint tag, e.g. r1 -> teacher_<dataset>_r1.pth")
    parser.add_argument("--results-json", type=str, default=None,
                        help="Optional output path for final test metrics JSON")
    parser.add_argument("--num-workers", type=int, default=8,
                        help="DataLoader num_workers (DGX A100 default: 8)")
    parser.add_argument("--max-train-batches", type=int, default=0,
                        help="Debug/smoke limit for train batches per epoch (0 = full epoch)")
    parser.add_argument("--max-val-batches", type=int, default=0,
                        help="Debug/smoke limit for validation batches per epoch (0 = full validation)")
    parser.add_argument("--max-test-batches", type=int, default=0,
                        help="Debug/smoke limit for final test batches (0 = full test)")

    args = parser.parse_args()
    train(args)
