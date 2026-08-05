"""
Pre-compute Teacher Outputs for Knowledge Distillation.

Runs the teacher model once on the entire dataset and caches:
  - Teacher predictions: [num_windows, N, H]
  - Attention maps:      [num_windows, heads, N, N]

Supports ST-Chronos (v1/v2) and DCRNN teachers.

Usage:
    python precompute_teacher.py --dataset metr-la
    python precompute_teacher.py --dataset metr-la --teacher-version v2
    python precompute_teacher.py --dataset metr-la --teacher-type dcrnn
"""

import torch
from torch.cuda.amp import autocast
import os
import sys
import argparse
import time
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root: STC-code/
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.data_loader import load_traffic_data, SlidingWindowDataset, DATASETS, get_scaler, NORM_RECOMMENDATION
from utils.common import remap_legacy_teacher_keys
from utils.checkpoint_tags import build_teacher_cache_name


def precompute(args):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    version = args.teacher_version
    teacher_type = args.teacher_type

    print("=" * 60)
    print(f"Pre-compute Teacher Outputs ({teacher_type} {version})")
    print("=" * 60)
    print(f"  Dataset:      {args.dataset}")
    print(f"  Device:       {DEVICE}")
    print(f"  Batch:        {args.batch_size}")
    print(f"  Teacher type: {teacher_type}")
    print(f"  Normalize:    {args.normalize} (per-node={args.per_node_norm})")
    print(f"  Version:      {version}")

    # =========================================================
    # 1. Load Data
    # =========================================================
    print("\n[1/4] Loading data...")
    data, edge_index, edge_weight, timestamps = load_traffic_data(args.dataset)
    num_nodes = data.shape[1]
    edge_index = edge_index.to(DEVICE)

    print(f"  Data shape: {data.shape}")
    print(f"  Num nodes:  {num_nodes}")

    if args.normalize:
        print("  Normalizing data using StandardScaler (fitted on train split only)...")
        scaler = get_scaler(data, train_ratio=0.7, per_node=args.per_node_norm)
        data = scaler.transform(data)

    # =========================================================
    # 2. Load Teacher
    # =========================================================
    print("\n[2/4] Loading teacher model...")

    if args.teacher_checkpoint:
        checkpoint_path = os.path.join(BASE_DIR, "models", args.teacher_checkpoint)
        if teacher_type == "dcrnn":
            from models.dcrnn import DCRNNTeacher
            teacher = DCRNNTeacher(
                num_nodes=num_nodes,
                in_channels=1,
                hidden_channels=64,
                out_channels=1,
                num_layers=2,
                K=2,
                prediction_length=12,
            ).to(DEVICE)
        elif version == "v2":
            from models.teacher import STChronosTeacher
            teacher = STChronosTeacher(
                chronos_model_id="amazon/chronos-t5-small",
                num_nodes=num_nodes,
                prediction_length=12,
                context_length=12,
                use_spatial=True,
                unfreeze_layers=args.teacher_unfreeze_layers,
                pool_mode=args.teacher_pool_mode,
                gat_layers=args.teacher_gat_layers,
            ).to(DEVICE)
        else:
            from models.teacher import STChronosTeacher
            teacher = STChronosTeacher(
                chronos_model_id="amazon/chronos-t5-small",
                num_nodes=num_nodes,
                prediction_length=12,
                context_length=12,
                use_spatial=True,
            ).to(DEVICE)
    elif teacher_type == "dcrnn":
        from models.dcrnn import DCRNNTeacher
        teacher = DCRNNTeacher(
            num_nodes=num_nodes,
            in_channels=1,
            hidden_channels=64,
            out_channels=1,
            num_layers=2,
            K=2,
            prediction_length=12,
        ).to(DEVICE)
        checkpoint_path = os.path.join(BASE_DIR, "models", f"dcrnn_{args.dataset}.pth")
    elif version == "v2":
        from models.teacher import STChronosTeacher
        teacher = STChronosTeacher(
            chronos_model_id="amazon/chronos-t5-small",
            num_nodes=num_nodes,
            prediction_length=12,
            context_length=12,
            use_spatial=True,
            unfreeze_layers=2,
            pool_mode="attention",
            gat_layers=2,
        ).to(DEVICE)
        checkpoint_path = os.path.join(BASE_DIR, "models", f"teacher_{args.dataset}_v2.pth")
    else:
        from models.teacher import STChronosTeacher
        teacher = STChronosTeacher(
            chronos_model_id="amazon/chronos-t5-small",
            num_nodes=num_nodes,
            prediction_length=12,
            context_length=12,
            use_spatial=True,
        ).to(DEVICE)
        checkpoint_path = os.path.join(BASE_DIR, "models", f"teacher_{args.dataset}_tuned.pth")

    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        if teacher_type != "dcrnn":
            ckpt = remap_legacy_teacher_keys(ckpt)
        teacher.load_state_dict(ckpt)
        print(f"  Loaded checkpoint: {checkpoint_path}")
    else:
        print(f"  WARNING: Checkpoint not found at {checkpoint_path}")
        if teacher_type != "dcrnn":
            print(f"  Using raw Chronos (zero-shot).")
        else:
            print(f"  Using untrained DCRNN (this will be bad!).")

    teacher.eval()
    teacher_params = sum(p.numel() for p in teacher.parameters())
    print(f"  Teacher params: {teacher_params:,}")

    # =========================================================
    # 3. Run Teacher on Train+Val portion only
    # =========================================================
    # Only cache windows needed for KD training (train + val).
    # Test windows are never used during distillation.
    n_total = data.shape[0]
    n_train_val = int(n_total * 0.8)  # 70% train + 10% val
    train_val_data = data[:n_train_val]
    dataset = SlidingWindowDataset(train_val_data, input_len=12, output_len=12)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    n_windows = len(dataset)
    print(f"\n[3/4] Computing teacher outputs (train+val only)...")
    print(f"  Windows: {n_windows} (of {SlidingWindowDataset(data, 12, 12).__len__()} total)")

    # Pre-allocate tensors to avoid list accumulation OOM.
    # Attention maps are averaged across heads during precompute
    # (the training script averages them anyway at line 210).
    all_preds = torch.zeros(n_windows, num_nodes, 12)
    all_attns = torch.zeros(n_windows, 1, num_nodes, num_nodes)

    start_time = time.time()
    write_idx = 0

    use_amp = DEVICE == "cuda"
    print(f"  AMP (mixed precision): {'enabled' if use_amp else 'disabled'}")

    with torch.no_grad(), autocast(enabled=use_amp):
        for batch_idx, (x, y) in enumerate(loader):
            x = x.to(DEVICE, non_blocking=True)
            teacher_pred, teacher_attn = teacher.forward_with_attention(x, edge_index)

            bs = teacher_pred.shape[0]
            all_preds[write_idx:write_idx + bs] = teacher_pred.cpu()
            # Average across heads: [B, heads, N, N] -> [B, 1, N, N]
            all_attns[write_idx:write_idx + bs] = teacher_attn.mean(dim=1, keepdim=True).cpu()
            write_idx += bs

            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(loader):
                elapsed = time.time() - start_time
                eta = elapsed / (batch_idx + 1) * (len(loader) - batch_idx - 1)
                mem_gb = (all_preds.nbytes + all_attns.nbytes) / (1024**3)
                print(f"  Batch {batch_idx+1}/{len(loader)} | "
                      f"Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s | "
                      f"Cache RAM: {mem_gb:.1f} GB")

    elapsed_total = time.time() - start_time
    print(f"  Completed in {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"  Predictions shape: {all_preds.shape}")
    print(f"  Attention maps shape: {all_attns.shape}")

    # =========================================================
    # 4. Save Cache
    # =========================================================
    print("\n[4/4] Saving cache...")

    ds_info = DATASETS[args.dataset]
    cache_dir = os.path.join(BASE_DIR, "data", ds_info["data_subdir"])
    os.makedirs(cache_dir, exist_ok=True)

    # Cache filename based on teacher type and version
    cache_name = build_teacher_cache_name(
        args.dataset,
        teacher_type=teacher_type,
        teacher_version=version,
        cache_tag=args.cache_tag,
    )
    cache_path = os.path.join(cache_dir, cache_name)
    
    cache = {
        "teacher_preds": all_preds,
        "teacher_attns": all_attns,
        "teacher_type": teacher_type,
        "version": version,
        "num_windows": len(dataset),
        "num_nodes": num_nodes,
        "input_len": 12,
        "output_len": 12,
    }
    torch.save(cache, cache_path)

    file_size_mb = os.path.getsize(cache_path) / (1024 * 1024)
    print(f"  Saved: {cache_path} ({file_size_mb:.1f} MB)")

    print("\n" + "=" * 60)
    print("PRE-COMPUTE COMPLETE")
    print("=" * 60)
    print(f"  Dataset:     {args.dataset}")
    print(f"  Version:     {version}")
    print(f"  Windows:     {len(dataset)}")
    print(f"  Cache file:  {cache_path}")
    print(f"  File size:   {file_size_mb:.1f} MB")
    print(f"  Time:        {elapsed_total:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-compute teacher outputs for KD")
    parser.add_argument("--dataset", type=str, default="metr-la",
                        choices=["metr-la", "pems-bay", "solar-al", "sdwpf", "acn-ev", "pems04", "pems03", "ecl", "gefcom-wind", "opsd-wind", "opsd-solar", "ercot"],
                        help="Dataset to pre-compute")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size (smaller = less VRAM)")
    parser.add_argument("--teacher-version", type=str, default="v1",
                        choices=["v1", "v2"],
                        help="Teacher version (for ST-Chronos)")
    parser.add_argument("--teacher-type", type=str, default="chronos",
                        choices=["chronos", "dcrnn"],
                        help="Teacher model type")
    parser.add_argument("--teacher-checkpoint", type=str, default=None,
                        help="Explicit teacher checkpoint filename to use")
    parser.add_argument("--teacher-unfreeze-layers", type=int, default=2,
                        help="Teacher encoder unfreeze depth when using explicit v2 teacher checkpoint")
    parser.add_argument("--teacher-pool-mode", type=str, default="attention",
                        choices=["mean", "attention"],
                        help="Teacher pooling mode when using explicit v2 teacher checkpoint")
    parser.add_argument("--teacher-gat-layers", type=int, default=2,
                        help="Teacher GAT depth when using explicit v2 teacher checkpoint")
    parser.add_argument("--cache-tag", type=str, default=None,
                        help="Optional suffix for saved teacher cache filename")
    parser.add_argument("--normalize", action="store_true",
                        help="Apply Z-score normalization before precomputing")
    parser.add_argument("--per-node-norm", action="store_true",
                        help="Use per-node Z-score (recommended for heterogeneous nodes)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader num_workers for parallel data loading (DGX: 4-8)")
    args = parser.parse_args()

    precompute(args)
