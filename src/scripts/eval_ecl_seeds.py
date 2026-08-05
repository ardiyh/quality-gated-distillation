"""
Eval-only: run test set evaluation on saved ECL checkpoints (7 missing seeds).
Training completed (checkpoint saved at best epoch) but was OOM-killed before final eval.
"""
import torch
import numpy as np
import os, sys, re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from torch.utils.data import DataLoader
from models.student_attention import AttentionST
from utils.data_loader import load_traffic_data, SlidingWindowDataset, get_scaler
from utils.common import compute_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64  # smaller than training to reduce peak VRAM during eval

# Missing ECL seeds:
# attn_baseline seeds 1-4 → student_attention_baseline_ecl_seed{N}.pth
# attn_kdat    seeds 0-2  → best_student_attention_ecl_seed{N}_v1.pth
MISSING = [
    ("attn_baseline", "student_attention_baseline_ecl_seed1.pth", 1),
    ("attn_baseline", "student_attention_baseline_ecl_seed2.pth", 2),
    ("attn_baseline", "student_attention_baseline_ecl_seed3.pth", 3),
    ("attn_baseline", "student_attention_baseline_ecl_seed4.pth", 4),
    ("attn_kdat",     "best_student_attention_ecl_seed0_v1.pth",  0),
    ("attn_kdat",     "best_student_attention_ecl_seed1_v1.pth",  1),
    ("attn_kdat",     "best_student_attention_ecl_seed2_v1.pth",  2),
]


def strip_compiled(sd):
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def main():
    print("Loading ECL dataset...")
    data, edge_index, _, _ = load_traffic_data("ecl")
    num_nodes = data.shape[1]
    edge_index = edge_index.to(DEVICE)

    # per-node-norm (same flags used in training)
    scaler = get_scaler(data, train_ratio=0.7, per_node=True)
    data = scaler.transform(data)

    n_test_start = int(data.shape[0] * 0.8)
    test_data = data[n_test_start:]
    test_dataset = SlidingWindowDataset(test_data, input_len=12, output_len=12)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, pin_memory=True, persistent_workers=True,
                             prefetch_factor=4)

    print(f"Test samples: {len(test_dataset)}, Nodes: {num_nodes}\n")

    results = {}

    for variant, ckpt_name, seed in MISSING:
        ckpt_path = os.path.join(BASE_DIR, "models", ckpt_name)
        if not os.path.exists(ckpt_path):
            print(f"[SKIP] {ckpt_name} not found")
            continue

        student = AttentionST(num_nodes=num_nodes, in_steps=12, out_steps=12,
                              channels=32, n_heads=4).to(DEVICE)
        sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        sd = strip_compiled(sd)
        student.load_state_dict(sd)
        student.eval()

        all_preds, all_targets = [], []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for x, y in test_loader:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                pred = student(x, edge_index)
                if isinstance(pred, tuple):
                    pred = pred[0]
                all_preds.append(pred.cpu())
                all_targets.append(y.cpu())

        all_preds = torch.cat(all_preds, dim=0).float().numpy()
        all_targets = torch.cat(all_targets, dim=0).float().numpy()

        # inverse-transform
        all_preds = scaler.inverse_transform(all_preds)
        all_targets = scaler.inverse_transform(all_targets)

        mae, rmse, mape, nmae = compute_metrics(all_preds, all_targets)

        print(f"  {variant} seed={seed}: MAE={mae:.4f}  RMSE={rmse:.4f}  nMAE={nmae:.4f}")
        results[(variant, seed)] = nmae

        # Append to existing log so aggregate_multiseed.py can find it
        log_tag = "ecl"
        logfile = f"/tmp/multiseed_{variant}_{log_tag}_seed{seed}.log"
        with open(logfile, "a") as f:
            f.write(f"\n[eval_only] nMAE: {nmae:.4f}\n")
        print(f"    → appended nMAE to {logfile}")

        # free GPU memory before next run
        del student, all_preds, all_targets
        torch.cuda.empty_cache()

    print("\n=== Summary ===")
    for (v, s), nmae in results.items():
        print(f"  {v} seed={s}: nMAE={nmae:.4f}")


if __name__ == "__main__":
    main()
