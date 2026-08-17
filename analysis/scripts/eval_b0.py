"""
B0 adjudication: evaluate the restored ACN-EV Student-Attn checkpoints directly.

Two artifacts disagree on exactly one number, the seed-0 KD+AT nMAE:
  rev1_batchA_graphfix.json  0.9178   (what rebuild_ledger.py reads, so what
                                       the manuscript's Tables 3 and 4 report)
  rev1_batchF.json           0.9096   (declared the CLEAN --no-compile rerun,
                                       with 0.9178 called an abnormal
                                       torch.compile-hang value)

Both checkpoints survive on disk and were restored from the Drive backup, so the
dispute can be settled by evaluation rather than by reading provenance notes.
Replicates evaluate_all.py: 70/10/20 chronological split, scaler fitted on the
train portion only, per-node normalization for ACN-EV, stride-1 windows at
L=H=12, nMAE computed after inverse transform.
"""
import os
import sys
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.expanduser("~/Disertasi/paper3_QGD/QGD-code")
sys.path.insert(0, os.path.join(REPO, "src"))
RESTORE = os.path.expanduser("~/qgd_b0_restore/STC-code")
MODELS = os.path.join(RESTORE, "models")
DATA = os.path.join(RESTORE, "data", "ACN-EV")

from utils.data_loader import (load_traffic_data, get_scaler,   # noqa: E402
                               SlidingWindowDataset)
from utils.common import compute_metrics                        # noqa: E402
from models.student_attention import AttentionST                # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Per-seed arrays as recorded by each artifact, for direct comparison.
BATCH_A_KD = [0.9178, 0.9341, 0.9083, 0.9136, 0.9109,
              0.8985, 0.9172, 0.9112, 0.9329, 0.9167]
BATCH_F_KD = [0.9096, 0.9341, 0.9083, 0.9136, 0.9109,
              0.8985, 0.9172, 0.9112, 0.9329, 0.9167]
TASK_ONLY = [0.7319, 0.7385, 0.7170, 0.7143, 0.7110,
             0.7023, 0.7097, 0.7162, 0.7102, 0.7038]


def build_test_loader():
    data_tensor, edge_index, _w, _ts = load_traffic_data("acn-ev", data_dir=DATA)
    num_nodes = data_tensor.shape[1]
    scaler = get_scaler(data_tensor, train_ratio=0.7, per_node=True)
    data_tensor = scaler.transform(data_tensor)
    test_start = int(len(data_tensor) * 0.8)
    ds = SlidingWindowDataset(data_tensor[test_start:], input_len=12, output_len=12)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    return loader, edge_index.to(DEV), num_nodes, scaler, len(ds)


COMPILED = {}


def evaluate(path, loader, edge_index, num_nodes, scaler):
    state = torch.load(path, map_location=DEV)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    # torch.compile prefixes every parameter with _orig_mod. Its presence marks
    # a checkpoint written from a compiled run, which is the distinction
    # rev1_batchF.json says separates the two seed-0 files.
    was_compiled = any(k.startswith("_orig_mod.") for k in state)
    COMPILED[os.path.basename(path)] = was_compiled
    if was_compiled:
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model = AttentionST(num_nodes, 12, 12).to(DEV)
    model.load_state_dict(state)
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(DEV), edge_index)
            preds.append(out.cpu())
            trues.append(y)
    preds = scaler.inverse_transform(torch.cat(preds).float().numpy())
    trues = scaler.inverse_transform(torch.cat(trues).float().numpy())
    _mae, _rmse, _mape, nmae = compute_metrics(preds, trues)
    return float(nmae)


def main():
    loader, edge_index, num_nodes, scaler, n_windows = build_test_loader()
    print(f"ACN-EV: N={num_nodes}, test windows={n_windows}, device={DEV}",
          flush=True)

    kd, task = [], []
    for seed in range(10):
        name = f"best_student_attention_acn-ev_graphfix_seed{seed}_v1.pth"
        kd.append(evaluate(os.path.join(MODELS, name), loader, edge_index,
                           num_nodes, scaler))
        base = (f"student_attention_baseline_acn-ev_rev1parity_seed{seed}.pth"
                if seed < 5 else
                f"student_attention_baseline_acn-ev_graphfix_seed{seed}.pth")
        task.append(evaluate(os.path.join(MODELS, base), loader, edge_index,
                             num_nodes, scaler))
        print(f"  seed {seed}: KD {kd[-1]:.4f}  task {task[-1]:.4f}", flush=True)

    clean0 = evaluate(
        os.path.join(MODELS,
                     "best_student_attention_acn-ev_graphfix_seed0_recompiled_clean_v1.pth"),
        loader, edge_index, num_nodes, scaler)
    print(f"  seed 0 RECOMPILED-CLEAN: KD {clean0:.4f}", flush=True)

    out = {
        "dataset": "acn-ev",
        "num_nodes": int(num_nodes),
        "test_windows": int(n_windows),
        "device": DEV,
        "kd_seed0_default_checkpoint": round(kd[0], 4),
        "kd_seed0_recompiled_clean_checkpoint": round(clean0, 4),
        "kd_seeds_0to9_default": [round(v, 4) for v in kd],
        "task_only_seeds_0to9": [round(v, 4) for v in task],
        "claimed_batchA_graphfix_kd": BATCH_A_KD,
        "claimed_batchF_kd": BATCH_F_KD,
        "claimed_task_only": TASK_ONLY,
        "checkpoints_written_from_compiled_run": sorted(
            k for k, v in COMPILED.items() if v),
    }

    print("\n=== torch.compile provenance (_orig_mod. prefix) ===", flush=True)
    marked = sorted(k for k, v in COMPILED.items() if v)
    print(f"  compiled checkpoints: {len(marked)} of {len(COMPILED)}", flush=True)
    for k in marked:
        print(f"    {k}", flush=True)

    print("\n=== seed 0 adjudication ===", flush=True)
    print(f"  batchA_graphfix claims  0.9178", flush=True)
    print(f"  batchF claims           0.9096", flush=True)
    print(f"  MEASURED, default ckpt  {kd[0]:.4f}", flush=True)
    print(f"  MEASURED, clean ckpt    {clean0:.4f}", flush=True)

    print("\n=== reproduction of seeds 1-9 (should match both artifacts) ===",
          flush=True)
    diffs = [abs(kd[i] - BATCH_A_KD[i]) for i in range(1, 10)]
    print(f"  max |measured - claimed| over seeds 1-9: {max(diffs):.5f}",
          flush=True)
    tdiffs = [abs(task[i] - TASK_ONLY[i]) for i in range(10)]
    print(f"  max |measured - claimed| task-only:      {max(tdiffs):.5f}",
          flush=True)

    dest = os.path.expanduser("~/qgd_b0_adjudication.json")
    with open(dest, "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nWROTE " + dest, flush=True)
    print("B0_DONE_MARKER", flush=True)


if __name__ == "__main__":
    main()
