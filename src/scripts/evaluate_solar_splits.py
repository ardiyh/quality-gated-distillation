"""Split-specific Solar-AL evaluation helpers and refresh entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.evaluate_all import (  # noqa: E402
    evaluate_model,
    load_student_attention,
    load_student_mlp,
    load_teacher,
)
from utils.common import compute_mase, compute_metrics
from utils.data_loader import SlidingWindowDataset, get_scaler

RESULT_FILENAMES = {
    "malam": "results_solar-al_malam.json",
    "siang": "results_solar-al_siang.json",
}

MODEL_CHECKPOINTS = {
    "Teacher (ST-Chronos)": "teacher_solar-al_tuned.pth",
    "Student-MLP (Baseline)": "student_baseline_solar-al.pth",
    "Student-MLP (KD)": "best_student_solar-al.pth",
    "Student-Attn (KD+AT)": "best_student_attention_solar-al_v1.pth",
}


def load_solar_values():
    """Load the raw Solar-AL matrix from the canonical HDF5 file."""
    h5_path = BASE_DIR / "data" / "SolarAl" / "solar_al.h5"
    df = pd.read_hdf(h5_path)
    return df.values.astype(np.float32)


def build_solar_split_masks(values_2d):
    values_2d = np.asarray(values_2d)
    active = values_2d.sum(axis=1) > 0
    return {
        "malam": ~active,
        "siang": active,
    }


def compute_split_metrics(y_pred, y_true, train_true):
    mae, rmse, mape, nmae = compute_metrics(y_pred, y_true)
    mase = compute_mase(mae, train_true)
    if np.mean(np.abs(y_true)) <= 1e-8:
        nmae = None
    if np.count_nonzero(np.abs(y_true) > 1e-8) == 0:
        mape = None
    if np.isnan(mase):
        mase = None
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": None if mape is None else float(mape),
        "nmae": None if nmae is None else float(nmae),
        "mase": None if mase is None else float(mase),
    }


def refresh_split_rows(rows, metrics_by_name):
    refreshed = []
    for row in rows:
        updated = dict(row)
        updated.update(metrics_by_name[row["name"]])
        refreshed.append(updated)
    return refreshed


def refresh_split_results():
    raw_values = load_solar_values()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_data = torch.tensor(raw_values[..., None], dtype=torch.float32)
    scaler = get_scaler(full_data, train_ratio=0.7, per_node=False)
    normalized = scaler.transform(full_data)

    # Reuse the canonical Solar-AL adjacency loader from the existing pipeline.
    from utils.data_loader import load_traffic_data

    _, edge_index, _, _ = load_traffic_data("solar-al")
    edge_index = edge_index.to(device)

    models = {
        "Teacher (ST-Chronos)": load_teacher(
            num_nodes=raw_values.shape[1],
            device=device,
            dataset="solar-al",
            teacher_checkpoint=MODEL_CHECKPOINTS["Teacher (ST-Chronos)"],
        ),
        "Student-MLP (Baseline)": load_student_mlp(
            raw_values.shape[1],
            MODEL_CHECKPOINTS["Student-MLP (Baseline)"],
            device,
        ),
        "Student-MLP (KD)": load_student_mlp(
            raw_values.shape[1],
            MODEL_CHECKPOINTS["Student-MLP (KD)"],
            device,
        ),
        "Student-Attn (KD+AT)": load_student_attention(
            raw_values.shape[1],
            MODEL_CHECKPOINTS["Student-Attn (KD+AT)"],
            device,
        ),
    }

    split_masks = build_solar_split_masks(raw_values)
    outputs = {}
    for split_name in ("malam", "siang"):
        split_mask = split_masks[split_name]
        split_raw = raw_values[split_mask]
        split_norm = normalized[split_mask]

        split_len = len(split_raw)
        train_end = int(split_len * 0.7)
        val_len = int(split_len * 0.1)
        test_start = train_end + val_len
        train_true = split_raw[:train_end]
        test_data = split_norm[test_start:]
        test_loader = DataLoader(
            SlidingWindowDataset(test_data, input_len=12, output_len=12),
            batch_size=16,
            shuffle=False,
        )

        metrics_by_name = {}
        for name, model in models.items():
            result, preds, trues, _ = evaluate_model(
                model,
                test_loader,
                edge_index,
                device,
                name,
                scaler=scaler,
                train_true=train_true,
            )
            split_metrics = compute_split_metrics(
                y_pred=preds,
                y_true=trues,
                train_true=train_true,
            )
            # Keep direct MAE/RMSE from evaluate_model, but sanitize metrics whose
            # denominators can be undefined on degenerate all-zero splits.
            result["mape"] = split_metrics["mape"]
            result["nmae"] = split_metrics["nmae"]
            result["mase"] = split_metrics["mase"]
            metrics_by_name[name] = result

        result_path = BASE_DIR / "results" / RESULT_FILENAMES[split_name]
        rows = json.loads(result_path.read_text())
        refreshed = refresh_split_rows(rows, metrics_by_name)
        result_path.write_text(json.dumps(refreshed, indent=2) + "\n")
        outputs[split_name] = refreshed

    return outputs


def main():
    parser = argparse.ArgumentParser(description="Refresh Solar-AL split evaluation results.")
    parser.parse_args()
    refresh_split_results()


if __name__ == "__main__":
    main()
