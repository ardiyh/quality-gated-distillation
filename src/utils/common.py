"""
Shared utilities for ST-Chronos experiments.

Centralizes functions used across training, evaluation, and precompute scripts.
"""

import torch
import numpy as np


def remap_legacy_teacher_keys(state_dict):
    """Remap old single-GAT SpatialAdapter keys to new ModuleList format.

    Old format: spatial_adapter.gat.*, spatial_adapter.out_proj.*, spatial_adapter.norm.*
    New format: spatial_adapter.gat_layers.0.*, spatial_adapter.projs.0.*, spatial_adapter.norms.0.*

    Args:
        state_dict: Model state dictionary (potentially from old checkpoint).

    Returns:
        New state dictionary with remapped keys.
    """
    new_sd = {}
    remapped = False
    for k, v in state_dict.items():
        new_k = k
        if k.startswith("spatial_adapter.gat."):
            new_k = k.replace("spatial_adapter.gat.", "spatial_adapter.gat_layers.0.")
            remapped = True
        elif k.startswith("spatial_adapter.out_proj."):
            new_k = k.replace("spatial_adapter.out_proj.", "spatial_adapter.projs.0.")
            remapped = True
        elif k.startswith("spatial_adapter.norm."):
            new_k = k.replace("spatial_adapter.norm.", "spatial_adapter.norms.0.")
            remapped = True
        new_sd[new_k] = v
    if remapped:
        print("  Remapped legacy checkpoint keys to new SpatialAdapter format")
    return new_sd


def compute_metrics(pred, true):
    """Compute MAE, RMSE, MAPE, nMAE between predictions and ground truth.

    Args:
        pred: Predictions. Tensor or numpy array of shape [B, N, T] or similar.
        true: Ground truth. Same shape as pred.

    Returns:
        Tuple of (mae, rmse, mape, nmae) as floats.
        nmae = MAE / mean(|y_true|) — scale-agnostic, comparable across datasets.
    """
    if torch.is_tensor(pred):
        pred = pred.detach().float().cpu().numpy()
    if torch.is_tensor(true):
        true = true.detach().float().cpu().numpy()

    mae = np.mean(np.abs(pred - true))
    rmse = np.sqrt(np.mean((pred - true) ** 2))

    # Use top-50% by magnitude as mask to handle both raw and normalized data.
    # Avoids division near zero while remaining scale-agnostic.
    threshold = np.percentile(np.abs(true), 50)
    mask = np.abs(true) > max(threshold, 1e-3)
    if np.sum(mask) > 0:
        mape = np.mean(np.abs((pred[mask] - true[mask]) / (np.abs(true[mask]) + 1e-8))) * 100
    else:
        mape = 0.0

    # nMAE = MAE / mean(|y_true|): scale-agnostic for cross-dataset comparison in paper.
    mean_abs_true = np.mean(np.abs(true))
    nmae = mae / mean_abs_true if mean_abs_true > 1e-8 else 0.0

    return mae, rmse, mape, nmae


def compute_mase(mae_test: float, train_true: np.ndarray, m: int = 1) -> float:
    """Compute MASE (Mean Absolute Scaled Error).

    MASE = mae_test / naive_mae_train, where naive_mae_train is the mean
    absolute error of the lag-m naive forecast on the training set.

    Args:
        mae_test: already-computed MAE on the test set (scalar float)
        train_true: ground-truth training series, shape [T, N], [T], or [B, N, T].
            For correct multivariate MASE, should compute lag errors per node then average.
        m: seasonal lag for naive forecast (default 1 = random-walk naive)

    Returns:
        MASE as float. Returns NaN if denominator is near zero.

    Note: Current implementation flattens [T, N] before computing lag, which mixes
    node-to-node differences with time differences. This is a known bug.
    For paper, either (a) disable MASE reporting, or (b) compute manually per-node.
    """
    if torch.is_tensor(train_true):
        train_true = train_true.detach().cpu().numpy()

    train_arr = np.asarray(train_true, dtype=np.float64)

    if train_arr.ndim == 1:
        train_flat = train_arr
    elif train_arr.ndim == 2:
        T, N = train_arr.shape
        naive_errors_per_node = []
        for n in range(N):
            node_series = train_arr[:, n]
            node_errors = np.abs(node_series[m:] - node_series[:-m])
            naive_errors_per_node.append(np.mean(node_errors))
        naive_mae = np.mean(naive_errors_per_node)
    else:
        train_flat = train_arr.reshape(train_arr.shape[0], -1).flatten()
        naive_errors = np.abs(train_flat[m:] - train_flat[:-m])
        naive_mae = np.mean(naive_errors)

    if naive_mae < 1e-8:
        return float("nan")

    return float(mae_test / naive_mae)
