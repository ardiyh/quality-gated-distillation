import pandas as pd
import numpy as np
import torch
import pickle
import os

# =========================================================
# Dataset Registry
# =========================================================
DATASETS = {
    "metr-la": {
        "h5_file": "metr-la.h5",
        "adj_file": "adj_mx.pkl",
        "data_subdir": "MetrLA",
    },
    "pems-bay": {
        "h5_file": "pems-bay.h5",
        "adj_file": "adj_mx_bay.pkl",
        "data_subdir": "PEMS-BAY",
    },
    "solar-al": {
        "h5_file": "solar_al.h5",
        "adj_file": "adj_mx_solar.pkl",
        "data_subdir": "SolarAl",
    },
    "sdwpf": {
        "h5_file": "sdwpf.h5",
        "adj_file": "adj_mx_sdwpf.pkl",
        "data_subdir": "SDWPF",
    },
    "acn-ev": {
        "h5_file": "acn-ev.h5",
        "adj_file": "adj_mx_acn.pkl",
        "data_subdir": "ACN-EV",
    },
    "pems04": {
        "h5_file": "pems04.h5",
        "adj_file": "adj_mx_pems04.pkl",
        "data_subdir": "PEMS04",
    },
    "pems03": {
        "h5_file": "pems03.h5",
        "adj_file": "adj_mx_pems03.pkl",
        "data_subdir": "PEMS03",
    },
    "ecl": {
        "h5_file": "ecl.h5",
        "adj_file": "adj_mx_ecl.pkl",
        "data_subdir": "ECL",
    },
    "gefcom-wind": {
        "h5_file": "gefcom_wind.h5",
        "adj_file": "adj_mx_gefcom.pkl",
        "data_subdir": "GEFCom2014",
    },
    "opsd-wind": {
        "h5_file": "opsd_wind.h5",
        "adj_file": "adj_mx_opsd.pkl",
        "data_subdir": "OPSD",
    },
    "opsd-solar": {
        "h5_file": "opsd_solar.h5",
        "adj_file": "adj_mx_opsd.pkl",
        "data_subdir": "OPSD",
    },
    "ercot": {
        "h5_file": "ercot.h5",
        "adj_file": "adj_mx_ercot.pkl",
        "data_subdir": "ERCOT",
    },
}


def load_traffic_data(dataset_name, data_dir=None):
    """
    Generic loader for traffic datasets (METR-LA, PEMS-BAY, etc.)
    
    Args:
        dataset_name: One of 'metr-la', 'pems-bay'
        data_dir: Override data directory. If None, auto-resolves to
                  st_chronos_experiment/data/{subdir}
    
    Returns:
        data_tensor: [Time, Nodes, 1] float32 tensor
        edge_index:  [2, Num_Edges] long tensor
        edge_weight: [Num_Edges] float32 tensor
        timestamps:  DatetimeIndex
    """
    dataset_name = dataset_name.lower()
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. "
                         f"Available: {list(DATASETS.keys())}")

    info = DATASETS[dataset_name]

    if data_dir is None:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = os.path.join(base, "data", info["data_subdir"])

    h5_path = os.path.join(data_dir, info["h5_file"])
    adj_path = os.path.join(data_dir, info["adj_file"])

    if not os.path.exists(h5_path):
        raise FileNotFoundError(
            f"Data file not found: {h5_path}\n"
            f"Run: python download_data.py --dataset {dataset_name}"
        )

    # Load traffic data
    df = pd.read_hdf(h5_path)
    data = df.values[..., np.newaxis]  # [Time, Nodes, 1]

    # Load adjacency
    if not os.path.exists(adj_path):
        raise FileNotFoundError(
            f"Adjacency file not found: {adj_path}\n"
            f"Run: python download_data.py --dataset {dataset_name}"
        )

    with open(adj_path, 'rb') as f:
        sensor_ids, sensor_id_to_ind, adj_mx = pickle.load(f, encoding='latin1')

    adj_tensor = torch.tensor(adj_mx, dtype=torch.float32)
    edge_index = adj_tensor.nonzero().t().contiguous()
    mask = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, mask]
    edge_weight = adj_tensor[edge_index[0], edge_index[1]]

    print(f"  Loaded {dataset_name}: {data.shape[0]} timesteps, "
          f"{data.shape[1]} nodes, {edge_index.shape[1]} edges")

    return torch.tensor(data, dtype=torch.float32), edge_index, edge_weight, df.index


def load_metr_la_data(data_dir=None):
    """Backward-compatible wrapper for METR-LA."""
    return load_traffic_data("metr-la", data_dir)


class StandardScaler:
    """Global Z-score normalization (one mean/std for entire dataset).

    Suitable for homogeneous datasets where all nodes have similar value
    ranges (e.g., METR-LA traffic speed, SDWPF wind turbines of same model).
    Handles both torch.Tensor and numpy.ndarray inputs transparently.
    """
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std
        self.per_node = False

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        """Inverse the normalization. Works with both torch.Tensor and numpy.ndarray."""
        if isinstance(data, np.ndarray):
            mean = self.mean.item() if hasattr(self.mean, 'item') else float(self.mean)
            std = self.std.item() if hasattr(self.std, 'item') else float(self.std)
            return (data * std) + mean
        else:
            return (data * self.std) + self.mean


class PerNodeStandardScaler:
    """Per-node Z-score normalization (independent mean/std per node).

    Recommended for heterogeneous datasets where nodes have very different
    value ranges, e.g.:
      - OPSD: Germany (60 GW wind capacity) vs. Belgium (4 GW)
      - ERCOT: DFW zone (20 GW load) vs. Far West (5 GW)
      - ECL: 321 meters with different consumption profiles
      - ACN-EV: charging stations with different utilization rates

    mean, std: shape [N] — one value per node, fitted on train split only.
    """
    def __init__(self, mean, std):
        # mean, std: 1-D tensors of shape [N]
        self.mean = mean
        self.std = std
        self.per_node = True

    def _reshape_for_data(self, stat, data):
        """Reshape [N] stat to broadcast correctly over data of any shape.

        Convention: node axis is always second-to-last (data.shape[-2]).
          [N]       → used as-is
          [N, H]    → stat becomes [N, 1]
          [T, N, H] → stat becomes [1, N, 1]
          [B, N, H] → stat becomes [1, N, 1]
        """
        if isinstance(data, np.ndarray):
            stat_np = stat.numpy() if hasattr(stat, 'numpy') else np.asarray(stat)
            if data.ndim == 1:
                return stat_np
            # Insert dims for all axes except the node axis
            for _ in range(data.ndim - 2):          # prepend
                stat_np = stat_np[np.newaxis, :]
            stat_np = stat_np[..., np.newaxis]       # append feature dim
            return stat_np
        else:
            if data.ndim == 1:
                return stat
            for _ in range(data.ndim - 2):
                stat = stat.unsqueeze(0)
            stat = stat.unsqueeze(-1)
            return stat

    def transform(self, data):
        mean = self._reshape_for_data(self.mean, data)
        std  = self._reshape_for_data(self.std,  data)
        normalized = (data - mean) / std
        # Clamp to prevent near-zero-std nodes from producing huge values (OK for input)
        return normalized.clamp(-10.0, 10.0)

    def inverse_transform(self, data, clamp_for_eval=False):
        """Inverse the normalization.

        Args:
            data: data to inverse-transform
            clamp_for_eval: if True, apply same clamp as transform (for compatible inverse).
                       if False (default), return unclamped original scale (for evaluation targets).
        """
        mean = self._reshape_for_data(self.mean, data)
        std  = self._reshape_for_data(self.std,  data)
        result = (data * std) + mean
        if clamp_for_eval:
            return result.clamp(-10.0, 10.0)
        return result


def get_scaler(data_tensor, train_ratio=0.7, per_node=False):
    """
    Creates a scaler fitted ONLY on the training portion to prevent data leakage.

    Args:
        data_tensor : [Time, Nodes, Features] float32 tensor
        train_ratio : fraction of data used for training (default 0.7)
        per_node    : if True, returns PerNodeStandardScaler (recommended for
                      heterogeneous datasets like OPSD, ERCOT, ECL, ACN-EV);
                      if False (default), returns global StandardScaler

    Returns:
        StandardScaler or PerNodeStandardScaler
    """
    n_train    = int(data_tensor.shape[0] * train_ratio)
    train_data = data_tensor[:n_train]           # [T_train, N, F]

    if per_node:
        # Compute per-node stats: mean/std over [T, F] axes → shape [N]
        # data_tensor is [T, N, 1]; squeeze last dim for cleaner stats
        td = train_data.squeeze(-1) if train_data.ndim == 3 else train_data
        mean = td.mean(dim=0)                    # [N]
        std  = td.std(dim=0)                     # [N]
        std  = torch.clamp(std, min=1e-8)        # avoid division by zero
        return PerNodeStandardScaler(mean, std)
    else:
        mean = train_data.mean()
        std  = train_data.std()
        if std == 0:
            std = torch.tensor(1.0)
        return StandardScaler(mean, std)


# Dataset-specific normalization recommendation
# Used by preprocess scripts and TASK.md guidance.
NORM_RECOMMENDATION = {
    # per_node=True for heterogeneous datasets
    "acn-ev":      "per_node",
    "ecl":         "per_node",
    "opsd-wind":   "per_node",
    "opsd-solar":  "per_node",
    "ercot":       "per_node",
    # global norm fine for homogeneous datasets
    "metr-la":     "global",
    "pems-bay":    "global",
    "solar-al":    "global",
    "sdwpf":       "global",
    # per_node=True per verdict D1: 358 heterogeneous nodes; original Apr-10 pipeline used per-node
    "pems03":      "per_node",
    "pems04":      "global",
    "gefcom-wind": "global",   # TARGETVAR already [0,1]
}


class SlidingWindowDataset(torch.utils.data.Dataset):
    """
    Dataset for sliding windows.
    """
    def __init__(self, data, input_len=12, output_len=12):
        # data: [Time, Nodes, Features]
        self.data = data
        self.input_len = input_len
        self.output_len = output_len
        self.total_len = len(data) - input_len - output_len + 1
        
    def __len__(self):
        return self.total_len
    
    def __getitem__(self, idx):
        x = self.data[idx : idx + self.input_len]
        y = self.data[idx + self.input_len : idx + self.input_len + self.output_len]
        
        # Remove channel dim if 1, transpose to [N, Time]
        if x.shape[-1] == 1:
            x = x.squeeze(-1)
            y = y.squeeze(-1)
            
        x = x.transpose(0, 1)  # [N, In]
        y = y.transpose(0, 1)  # [N, Out]
        
        return x, y
