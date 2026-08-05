import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


def _make_batched_edge_index(edge_index, batch_size, num_nodes):
    """Expand one graph topology across a batch by offsetting node IDs."""
    num_edges = edge_index.shape[1]
    repeated = edge_index.repeat(1, batch_size)
    offsets = (torch.arange(batch_size, device=edge_index.device) * num_nodes).repeat_interleave(num_edges)
    return repeated + offsets.unsqueeze(0)


class LinearResidualCalibrator(nn.Module):
    """Per-node residual calibration on top of frozen Chronos2 forecasts."""

    def __init__(self, horizon: int = 12, context_dim: int = 3):
        super().__init__()
        self.horizon = horizon
        self.context_dim = context_dim
        self.proj = nn.Linear(horizon + context_dim, horizon)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, forecast, context_features, edge_index=None):
        features = torch.cat([forecast, context_features], dim=-1)
        residual = self.proj(features)
        return forecast + residual


class GraphResidualAdapter(nn.Module):
    """Graph residual adapter on top of frozen Chronos2 forecasts."""

    def __init__(
        self,
        horizon: int = 12,
        context_dim: int = 3,
        hidden_dim: int = 64,
        heads: int = 4,
    ):
        super().__init__()
        self.horizon = horizon
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.heads = heads

        self.input_proj = nn.Linear(horizon + context_dim, hidden_dim)
        self.gat = GATv2Conv(hidden_dim, hidden_dim, heads=heads, concat=False)
        self.act = nn.GELU()
        self.residual_head = nn.Linear(hidden_dim, horizon)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, forecast, context_features, edge_index):
        if edge_index is None:
            raise ValueError("GraphResidualAdapter requires edge_index")

        batch_size, num_nodes, _ = forecast.shape
        features = torch.cat([forecast, context_features], dim=-1)
        hidden = self.act(self.input_proj(features.reshape(batch_size * num_nodes, -1)))

        batched_edge_index = _make_batched_edge_index(edge_index, batch_size, num_nodes)
        hidden = self.act(self.gat(hidden, batched_edge_index))
        residual = self.residual_head(hidden).reshape(batch_size, num_nodes, self.horizon)
        return forecast + residual
