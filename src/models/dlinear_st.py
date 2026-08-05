import torch
import torch.nn as nn


class MovingAverage(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1)

    def forward(self, x):
        """
        Args:
            x: [B, N, T]
        Returns:
            Moving average trend with same shape.
        """
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        x_padded = torch.nn.functional.pad(x, (pad_left, pad_right), mode="replicate")
        return self.avg(x_padded)


class DLinearST(nn.Module):
    """
    DLinear baseline with per-node trend and residual projections.
    """

    def __init__(self, num_nodes, in_steps=12, out_steps=12):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps

        self.decomposition = MovingAverage(kernel_size=3)
        # Vectorized per-node weights: [N, out_steps, in_steps]
        self.trend_weight    = nn.Parameter(torch.empty(num_nodes, out_steps, in_steps))
        self.trend_bias      = nn.Parameter(torch.zeros(num_nodes, out_steps))
        self.residual_weight = nn.Parameter(torch.empty(num_nodes, out_steps, in_steps))
        self.residual_bias   = nn.Parameter(torch.zeros(num_nodes, out_steps))
        nn.init.kaiming_uniform_(self.trend_weight,    a=0.01)
        nn.init.kaiming_uniform_(self.residual_weight, a=0.01)

    def forward(self, x, edge_index=None, edge_weight=None):
        # x: [B, N, T]
        trend    = self.decomposition(x)   # [B, N, T]
        residual = x - trend

        # trend_weight: [N, out_steps, in_steps]
        # [B, N, T] → unsqueeze → [B, N, T, 1] then batched: einsum bni,noi->bno
        trend_out    = torch.einsum("bnt,not->bno", trend,    self.trend_weight)    + self.trend_bias
        residual_out = torch.einsum("bnt,not->bno", residual, self.residual_weight) + self.residual_bias
        return trend_out + residual_out    # [B, N, out_steps]


if __name__ == "__main__":
    model = DLinearST(num_nodes=207, in_steps=12, out_steps=12)
    x = torch.randn(4, 207, 12)
    y = model(x)
    print("Output shape:", tuple(y.shape))
    assert y.shape == (4, 207, 12)
    print("Smoke test passed.")
