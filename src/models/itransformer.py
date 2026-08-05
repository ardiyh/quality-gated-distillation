import torch
import torch.nn as nn


class iTransformer(nn.Module):
    """
    iTransformer baseline.

    Nodes are treated as tokens, and each node's input time window is projected
    into a latent embedding before standard Transformer encoding.
    """

    def __init__(
        self,
        num_nodes: int,
        in_steps: int = 12,
        out_steps: int = 12,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps

        self.input_proj = nn.Linear(in_steps, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_proj = nn.Linear(d_model, out_steps)

    def forward(self, x, edge_index=None, edge_weight=None):
        """
        Args:
            x: [B, N, T]
        Returns:
            [B, N, out_steps]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x to have shape [B, N, T], got {tuple(x.shape)}")
        if x.size(1) != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} nodes, got {x.size(1)}")
        if x.size(2) != self.in_steps:
            raise ValueError(f"Expected {self.in_steps} input steps, got {x.size(2)}")

        h = self.input_proj(x)
        h = self.encoder(h)
        return self.output_proj(h)


if __name__ == "__main__":
    model = iTransformer(num_nodes=207, in_steps=12, out_steps=12)
    x = torch.randn(4, 207, 12)
    y = model(x)
    print("Output shape:", tuple(y.shape))
    assert y.shape == (4, 207, 12)
    print("Smoke test passed.")
