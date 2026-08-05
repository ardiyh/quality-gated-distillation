import torch
import torch.nn as nn


class STAEformer(nn.Module):
    """
    STAEformer-style baseline with adaptive node embeddings.
    """

    def __init__(
        self,
        num_nodes: int,
        in_steps: int = 12,
        out_steps: int = 12,
        input_dim: int = 1,
        embed_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.input_dim = input_dim

        self.node_embedding = nn.Embedding(num_nodes, embed_dim)
        self.input_proj = nn.Linear(input_dim, embed_dim)
        self.embed_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        # Project each node's pooled embedding to out_steps (handles any horizon)
        self.output_proj = nn.Linear(in_steps * embed_dim, out_steps)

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
        bsz, num_nodes, num_steps = x.shape
        x_in = x.unsqueeze(-1)                                        # [B, N, T, 1]
        h = self.input_proj(x_in)                                     # [B, N, T, D]

        node_ids = torch.arange(num_nodes, device=x.device)
        node_emb = self.node_embedding(node_ids).view(1, num_nodes, 1, -1)
        h = self.embed_dropout(h + node_emb)                          # [B, N, T, D]

        h = h.reshape(bsz, num_nodes * num_steps, -1)                 # [B, N*T, D]
        h = self.encoder(h)                                           # [B, N*T, D]
        h = h.view(bsz, num_nodes, num_steps * h.shape[-1])           # [B, N, T*D]

        return self.output_proj(h)                                    # [B, N, out_steps]


if __name__ == "__main__":
    model = STAEformer(num_nodes=207, in_steps=12, out_steps=12)
    x = torch.randn(4, 207, 12)
    y = model(x)
    print("Output shape:", tuple(y.shape))
    assert y.shape == (4, 207, 12)
    print("Smoke test passed.")
