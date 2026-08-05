import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


def _make_batched_edge_index(edge_index, B, N):
    """Expand single-graph edge_index to a batched graph by offsetting node IDs."""
    E = edge_index.shape[1]
    ei_rep = edge_index.repeat(1, B)
    offsets = (torch.arange(B, device=edge_index.device) * N).repeat_interleave(E)
    return ei_rep + offsets.unsqueeze(0)  # [2, B*E]


class LightweightST(nn.Module):
    """
    Lightweight Spatio-Temporal Model (Student).
    Simple MLP + GCN architecture for efficiency.
    """
    def __init__(self,
                 num_nodes,
                 in_steps=12,
                 out_steps=12,
                 input_dim=1,
                 channels=32):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps

        self.input_proj = nn.Linear(in_steps, channels)
        self.gcn1 = GCNConv(channels, channels)
        self.act = nn.ReLU()
        self.output_proj = nn.Linear(channels, out_steps)

    def forward(self, x, edge_index):
        """
        Args:
            x: Input series [Batch, Num_Nodes, In_Steps]
            edge_index: [2, Num_Edges]
        """
        B, N, T = x.shape

        # [B, N, T] -> [B*N, T] -> [B*N, C]
        h = self.act(self.input_proj(x.view(B * N, T)))

        # Batched GCN: run the entire batch in one GPU kernel, no Python loop
        edge_index_batched = _make_batched_edge_index(edge_index, B, N)
        h = self.act(self.gcn1(h, edge_index_batched))  # [B*N, C]

        out = self.output_proj(h)           # [B*N, Out_Steps]
        return out.view(B, N, self.out_steps)
