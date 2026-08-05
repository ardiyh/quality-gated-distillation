import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from .student import _make_batched_edge_index


class AttentionST(nn.Module):
    """
    Spatio-Temporal Student Model with Self-Attention.

    Architecture:
        Linear Projection → GCN (Spatial) → Multi-Head Self-Attention (Node-level) → Output Projection

    The self-attention operates over the node dimension (N×N), making its attention
    maps directly comparable to the Teacher's GAT attention weights for
    attention transfer Knowledge Distillation.
    """
    def __init__(self,
                 num_nodes,
                 in_steps=12,
                 out_steps=12,
                 input_dim=1,
                 channels=32,
                 n_heads=4,
                 dropout=0.1):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.channels = channels
        self.n_heads = n_heads

        assert channels % n_heads == 0, f"channels ({channels}) must be divisible by n_heads ({n_heads})"
        self.head_dim = channels // n_heads

        # 1. Temporal Feature Extraction
        self.input_proj = nn.Linear(in_steps, channels)

        # 2. Spatial Mixing (GCN)
        self.gcn = GCNConv(channels, channels)

        # 3. Spatial Self-Attention (over node dimension)
        self.W_Q = nn.Linear(channels, channels)
        self.W_K = nn.Linear(channels, channels)
        self.W_V = nn.Linear(channels, channels)
        self.attn_out_proj = nn.Linear(channels, channels)
        self.attn_norm = nn.LayerNorm(channels)
        self.attn_dropout = nn.Dropout(dropout)

        # 4. Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
        )
        self.ffn_norm = nn.LayerNorm(channels)

        # 5. Output Projection
        self.output_proj = nn.Linear(channels, out_steps)

        self.act = nn.ReLU()

    def _compute_attention(self, h, return_weights=False):
        """
        Multi-head self-attention over the node dimension.

        Uses F.scaled_dot_product_attention (FlashAttention on A100) when weights
        are not needed, falls back to manual path when return_weights=True.

        Args:
            h: [B, N, C]
        Returns:
            attn_output: [B, N, C]
            attn_weights: [B, n_heads, N, N] or None
        """
        B, N, C = h.shape

        Q = self.W_Q(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_K(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.W_V(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        if return_weights:
            # Manual path — needed to capture attention maps for AT-KD
            scale = self.head_dim ** 0.5
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_output = torch.matmul(self.attn_dropout(attn_weights), V)
        else:
            # FlashAttention path — faster on A100, no weight materialisation
            attn_output = F.scaled_dot_product_attention(
                Q, K, V,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
            )
            attn_weights = None

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, C)
        attn_output = self.attn_out_proj(attn_output)
        return attn_output, attn_weights

    def forward(self, x, edge_index, return_attention=False):
        """
        Args:
            x: Input series [Batch, Num_Nodes, In_Steps]
            edge_index: [2, Num_Edges]
            return_attention: If True, also returns attention weights
        Returns:
            out: Predictions [Batch, Num_Nodes, Out_Steps]
            attn_weights: (optional) [Batch, n_heads, N, N]
        """
        B, N, T = x.shape

        # 1. Input Projection: [B*N, T] -> [B*N, C]
        h = self.act(self.input_proj(x.view(B * N, T)))

        # 2. Batched GCN — one kernel call for the entire batch
        edge_index_batched = _make_batched_edge_index(edge_index, B, N)
        h = self.act(self.gcn(h, edge_index_batched))  # [B*N, C]
        h = h.view(B, N, -1)                           # [B, N, C]

        # 3. Self-Attention over nodes (residual + LayerNorm)
        attn_output, attn_weights = self._compute_attention(h, return_weights=return_attention)
        h = self.attn_norm(h + attn_output)

        # 4. FFN (residual + LayerNorm)
        h = self.ffn_norm(h + self.ffn(h))

        # 5. Output Projection
        out = self.output_proj(h.view(B * N, -1)).view(B, N, self.out_steps)

        if return_attention:
            return out, attn_weights
        return out
