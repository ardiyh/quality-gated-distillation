import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class SpatialAdapter(nn.Module):
    """
    Spatial Adapter using Graph Attention Networks (GAT).
    Takes node embeddings, applies one or more GATv2 layers to mix information
    across neighbors, and projects back to the original dimension.
    
    Supports returning attention weights from the last layer for attention transfer KD.
    """
    def __init__(self, input_dim, hidden_dim=64, heads=4, dropout=0.1, num_layers=1):
        super().__init__()
        self.heads = heads
        self.num_layers = num_layers
        
        # Build GAT layers
        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.projs = nn.ModuleList()
        
        for i in range(num_layers):
            # First layer: input_dim -> hidden_dim*heads
            # Subsequent layers: input_dim -> hidden_dim*heads (after projection back)
            gat = GATv2Conv(input_dim, hidden_dim, heads=heads,
                            concat=True, dropout=dropout)
            proj = nn.Linear(hidden_dim * heads, input_dim)
            norm = nn.LayerNorm(input_dim)
            
            self.gat_layers.append(gat)
            self.projs.append(proj)
            self.norms.append(norm)
        
        self.act = nn.GELU()

    def forward(self, x, edge_index, return_attention=False):
        """
        Args:
            x: Node features [Num_Nodes, Input_Dim]
            edge_index: Graph connectivity [2, Num_Edges]
            return_attention: If True, also returns GAT attention weights
                              from the LAST layer (for AT-KD).
        Returns:
            x_out: Spatially mixed features [Num_Nodes, Input_Dim]
            attn_weights: (optional) Tuple of (edge_index, alpha) from last GAT layer
                          alpha shape: [Num_Edges, heads]
        """
        attn_info = None
        
        for i in range(self.num_layers):
            is_last = (i == self.num_layers - 1)
            
            if return_attention and is_last:
                h, (attn_edge_index, alpha) = self.gat_layers[i](
                    x, edge_index, return_attention_weights=True
                )
                attn_info = (attn_edge_index, alpha)
            else:
                h = self.gat_layers[i](x, edge_index)
            
            h = self.act(h)
            h = self.projs[i](h)
            x = self.norms[i](h + x)  # Residual + LayerNorm
        
        if return_attention:
            return x, attn_info
        return x

