import torch
import numpy as np

def generate_synthetic_data(num_nodes=100, num_timesteps=1000):
    """
    Generates synthetic traffic data.
    X: [Time, Nodes, 1]
    Edge Index: Random graph
    """
    print(f"Generating synthetic data: {num_nodes} nodes, {num_timesteps} steps.")
    data = torch.randn(num_timesteps, num_nodes, 1)
    
    # Create random edge index
    # 20% sparsity
    num_edges = int(num_nodes * num_nodes * 0.2)
    sources = torch.randint(0, num_nodes, (num_edges,))
    targets = torch.randint(0, num_nodes, (num_edges,))
    edge_index = torch.stack([sources, targets], dim=0)
    edge_weight = torch.rand(num_edges)
    
    return data, edge_index, edge_weight, np.arange(num_timesteps)
