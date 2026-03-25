"""SAGEConv model for Power Flow prediction.

Standard SAGEConv layers from PyTorch Geometric with sum aggregation.
Matches NNV's SAGEConvLayer architecture for verification.

SAGEConv: Y = X @ W_node + A @ X @ W_edge + b
  - W_node (lin_r): self-node transformation
  - W_edge (lin_l): neighbor transformation after sum aggregation
  - Binary adjacency, no self-loops (self handled by W_node)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class PowerFlowSAGE(nn.Module):
    """SAGEConv model for node-level regression (Power Flow prediction).

    Architecture: SAGEConv -> ReLU -> ... -> SAGEConv -> ReLU
    Each layer: Y = W_node @ x_self + W_edge @ sum(x_neighbors) + b
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            self.convs.append(SAGEConv(in_dim, out_dim, aggr='add',
                                       root_weight=True, normalize=False))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = F.relu(x)
            if i < self.num_layers - 1 and self.dropout > 0:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x
