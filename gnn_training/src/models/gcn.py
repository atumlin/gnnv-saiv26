"""GCN model for Power Flow prediction.

Standard GCNConv layers from PyTorch Geometric.
Matches NNV's GCNLayer architecture for verification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class PowerFlowGCN(nn.Module):
    """GCN model for node-level regression (Power Flow prediction).

    Architecture: GCNConv -> ReLU -> ... -> GCNConv -> ReLU
    Each layer: Y = A_norm @ X @ W + b
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            self.convs.append(GCNConv(in_dim, out_dim))

    def forward(self, x, edge_index, edge_weight=None):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight)
            x = F.relu(x)
            if i < self.num_layers - 1 and self.dropout > 0:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x
