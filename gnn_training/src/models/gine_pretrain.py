"""GIN with edge features from Hu et al. ICLR 2020.

"Strategies for Pre-training Graph Neural Networks"

Layer update rule:
  h_v^(k) = ReLU( MLP^(k)( sum_{u in N(v) U {v}} h_u^(k-1)
                           + sum_{e=(v,u): u in N(v) U {v}} h_e^(k-1) ) )

Key differences from PyG's GINEConv:
  - No ReLU inside the message (messages are raw sums)
  - No (1 + eps) * x self-loop weighting
  - Self-loops expected in the input graph (not added internally)
  - Node and edge features summed together, then MLP, then ReLU
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class HuGINEConv(MessagePassing):
    """Single GIN+E layer from Hu et al. 2020.

    message(u->v) = h_u + h_e
    agg_v = sum of messages over N(v) U {v}
    h_v = ReLU( MLP( agg_v ) )

    Self-loops must be present in edge_index (not added internally).
    """

    def __init__(self, in_channels, out_channels, edge_dim, hidden_channels=None):
        super().__init__(aggr='add')
        hidden = hidden_channels or out_channels

        # Edge projection: edge_dim -> in_channels so we can add to node features
        self.edge_proj = nn.Linear(edge_dim, in_channels)

        # 2-layer MLP applied after aggregation
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_channels),
        )

    def forward(self, x, edge_index, edge_attr, edge_weight=None,
                apply_relu=True):
        # Aggregate: sum of (h_u + h_e) over neighbors + self
        # Self-loops must already be in edge_index
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr,
                             edge_weight=edge_weight)

        # MLP, then ReLU (skipped on last layer for regression tasks)
        out = self.mlp(agg)
        if apply_relu:
            out = F.relu(out)
        return out

    def message(self, x_j, edge_attr, edge_weight=None):
        # x_j: source node features, edge_attr: edge features
        e_proj = self.edge_proj(edge_attr)
        msg = x_j + e_proj
        if edge_weight is not None:
            msg = msg * edge_weight.unsqueeze(-1)
        return msg


class PowerFlowGINEPretrain(nn.Module):
    """GIN+E model (Hu et al. 2020) for Power Flow prediction.

    Stacks HuGINEConv layers. ReLU applied after intermediate layers
    but not the last layer (regression output can be negative).
    """

    def __init__(self, input_dim, hidden_dim, output_dim, edge_dim, num_layers=3):
        super().__init__()
        self.num_layers = num_layers

        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            self.convs.append(
                HuGINEConv(in_dim, out_dim, edge_dim, hidden_channels=hidden_dim))

    def forward(self, x, edge_index, edge_attr, edge_weight=None):
        for i, conv in enumerate(self.convs):
            is_last = (i == self.num_layers - 1)
            x = conv(x, edge_index, edge_attr, edge_weight,
                     apply_relu=not is_last)
        return x
