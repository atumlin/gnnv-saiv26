"""Weight converter: PyTorch -> NNV conventions.

Handles:
  - Weight transposition: PyTorch (F_out x F_in) -> NNV (F_in x F_out)
  - Index conversion: PyTorch 0-indexed -> MATLAB 1-indexed
  - GPU -> CPU transfer
"""

import numpy as np
import torch


def convert_weights(model, model_type):
    """Extract and convert model weights to NNV-compatible format.

    Args:
        model: PyTorch model (PowerFlowGCN, PowerFlowGINELinear, or PowerFlowGINEFull)
        model_type: 'gcn', 'gine_linear', or 'gine_conv'

    Returns:
        dict: NNV-compatible weight dictionary matching gnn2nnv.m expectations
    """
    model.eval()
    params = {}

    if model_type == 'gcn':
        params = _convert_gcn(model)
    elif model_type == 'gine_linear':
        params = _convert_gine_linear(model)
    elif model_type == 'gine_conv':
        params = _convert_gine_conv(model)
    elif model_type == 'gine_pretrain':
        params = _convert_gine_pretrain(model)
    elif model_type == 'sage':
        params = _convert_sage(model)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return params


def _to_numpy(tensor):
    """Convert tensor to numpy, handling GPU arrays."""
    return tensor.detach().cpu().numpy().astype(np.float64)


def _transpose_weight(weight):
    """Transpose weight: PyTorch (F_out x F_in) -> NNV (F_in x F_out)."""
    return _to_numpy(weight).T


def _convert_gcn(model):
    """Convert GCN weights.

    NNV expects:
        best_params.mult{i}.Weights  (F_in x F_out)
        best_params.mult{i}.Bias     (F_out x 1)
    """
    best_params = {}

    for i, conv in enumerate(model.convs):
        layer_key = f'mult{i + 1}'
        W = _transpose_weight(conv.lin.weight)
        b = _to_numpy(conv.bias).reshape(-1, 1) if conv.bias is not None else np.zeros((W.shape[1], 1))
        best_params[layer_key] = {'Weights': W, 'Bias': b}

    return {'best_params': best_params}


def _convert_gine_linear(model):
    """Convert simplified GINE weights.

    NNV expects:
        best_params.mult{i}.Weights  (F_in x F_out) - node projection
        best_params.mult{i}.Bias     (F_out x 1)
        best_params.edge{i}.Weights  (E_in x F_out) - edge projection
        best_params.edge{i}.Bias     (F_out x 1)
    """
    best_params = {}

    for i, conv in enumerate(model.convs):
        node_key = f'mult{i + 1}'
        edge_key = f'edge{i + 1}'

        # Node linear: W_node (F_in x F_out), bias=False
        W_node = _transpose_weight(conv.node_linear.weight)
        b_node = _to_numpy(conv.node_bias).reshape(-1, 1)
        best_params[node_key] = {'Weights': W_node, 'Bias': b_node}

        # Edge linear: W_edge (E_in x F_out)
        W_edge = _transpose_weight(conv.edge_linear.weight)
        b_edge = _to_numpy(conv.edge_linear.bias).reshape(-1, 1)
        best_params[edge_key] = {'Weights': W_edge, 'Bias': b_edge}

    return {'best_params': best_params}


def _convert_gine_conv(model):
    """Convert full GINE weights.

    NNV expects:
        best_params.conv{i}.mlp1.Weights       (F_in x hidden)
        best_params.conv{i}.mlp1.Bias           (hidden x 1)
        best_params.conv{i}.mlp2.Weights        (hidden x F_out)
        best_params.conv{i}.mlp2.Bias           (F_out x 1)
        best_params.conv{i}.edge_linear.Weights  (E_in x F_in)
        best_params.conv{i}.edge_linear.Bias     (F_in x 1)
        best_params.conv{i}.eps                  (scalar)
    """
    best_params = {}

    for i, conv in enumerate(model.convs):
        conv_key = f'conv{i + 1}'

        # GINEConv has: conv.nn (the MLP Sequential) and conv.lin (edge projection)
        mlp = conv.nn  # nn.Sequential(Linear, ReLU, Linear)
        linear1 = mlp[0]  # First Linear layer
        linear2 = mlp[2]  # Second Linear layer (after ReLU)

        W1 = _transpose_weight(linear1.weight)
        b1 = _to_numpy(linear1.bias).reshape(-1, 1)
        W2 = _transpose_weight(linear2.weight)
        b2 = _to_numpy(linear2.bias).reshape(-1, 1)

        # Edge projection: conv.lin projects edge_dim -> in_channels
        W_edge = _transpose_weight(conv.lin.weight)
        b_edge = _to_numpy(conv.lin.bias).reshape(-1, 1) if conv.lin.bias is not None else np.zeros((W_edge.shape[1], 1))

        # Epsilon
        eps = float(conv.eps.item()) if hasattr(conv.eps, 'item') else float(conv.eps)

        best_params[conv_key] = {
            'mlp1': {'Weights': W1, 'Bias': b1},
            'mlp2': {'Weights': W2, 'Bias': b2},
            'edge_linear': {'Weights': W_edge, 'Bias': b_edge},
            'eps': eps,
        }

    return {'best_params': best_params}


def _convert_sage(model):
    """Convert SAGEConv weights.

    NNV expects:
        best_params.sage{i}.NodeWeights  (F_in x F_out) - self-node projection
        best_params.sage{i}.EdgeWeights  (F_in x F_out) - neighbor projection
        best_params.sage{i}.Bias         (F_out x 1)
    """
    best_params = {}

    for i, conv in enumerate(model.convs):
        layer_key = f'sage{i + 1}'
        # lin_r = root/self linear (no bias), lin_l = neighbor linear (has bias)
        W_node = _transpose_weight(conv.lin_r.weight)  # F_in x F_out
        W_edge = _transpose_weight(conv.lin_l.weight)   # F_in x F_out
        b = _to_numpy(conv.lin_l.bias).reshape(-1, 1)   # F_out x 1
        best_params[layer_key] = {
            'NodeWeights': W_node,
            'EdgeWeights': W_edge,
            'Bias': b,
        }

    return {'best_params': best_params}


def _convert_gine_pretrain(model):
    """Convert Hu et al. GIN+E weights.

    NNV expects:
        best_params.conv{i}.mlp1.Weights        (F_in x hidden)
        best_params.conv{i}.mlp1.Bias            (hidden x 1)
        best_params.conv{i}.mlp2.Weights         (hidden x F_out)
        best_params.conv{i}.mlp2.Bias            (F_out x 1)
        best_params.conv{i}.edge_proj.Weights    (E_in x F_in)
        best_params.conv{i}.edge_proj.Bias       (F_in x 1)
    """
    best_params = {}

    for i, conv in enumerate(model.convs):
        conv_key = f'conv{i + 1}'

        # MLP: Sequential(Linear, ReLU, Linear)
        linear1 = conv.mlp[0]
        linear2 = conv.mlp[2]

        W1 = _transpose_weight(linear1.weight)
        b1 = _to_numpy(linear1.bias).reshape(-1, 1)
        W2 = _transpose_weight(linear2.weight)
        b2 = _to_numpy(linear2.bias).reshape(-1, 1)

        # Edge projection: edge_dim -> in_channels
        W_edge = _transpose_weight(conv.edge_proj.weight)
        b_edge = _to_numpy(conv.edge_proj.bias).reshape(-1, 1)

        best_params[conv_key] = {
            'mlp1': {'Weights': W1, 'Bias': b1},
            'mlp2': {'Weights': W2, 'Bias': b2},
            'edge_proj': {'Weights': W_edge, 'Bias': b_edge},
        }

    return {'best_params': best_params}


def convert_edge_index(edge_index):
    """Convert PyG edge_index to NNV format.

    PyTorch Geometric: 0-indexed, shape (2, m)
    NNV: 1-indexed, separate src and dst arrays of shape (m, 1)

    Args:
        edge_index: torch.Tensor of shape (2, m)

    Returns:
        src, dst: numpy arrays of shape (m, 1), 1-indexed
    """
    ei = _to_numpy(edge_index)
    src = (ei[0, :] + 1).reshape(-1, 1)  # 0-indexed -> 1-indexed
    dst = (ei[1, :] + 1).reshape(-1, 1)
    return src, dst
