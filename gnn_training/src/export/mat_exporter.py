"""Export trained GNN models to NNV-compatible .mat files.

Produces .mat files that can be imported by gnn2nnv.m.
"""

import numpy as np
import scipy.io
import torch

from .weight_converter import convert_weights, convert_edge_index


def export_to_mat(model, model_type, data, output_path,
                  norm_stats=None, A_norm=None, A_adj=None,
                  extra_test_data=None):
    """Export a trained GNN model to .mat format for NNV import.

    Args:
        model: Trained PyTorch model
        model_type: 'gcn', 'gine_linear', 'gine_conv', or 'sage'
        data: PyG Data object (single graph with test features)
        output_path: Path to save .mat file
        norm_stats: Optional dict with normalization parameters
        A_norm: Normalized adjacency matrix (required for GCN)
        A_adj: Binary adjacency matrix (required for SAGEConv)
        extra_test_data: Optional list of PyG Data objects for multi-graph export
    """
    model.eval()
    mat_dict = {}

    # Model type tag
    mat_dict['model_type'] = model_type

    # Convert weights
    weight_dict = convert_weights(model, model_type)
    mat_dict['best_params'] = weight_dict['best_params']

    # Test data as MATLAB cell arrays
    if extra_test_data is not None and len(extra_test_data) > 1:
        # Multi-graph export: (N, 1) cell array
        mat_dict['X_test_g'] = _to_multi_cell(
            [d.x.detach().cpu().numpy().astype(np.float64) for d in extra_test_data])
        if hasattr(extra_test_data[0], 'y') and extra_test_data[0].y is not None:
            mat_dict['Y_test_g'] = _to_multi_cell(
                [d.y.detach().cpu().numpy().astype(np.float64) for d in extra_test_data])
        # Python predictions for all test graphs
        preds = []
        with torch.no_grad():
            for d in extra_test_data:
                preds.append(_predict(model, model_type, d).cpu().numpy().astype(np.float64))
        mat_dict['python_predictions'] = _to_multi_cell(preds)
        print(f"  Exporting {len(extra_test_data)} test graphs")
    else:
        # Single-graph export (backward compatible): (1, 1) cell
        X_test = data.x.detach().cpu().numpy().astype(np.float64)
        mat_dict['X_test_g'] = _to_cell(X_test)
        if hasattr(data, 'y') and data.y is not None:
            Y_test = data.y.detach().cpu().numpy().astype(np.float64)
            mat_dict['Y_test_g'] = _to_cell(Y_test)
        with torch.no_grad():
            pred = _predict(model, model_type, data)
        mat_dict['python_predictions'] = pred.cpu().numpy().astype(np.float64)

    # Graph structure
    if model_type == 'gcn':
        if A_norm is None:
            raise ValueError("A_norm required for GCN export")
        mat_dict['ANorm_g'] = np.asarray(A_norm, dtype=np.float64)
    elif model_type == 'sage':
        if A_adj is None:
            raise ValueError("A_adj required for SAGEConv export")
        mat_dict['A_adj'] = np.asarray(A_adj, dtype=np.float64)
    else:
        # GINE models need edge structure
        src, dst = convert_edge_index(data.edge_index)
        mat_dict['src'] = src
        mat_dict['dst'] = dst

        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            mat_dict['E_edge'] = data.edge_attr.detach().cpu().numpy().astype(np.float64)

        if hasattr(data, 'edge_weight') and data.edge_weight is not None:
            mat_dict['a'] = data.edge_weight.detach().cpu().numpy().astype(np.float64).reshape(-1, 1)

    # Normalization stats
    if norm_stats:
        for key, val in norm_stats.items():
            mat_dict[key] = np.asarray(val, dtype=np.float64)

    # Save
    scipy.io.savemat(output_path, mat_dict)
    print(f"Exported {model_type} model to {output_path}")
    print(f"  Fields: {sorted(mat_dict.keys())}")


def _predict(model, model_type, data):
    """Run model forward pass on a single Data object."""
    if model_type in ('gcn', 'sage'):
        return model(data.x, data.edge_index,
                     *([getattr(data, 'edge_weight', None)] if model_type == 'gcn' else []))
    else:
        return model(data.x, data.edge_index,
                     getattr(data, 'edge_attr', None),
                     getattr(data, 'edge_weight', None))


def _to_cell(arr):
    """Wrap a numpy array as a MATLAB cell array {1x1} for scipy.io.savemat."""
    cell = np.empty((1, 1), dtype=object)
    cell[0, 0] = arr
    return cell


def _to_multi_cell(arrays):
    """Wrap a list of numpy arrays as a MATLAB cell array {Nx1} for scipy.io.savemat."""
    n = len(arrays)
    cell = np.empty((n, 1), dtype=object)
    for i, arr in enumerate(arrays):
        cell[i, 0] = arr
    return cell


def compute_gcn_A_norm(edge_index, num_nodes):
    """Compute normalized adjacency matching PyTorch Geometric's GCNConv.

    Uses PyG's gcn_norm which: adds self-loops, computes degree normalization.
    Returns dense (N x N) matrix for NNV's GCNLayer.

    Args:
        edge_index: torch.Tensor of shape (2, m) — 0-indexed
        num_nodes: Number of nodes

    Returns:
        numpy array of shape (N, N)
    """
    from torch_geometric.nn.conv.gcn_conv import gcn_norm
    from torch_geometric.utils import to_dense_adj

    # Apply same normalization as GCNConv (add_self_loops=True, improved=False)
    edge_index_norm, edge_weight_norm = gcn_norm(
        edge_index, num_nodes=num_nodes, add_self_loops=True)

    # to_dense_adj creates A[src, dst] = w, but message passing aggregates
    # as out[dst] += w * x[src], which is out = A^T @ x. NNV's GCNLayer
    # computes A_norm * X, so we need A^T.
    A_sparse = to_dense_adj(
        edge_index_norm, edge_attr=edge_weight_norm,
        max_num_nodes=num_nodes)[0].numpy().astype(np.float64)
    return A_sparse.T


def compute_sage_A_adj(edge_index, num_nodes):
    """Compute binary adjacency matrix for SAGEConv (no self-loops, no normalization).

    SAGEConv uses separate W_node for self-connections, so adjacency should NOT
    include self-loops. No degree normalization (sum aggregation).

    Args:
        edge_index: torch.Tensor of shape (2, m) — 0-indexed
        num_nodes: Number of nodes

    Returns:
        numpy array of shape (N, N) — binary adjacency
    """
    from torch_geometric.utils import to_dense_adj

    # to_dense_adj creates A[src, dst] = 1, but PyG message passing aggregates
    # as out[dst] += x[src], which is out = A^T @ x. NNV's SAGEConvLayer
    # computes A * X, so we need A^T.
    A = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].numpy().astype(np.float64)
    return A.T
