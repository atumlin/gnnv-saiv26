#!/usr/bin/env python3
"""
Standalone training script for GCN graph classification models.
Trains on TUDataset (ENZYMES, PROTEINS) with configurable activation.

Produces model_export.json + data_export.json in CORA-compatible format.

Usage:
    python train_relu_models.py --dataset ENZYMES --act relu
    python train_relu_models.py --dataset PROTEINS --act relu
"""

import argparse
import json
import os
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GCNGraphClassifier(nn.Module):
    """GCN for graph classification matching the gnnverification MyGCN arch."""

    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_gcn_layers=3, num_lin_layers=1, act='relu'):
        super().__init__()
        self.act_name = act

        # Activation function
        if act == 'relu':
            self.act = F.relu
        elif act == 'tanh':
            self.act = torch.tanh
        elif act == 'sigmoid':
            self.act = torch.sigmoid
        else:
            raise ValueError(f"Unknown activation: {act}")

        # GCN layers
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_gcn_layers - 1):
            self.gcn_layers.append(GCNConv(hidden_channels, hidden_channels))

        # Linear layers
        self.lin_layers = nn.ModuleList()
        if num_lin_layers == 1:
            self.lin_layers.append(nn.Linear(hidden_channels, out_channels))
        else:
            for i in range(num_lin_layers - 1):
                self.lin_layers.append(nn.Linear(hidden_channels, hidden_channels))
            self.lin_layers.append(nn.Linear(hidden_channels, out_channels))

    def forward(self, x, edge_index, batch):
        # GCN layers with activation
        for conv in self.gcn_layers:
            x = self.act(conv(x, edge_index))

        # Linear layers: activation on all EXCEPT last (output) layer
        for i, lin in enumerate(self.lin_layers):
            if i < len(self.lin_layers) - 1:
                x = self.act(lin(x))
            else:
                x = lin(x)  # no activation on output layer

        # Global mean pooling
        x = global_mean_pool(x, batch)
        return x


# ---------------------------------------------------------------------------
# Normalization: per-feature min-max to [-1, 1]
# ---------------------------------------------------------------------------

def compute_norm_stats(dataset):
    """Compute per-feature min/max across all nodes in all graphs."""
    # Access internal storage directly (PyG copies on __getitem__)
    all_x = dataset._data.x
    feat_min = all_x.min(dim=0).values
    feat_max = all_x.max(dim=0).values
    return feat_min, feat_max


def normalize_dataset(dataset, feat_min, feat_max):
    """Normalize features to [-1, 1] per feature in-place."""
    denom = feat_max - feat_min
    denom[denom == 0] = 1.0  # avoid division by zero for constant features
    # Modify internal storage directly and clear cache
    dataset._data.x = 2.0 * (dataset._data.x - feat_min) / denom - 1.0
    dataset._data_list = [None] * len(dataset)  # clear cached copies


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total_loss = 0
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y, reduction='sum')
        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == data.y).sum().item()
    n = len(loader.dataset)
    return correct / n, total_loss / n


# ---------------------------------------------------------------------------
# JSON Export (CORA-compatible format)
# ---------------------------------------------------------------------------

def export_model_json(model, output_path):
    """Export model weights to CORA-compatible model_export.json."""
    layers = []

    # GCN layers
    for conv in model.gcn_layers:
        # GCNConv stores weight as (out_features, in_features) in conv.lin.weight
        W = conv.lin.weight.detach().cpu().numpy()  # (F_out, F_in)
        b = conv.bias.detach().cpu().numpy()         # (F_out,)
        layers.append({
            "act": model.act_name,
            "type": "gcn",
            "W": W.tolist(),
            "b": b.tolist(),
        })

    # Linear layers (last one has no activation)
    for i, lin in enumerate(model.lin_layers):
        W = lin.weight.detach().cpu().numpy()  # (F_out, F_in)
        b = lin.bias.detach().cpu().numpy()     # (F_out,)
        is_last = (i == len(model.lin_layers) - 1)
        layers.append({
            "act": "" if is_last else model.act_name,
            "type": "lin",
            "W": W.tolist(),
            "b": b.tolist(),
        })

    # Global mean pool (no parameters)
    layers.append({
        "act": "",
        "type": "global_mean_pool",
        "W": [],
        "b": [],
    })

    with open(output_path, 'w') as f:
        json.dump({"layers": layers}, f)
    print(f"  Saved model_export.json ({len(layers)} layers)")


@torch.no_grad()
def export_data_json(model, dataset, output_path, device):
    """Export test data + model outputs to CORA-compatible data_export.json.

    Format: first row is header, subsequent rows are data samples.
    """
    model.eval()
    header = ['input', 'output', 'output_label', 'target_label',
              'loss', 'edge_index', 'edge_weight']
    rows = [header]

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)  # (1, C)
        loss = F.cross_entropy(out, data.y).item()
        pred = out.argmax(dim=1).item()

        # input: (N, F) as nested list
        inp = data.x.cpu().numpy().tolist()
        # output: (1, C) as nested list
        output = out.cpu().numpy().tolist()
        # edge_index: (2, E) as nested list, 0-indexed
        ei = data.edge_index.cpu().numpy().tolist()

        rows.append([
            inp,                    # input: NxF
            output,                 # output: 1xC
            pred,                   # output_label: int
            data.y.item(),          # target_label: int
            loss,                   # loss: float
            ei,                     # edge_index: 2xE
            None,                   # edge_weight
        ])

    with open(output_path, 'w') as f:
        json.dump(rows, f)
    print(f"  Saved data_export.json ({len(rows) - 1} samples)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

CONFIGS = {
    'ENZYMES': {
        'hidden_channels': 64,
        'num_gcn_layers': 3,
        'num_lin_layers': 1,
        'batch_size': 256,
        'lr': 0.003,
        'weight_decay': 0.0,
        'epochs': 20000,
        'eval_freq': 100,
        'patience': 10,
    },
    'PROTEINS': {
        'hidden_channels': 32,
        'num_gcn_layers': 3,
        'num_lin_layers': 3,
        'batch_size': 512,
        'lr': 0.003,
        'weight_decay': 0.0,
        'epochs': 20000,
        'eval_freq': 100,
        'patience': 10,
    },
}


def main():
    parser = argparse.ArgumentParser(description='Train GCN for graph classification')
    parser.add_argument('--dataset', type=str, required=True, choices=['ENZYMES', 'PROTEINS'])
    parser.add_argument('--act', type=str, default='relu', choices=['relu', 'tanh', 'sigmoid'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden', type=int, default=None, help='Override hidden_channels')
    parser.add_argument('--gcn_layers', type=int, default=None, help='Override num_gcn_layers')
    parser.add_argument('--lin_layers', type=int, default=None, help='Override num_lin_layers')
    parser.add_argument('--lr', type=float, default=None, help='Override learning rate')
    parser.add_argument('--batch_size', type=int, default=None, help='Override batch_size')
    parser.add_argument('--epochs', type=int, default=None, help='Override max epochs')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory')
    parser.add_argument('--no_normalize', action='store_true', help='Skip feature normalization')
    args = parser.parse_args()

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Config
    cfg = CONFIGS[args.dataset].copy()
    if args.hidden is not None: cfg['hidden_channels'] = args.hidden
    if args.gcn_layers is not None: cfg['num_gcn_layers'] = args.gcn_layers
    if args.lin_layers is not None: cfg['num_lin_layers'] = args.lin_layers
    if args.lr is not None: cfg['lr'] = args.lr
    if args.batch_size is not None: cfg['batch_size'] = args.batch_size
    if args.epochs is not None: cfg['epochs'] = args.epochs

    # Output directory
    if args.output_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        args.output_dir = os.path.join(script_dir, 'models',
                                        f'{args.dataset}_{args.act}_{args.seed}')
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Dataset: {args.dataset}")
    print(f"Activation: {args.act}")
    print(f"Config: {cfg}")
    print(f"Output: {args.output_dir}")

    # Load dataset
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    dataset = TUDataset(root=data_dir, name=args.dataset, use_node_attr=True)

    # Normalization
    if not args.no_normalize:
        feat_min, feat_max = compute_norm_stats(dataset)
        normalize_dataset(dataset, feat_min, feat_max)
        print(f"Normalized features to [-1, 1]")
        # Save normalization stats for reproducibility
        np.savez(os.path.join(args.output_dir, 'norm_stats.npz'),
                 feat_min=feat_min.numpy(), feat_max=feat_max.numpy())

    # Train/test split (80/20, matching gnnverification default)
    n = len(dataset)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed))
    n_train = int(0.8 * n)
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]
    train_dataset = dataset[train_idx]
    test_dataset = dataset[test_idx]

    print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")

    # Model
    model = GCNGraphClassifier(
        in_channels=dataset.num_features,
        hidden_channels=cfg['hidden_channels'],
        out_channels=dataset.num_classes,
        num_gcn_layers=cfg['num_gcn_layers'],
        num_lin_layers=cfg['num_lin_layers'],
        act=args.act,
    ).to(device)

    print(f"Model: {model}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'],
                                  weight_decay=cfg['weight_decay'])

    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=cfg['batch_size'], shuffle=False)

    # Training loop with early stopping
    best_acc = 0.0
    best_model_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, cfg['epochs'] + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)

        if epoch % cfg['eval_freq'] == 0 or epoch == 1:
            test_acc, test_loss = evaluate(model, test_loader, device)
            print(f"Epoch {epoch:5d} | Train loss: {train_loss:.4f} | "
                  f"Test loss: {test_loss:.4f} | Test acc: {test_acc:.4f}")

            if test_acc > best_acc:
                best_acc = test_acc
                best_model_state = deepcopy(model.state_dict())
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= cfg['patience']:
                print(f"Early stopping at epoch {epoch}. "
                      f"Best epoch: {best_epoch}, best acc: {best_acc:.4f}")
                break

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    final_acc, final_loss = evaluate(model, test_loader, device)
    print(f"\nFinal test accuracy: {final_acc:.4f} (loss: {final_loss:.4f})")

    # Save checkpoint
    torch.save(model.state_dict(), os.path.join(args.output_dir, 'current_model.pt'))

    # Export
    export_model_json(model, os.path.join(args.output_dir, 'model_export.json'))
    export_data_json(model, test_dataset, os.path.join(args.output_dir, 'data_export.json'),
                     device)

    # Save eval results
    eval_results = {
        'test_loss_mean': final_loss,
        'test_accuracy': final_acc,
        'best_epoch': best_epoch,
        'activation': args.act,
        'seed': args.seed,
        'config': cfg,
    }
    with open(os.path.join(args.output_dir, 'eval_results.json'), 'w') as f:
        json.dump(eval_results, f, indent=2)

    print(f"\nDone! Output: {args.output_dir}")


if __name__ == '__main__':
    main()
