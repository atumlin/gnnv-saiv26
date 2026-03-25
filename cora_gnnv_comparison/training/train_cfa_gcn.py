#!/usr/bin/env python3
"""
GCN Training for Cascading Failure Analysis with MATLAB-compatible export
Trains on graph-level binary classification (stable vs unstable)
Exports in same column format as the notebook for MATLAB compatibility
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import numpy as np
import scipy.io
import mat73
import json
import hashlib
import argparse
import time
from datetime import datetime
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
import os

class CascadingFailureDataset:
    """Dataset loader for PowerGraph cascading failure binary classification"""
    
    def __init__(self, data_dir, grid_name='ieee24', max_samples=None):
        self.data_dir = data_dir
        self.grid_name = grid_name
        self.grid_path = os.path.join(data_dir, grid_name, grid_name, 'raw')
        self.max_samples = max_samples
        
        # Load all data files
        self._load_data()
        
        # Create graph objects
        self.graphs = self._create_graphs()
        
    def _load_data(self):
        """Load cascading failure data files"""
        try:
            # Load edge information (using mat73 for v7.3 format)
            edge_index_data = mat73.loadmat(os.path.join(self.grid_path, 'blist.mat'))
            self.edge_index = torch.tensor(edge_index_data['bList'] - 1, dtype=torch.long).t().contiguous()
            
            # Load node features (using mat73)
            node_data = mat73.loadmat(os.path.join(self.grid_path, 'Bf.mat'))
            self.node_features = node_data['B_f_tot']  # Net active power, Net apparent power, Voltage magnitude
            
            # Load edge features (using mat73)
            edge_data = mat73.loadmat(os.path.join(self.grid_path, 'Ef.mat'))
            self.edge_features = edge_data['E_f_post']  # Active/reactive power flow, reactance, rating
            
            # Load binary labels (using mat73)
            labels_data = mat73.loadmat(os.path.join(self.grid_path, 'of_bi.mat'))
            self.labels = labels_data['output_features']  # Binary: stable=0, unstable=1
            
            print(f"Loaded {len(self.node_features)} samples from {self.grid_name}")
            print(f"Sample node features shape: {self.node_features[0][0].shape}")
            print(f"Sample edge features shape: {self.edge_features[0][0].shape}")
            print(f"Edge index shape: {self.edge_index.shape}")
            
            # Debug labels structure
            print(f"Labels type: {type(self.labels)}")
            print(f"Labels shape/length: {self.labels.shape if hasattr(self.labels, 'shape') else len(self.labels)}")
            print(f"First few labels: {self.labels[:3]}")
            print(f"Sample label type: {type(self.labels[0])}")
            print(f"Sample label shape/value: {self.labels[0].shape if hasattr(self.labels[0], 'shape') else self.labels[0]}")
            if hasattr(self.labels[0], '__len__') and len(self.labels[0]) > 0:
                print(f"First element of first label: {self.labels[0][0]}")
                print(f"Type of first element: {type(self.labels[0][0])}")
            
        except Exception as e:
            raise FileNotFoundError(f"Could not load cascading failure data from {self.grid_path}: {e}")
    
    def _create_graphs(self):
        """Convert data to PyTorch Geometric Data objects for graph classification"""
        graphs = []
        
        # Determine number of samples to use
        num_samples = len(self.node_features)
        if self.max_samples is not None:
            num_samples = min(num_samples, self.max_samples)
        
        print(f"Creating {num_samples} graph objects for cascading failure analysis...")
        
        for i in range(num_samples):
            # Node features: Net active power, Net apparent power, Voltage magnitude
            x = torch.tensor(self.node_features[i][0], dtype=torch.float).reshape(-1, 3)
            
            # Edge features: Active power flow, Reactive power flow, Line reactance, Line rating
            edge_attr_raw = torch.tensor(self.edge_features[i][0], dtype=torch.float)
            
            # Handle contingencies (lines with all zero features are failed/removed)
            cont = [j for j in range(len(edge_attr_raw)) if torch.all(edge_attr_raw[j] == 0)]
            
            # Remove failed lines from edge features and connectivity
            if cont:
                mask = torch.ones(len(edge_attr_raw), dtype=torch.bool)
                mask[cont] = False
                edge_attr = edge_attr_raw[mask].reshape(-1, 4)
                edge_index = self.edge_index.clone()
                # Note: In full implementation, would also remove corresponding edges from edge_index
            else:
                edge_attr = edge_attr_raw.reshape(-1, 4)
                edge_index = self.edge_index.clone()
            
            # Create bidirectional edges (undirected graph)
            edge_attr = torch.cat([edge_attr, edge_attr], dim=0)
            edge_index_flipped = torch.flip(edge_index, dims=[0])
            edge_index = torch.cat([edge_index, edge_index_flipped], dim=1)
            
            # Graph-level binary label - CORRECT VERSION based on debug output
            # Structure: self.labels[i] = [array(0.)] or [array(1.)]
            # So self.labels[i][0] gives the numpy array, then .item() extracts the scalar
            label_array = self.labels[i][0]  # Get the numpy array from the list
            label_scalar = label_array.item()  # Extract scalar from numpy array
            y = torch.tensor([int(label_scalar)], dtype=torch.long)  # 0=stable, 1=unstable
            
            # Create graph object
            graph = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=y,
                idx=i
            )
            
            graphs.append(graph)
        
        return graphs
    
    def get_data_splits(self, train_ratio=0.85, val_ratio=0.05, random_seed=42):
        """Split graphs into train/val/test sets with stratification"""
        labels = [g.y.item() for g in self.graphs]
        indices = list(range(len(self.graphs)))
        
        # First split: train vs temp (val+test)
        train_indices, temp_indices = train_test_split(
            indices, test_size=1-train_ratio, random_state=random_seed, 
            stratify=labels
        )
        
        # Second split: val vs test
        temp_labels = [labels[i] for i in temp_indices]
        val_size = val_ratio / (val_ratio + (1 - train_ratio - val_ratio))
        val_indices, test_indices = train_test_split(
            temp_indices, test_size=1-val_size, random_state=random_seed,
            stratify=temp_labels
        )
        
        return train_indices, val_indices, test_indices


class CascadingFailureGCN(nn.Module):
    """GCN model for graph-level binary classification"""
    
    def __init__(self, input_dim, hidden_dim=16, num_layers=2):
        super().__init__()
        
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        
        # GCN layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # Classification head
        self.classifier = nn.Linear(hidden_dim, 2)  # Binary classification
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x, edge_index, batch):
        """Forward pass"""
        
        # Apply GCN layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:  # Don't apply activation to last layer
                x = F.relu(x)
                x = self.dropout(x)
        
        # Global mean pooling to get graph-level representation
        x = global_mean_pool(x, batch)
        
        # Classification
        x = self.classifier(x)
        
        return x


def train_cascading_failure_model(data_dir, grid_name='ieee24', epochs=300, lr=0.01, results_dir=None, seed=42):
    """Train GCN for cascading failure analysis"""
    
    # Create results directory if specified
    if results_dir is not None:
        os.makedirs(results_dir, exist_ok=True)
        print(f"Results will be saved to: {results_dir}")
    
    # Start timing
    start_time = time.time()
    training_start = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    print(f"Training started at: {training_start}")
    print(f"Loading cascading failure data for {grid_name}...")
    
    # Load dataset
    dataset = CascadingFailureDataset(data_dir, grid_name, max_samples=20000)
    
    # Seed everything
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)

    # Get data splits
    train_indices, val_indices, test_indices = dataset.get_data_splits(random_seed=seed)
    
    # Create data loaders
    train_graphs = [dataset.graphs[i] for i in train_indices]
    val_graphs = [dataset.graphs[i] for i in val_indices]
    test_graphs = [dataset.graphs[i] for i in test_indices]
    
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)
    
    print(f"Data splits - Train: {len(train_graphs)}, Val: {len(val_graphs)}, Test: {len(test_graphs)}")
    
    # Check class distribution
    train_labels = [g.y.item() for g in train_graphs]
    val_labels = [g.y.item() for g in val_graphs]
    test_labels_only = [g.y.item() for g in test_graphs]
    
    print(f"Training set class distribution: {np.bincount(train_labels)}")
    print(f"Validation set class distribution: {np.bincount(val_labels)}")
    print(f"Test set class distribution: {np.bincount(test_labels_only)}")
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sample_graph = dataset.graphs[0]
    input_dim = sample_graph.x.shape[1]
    
    model = CascadingFailureGCN(
        input_dim=input_dim,
        hidden_dim=32,
        num_layers=3
    ).to(device)
    
    print(f"Training on {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    
    # Training loop with detailed tracking
    best_val_acc = 0
    training_log = []
    epoch_times = []
    
    print(f"\nStarting training for {epochs} epochs...")
    training_loop_start = time.time()
    
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        
        # Training
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = F.cross_entropy(out, batch.y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        avg_loss = total_loss / len(train_loader)
        
        # Validation
        if epoch % 20 == 0:
            model.eval()
            val_preds, val_labels = [], []
            
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    out = model(batch.x, batch.edge_index, batch.batch)
                    val_preds.extend(out.argmax(1).cpu().tolist())
                    val_labels.extend(batch.y.cpu().tolist())
            
            val_acc = np.mean(np.array(val_preds) == np.array(val_labels))
            val_balanced_acc = balanced_accuracy_score(val_labels, val_preds)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            log_entry = {
                'epoch': epoch,
                'train_loss': avg_loss,
                'val_acc': val_acc,
                'val_balanced_acc': val_balanced_acc,
                'epoch_time': epoch_time,
                'cumulative_time': time.time() - training_loop_start
            }
            training_log.append(log_entry)
            
            print(f"Epoch {epoch:03d} | loss {avg_loss:.3f} | "
                  f"val-acc {val_acc:.3f} | val-balanced-acc {val_balanced_acc:.3f} | "
                  f"time {epoch_time:.1f}s")
        
        # # Print progress every 50 epochs (without validation)
        # elif epoch % 50 == 0:
        #     print(f"Epoch {epoch:03d} | loss {avg_loss:.3f} | time {epoch_time:.1f}s")
    
    training_time = time.time() - start_time
    training_end = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    print(f"\nTraining completed at: {training_end}")
    # print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.1f} minutes)")
    # print(f"Average time per epoch: {np.mean(epoch_times):.2f} seconds")
    
    # Final test evaluation
    model.eval()
    test_logits, test_preds, test_labels = [], [], []
    test_input_features = []  # Store input features for each graph
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            
            test_logits.extend(out.cpu().tolist())
            test_preds.extend(out.argmax(1).cpu().tolist())
            test_labels.extend(batch.y.cpu().tolist())
            
            # Extract input features for each graph in the batch
            batch_input_features = []
            for i in range(batch.num_graphs):
                # Get nodes belonging to graph i
                graph_mask = batch.batch == i
                graph_node_features = batch.x[graph_mask].cpu().tolist()
                batch_input_features.append(graph_node_features)
            
            test_input_features.extend(batch_input_features)
    
    test_acc = np.mean(np.array(test_preds) == np.array(test_labels))
    test_balanced_acc = balanced_accuracy_score(test_labels, test_preds)
    
    # print(f'\nFinal Results:')
    print(f'Test Accuracy: {test_acc:.3f}')
    print(f'Test Balanced Accuracy: {test_balanced_acc:.3f}')
    
    # Prepare training summary
    training_summary = {
        'grid_name': grid_name,
        'training_start': training_start,
        'training_end': training_end,
        'total_training_time_seconds': training_time,
        'total_training_time_minutes': training_time / 60,
        'avg_time_per_epoch': np.mean(epoch_times),
        'epochs': epochs,
        'learning_rate': lr,
        'device': str(device),
        'model_parameters': sum(p.numel() for p in model.parameters()),
        'dataset_info': {
            'train_samples': len(train_graphs),
            'val_samples': len(val_graphs),
            'test_samples': len(test_graphs),
            'train_class_dist': np.bincount(train_labels).tolist(),
            'val_class_dist': np.bincount(val_labels).tolist(),
            'test_class_dist': np.bincount(test_labels_only).tolist()
        },
        'best_val_acc': best_val_acc,
        'final_test_acc': test_acc,
        'final_test_balanced_acc': test_balanced_acc,
        'training_log': training_log
    }
    
    # Export results
    export_for_matlab(test_logits, test_preds, test_labels, test_input_features,
                      model, grid_name, training_summary, results_dir)

    # Save eval_results.json for multi-seed summary compatibility
    eval_results = {
        'test_accuracy': test_acc,
        'test_balanced_accuracy': test_balanced_acc,
        'best_val_acc': best_val_acc,
        'seed': seed,
        'epochs': epochs,
        'learning_rate': lr,
    }
    eval_path = os.path.join(results_dir, 'eval_results.json') if results_dir else 'eval_results.json'
    with open(eval_path, 'w') as f:
        json.dump(eval_results, f, indent=2)

    return model, test_acc, test_balanced_acc


def export_for_matlab(logits, predictions, true_labels, input_features, model, grid_name, training_summary, results_dir=None):
    """Export results in MATLAB-compatible column format like the notebook"""
    
    # Determine output directory
    if results_dir is not None:
        data_export_path = os.path.join(results_dir, f"{grid_name}_cascading_data_export.json")
        model_export_path = os.path.join(results_dir, f"{grid_name}_cascading_model_export.json")
        summary_filename = os.path.join(results_dir, f"{grid_name}_training_summary.txt")
    else:
        data_export_path = f"{grid_name}_cascading_data_export.json"
        model_export_path = f"{grid_name}_cascading_model_export.json"
        summary_filename = f"{grid_name}_training_summary.txt"
    
    # Convert logits to proper format
    logits_tensor = torch.tensor(logits)
    log_probs = F.log_softmax(logits_tensor, dim=1)
    
    # Calculate per-sample loss
    losses = (-log_probs.gather(1, torch.tensor(true_labels).unsqueeze(1)).squeeze()).tolist()
    
    N, CLS = logits_tensor.shape
    # print(f"logits tensor shape = {logits_tensor.shape}")
    
    # Build COLUMN-oriented table (7×1 cells like the notebook)
    # Now including actual input features from each graph
    col_input = input_features  # List of lists: each graph's node features
    col_output = logits_tensor.T.tolist()  # (CLS × N_graphs) **NON-zero**
    col_output_label = predictions  # length N_graphs
    col_target_label = true_labels  # length N_graphs (0-based)
    col_loss = losses  # length N_graphs
    col_edge_index = []  # Could include representative edge structure
    col_edge_weight = []  # Could include edge weights
    
    headers = ["input", "output", "output_label", 
               "target_label", "loss", "edge_index", "edge_weight"]
    columns = [col_input, col_output, col_output_label,
               col_target_label, col_loss, col_edge_index, col_edge_weight]
    
    # Export data
    with open(data_export_path, "w") as f:
        json.dump([headers, columns], f)
    
    # Model export with activations (matching notebook format)
    model_json = {
        "layers": [
            {
                "type": "gcn",
                "W": model.convs[0].lin.weight.cpu().tolist(),
                "b": model.convs[0].bias.cpu().tolist(),
                "act": "relu"
            },
            {
                "type": "gcn", 
                "W": model.convs[1].lin.weight.cpu().tolist(),
                "b": model.convs[1].bias.cpu().tolist(),
                "act": ""  # linear head → no activation
            },
            {
                "type": "linear",
                "W": model.classifier.weight.cpu().tolist(),
                "b": model.classifier.bias.cpu().tolist(),
                "act": ""
            }
        ]
    }
    
    with open(model_export_path, "w") as f:
        json.dump(model_json, f)
    
    # Export comprehensive training summary as text file
    with open(summary_filename, "w") as f:
        f.write("=" * 80 + "\n")
        f.write(f"CASCADING FAILURE GCN TRAINING SUMMARY - {grid_name.upper()}\n")
        f.write("=" * 80 + "\n\n")
        
        # Training configuration
        f.write("TRAINING CONFIGURATION:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Grid Name: {training_summary['grid_name']}\n")
        f.write(f"Training Started: {training_summary['training_start']}\n")
        f.write(f"Training Ended: {training_summary['training_end']}\n")
        f.write(f"Total Training Time: {training_summary['total_training_time_seconds']:.2f} seconds ({training_summary['total_training_time_minutes']:.1f} minutes)\n")
        f.write(f"Average Time per Epoch: {training_summary['avg_time_per_epoch']:.2f} seconds\n")
        f.write(f"Number of Epochs: {training_summary['epochs']}\n")
        f.write(f"Learning Rate: {training_summary['learning_rate']}\n")
        f.write(f"Device Used: {training_summary['device']}\n")
        f.write(f"Model Parameters: {training_summary['model_parameters']}\n\n")
        
        # Dataset information
        f.write("DATASET INFORMATION:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Training Samples: {training_summary['dataset_info']['train_samples']}\n")
        f.write(f"Validation Samples: {training_summary['dataset_info']['val_samples']}\n")
        f.write(f"Test Samples: {training_summary['dataset_info']['test_samples']}\n")
        f.write(f"Training Class Distribution: {training_summary['dataset_info']['train_class_dist']} (stable vs unstable)\n")
        f.write(f"Validation Class Distribution: {training_summary['dataset_info']['val_class_dist']} (stable vs unstable)\n")
        f.write(f"Test Class Distribution: {training_summary['dataset_info']['test_class_dist']} (stable vs unstable)\n\n")
        
        # Final results
        f.write("FINAL RESULTS:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Best Validation Accuracy: {training_summary['best_val_acc']:.4f}\n")
        f.write(f"Final Test Accuracy: {training_summary['final_test_acc']:.4f}\n")
        f.write(f"Final Test Balanced Accuracy: {training_summary['final_test_balanced_acc']:.4f}\n\n")
        
        # Training progress log
        f.write("TRAINING PROGRESS LOG:\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'Epoch':<8} {'Train Loss':<12} {'Val Acc':<10} {'Val Bal Acc':<12} {'Epoch Time':<12} {'Cumulative':<12}\n")
        f.write("-" * 70 + "\n")
        
        for log_entry in training_summary['training_log']:
            f.write(f"{log_entry['epoch']:<8} {log_entry['train_loss']:<12.4f} "
                   f"{log_entry['val_acc']:<10.4f} {log_entry['val_balanced_acc']:<12.4f} "
                   f"{log_entry['epoch_time']:<12.1f} {log_entry['cumulative_time']:<12.1f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Files exported:\n")
        f.write(f"- {os.path.basename(data_export_path)} (data and predictions)\n")
        f.write(f"- {os.path.basename(model_export_path)} (model weights)\n")
        f.write(f"- {os.path.basename(summary_filename)} (this training summary)\n")
        if results_dir:
            f.write(f"All files saved to: {results_dir}\n")
        f.write("=" * 80 + "\n")
    
    # Print short hashes for verification
    def sha12(path):
        return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:12]
    
    print("\nWritten:")
    print(f"  {os.path.basename(data_export_path):<35} • hash {sha12(data_export_path)}")
    print(f"  {os.path.basename(model_export_path):<35} • hash {sha12(model_export_path)}")
    print(f"  {os.path.basename(summary_filename):<35} • hash {sha12(summary_filename)}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train GCN for Cascading Failure Analysis')
    
    parser.add_argument('--data_dir', type=str, default='PowerSystemData',
                        help='Directory containing PowerGraph data')
    parser.add_argument('--grid', type=str, default='ieee24',
                        choices=['ieee24', 'ieee39', 'ieee118', 'uk'],
                        help='Power grid to use')
    parser.add_argument('--epochs', type=int, default=300,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='Directory to save results (default: current directory)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    # Train the model
    model, test_acc, balanced_acc = train_cascading_failure_model(
        data_dir=args.data_dir,
        grid_name=args.grid,
        epochs=args.epochs,
        lr=args.lr,
        results_dir=args.results_dir,
        seed=args.seed
    )