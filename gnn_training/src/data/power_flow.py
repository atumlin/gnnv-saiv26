"""Power Flow dataset loader for IEEE bus systems.

Loads power flow data from .mat files and creates PyG Data objects.
References the format from existing GNNV training code.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
import scipy.io

try:
    import mat73
    HAS_MAT73 = True
except ImportError:
    HAS_MAT73 = False


class PowerFlowDataset:
    """Load power flow data for GNN training.

    Expects data directory structure:
        data_dir/grid_name/grid_name/raw/
            edge_index.mat  - Edge connectivity (1-indexed)
            edge_attr.mat   - Edge features
            X.mat           - Node features (Xpf)
            Y_polar.mat     - Node targets (Y_polarpf)
    """

    def __init__(self, data_dir, grid_name, target_cols=None, task='pf'):
        """
        Args:
            data_dir: Root data directory
            grid_name: Grid identifier (e.g., 'ieee24')
            target_cols: Which output columns to use (default: all)
            task: 'pf' for power flow or 'opf' for optimal power flow
        """
        self.data_dir = data_dir
        self.grid_name = grid_name
        self.target_cols = target_cols
        self.task = task

        # Resolve data directory: try multiple layouts
        self.raw_dir = self._find_data_dir()

        self._load_data()

    def _find_data_dir(self):
        """Find data directory, trying multiple layout conventions."""
        candidates = [
            # Layout: data_dir/grid_name/grid_name/raw/
            os.path.join(self.data_dir, self.grid_name, self.grid_name, 'raw'),
            # Layout: data_dir/grid_name/raw/
            os.path.join(self.data_dir, self.grid_name, 'raw'),
            # Layout: data_dir/grid_name_data/ (graph_verification format)
            os.path.join(self.data_dir, f'{self.grid_name}_data'),
            # Layout: data_dir/grid_name_data_opf/ (OPF variant)
            os.path.join(self.data_dir, f'{self.grid_name}_data_opf'),
            # Layout: data_dir/grid_name/ (direct)
            os.path.join(self.data_dir, self.grid_name),
        ]

        for path in candidates:
            if os.path.isdir(path):
                # Check it contains expected data files
                suffix = '_opf' if self.task == 'opf' else ''
                x_file = f'X{suffix}.mat' if suffix else 'X.mat'
                alt_x_file = f'Xopf.mat' if self.task == 'opf' else None
                if os.path.isfile(os.path.join(path, x_file)):
                    return path
                if alt_x_file and os.path.isfile(os.path.join(path, alt_x_file)):
                    return path

        raise FileNotFoundError(
            f"Could not find data for {self.grid_name} (task={self.task}) "
            f"in {self.data_dir}. Tried: {candidates}"
        )

    def _load_mat(self, filename):
        """Load .mat file, trying scipy first, then mat73 for v7.3."""
        path = os.path.join(self.raw_dir, filename)
        try:
            return scipy.io.loadmat(path)
        except NotImplementedError:
            if HAS_MAT73:
                return mat73.loadmat(path)
            raise ImportError(f"mat73 required for HDF5 .mat files: {path}")

    def _resolve_filename(self, base_name):
        """Resolve filename accounting for OPF suffix convention.

        OPF files use either 'X_opf.mat' or 'Xopf.mat' patterns.
        """
        # Try exact name first
        if os.path.isfile(os.path.join(self.raw_dir, base_name)):
            return base_name

        # For OPF task, try suffixed variants
        if self.task == 'opf':
            name, ext = os.path.splitext(base_name)
            # Try name_opf.ext (e.g., edge_index_opf.mat)
            suffixed = f'{name}_opf{ext}'
            if os.path.isfile(os.path.join(self.raw_dir, suffixed)):
                return suffixed
            # Try nameOpf.ext or nameopf.ext (e.g., Xopf.mat)
            joined = f'{name}opf{ext}'
            if os.path.isfile(os.path.join(self.raw_dir, joined)):
                return joined

        raise FileNotFoundError(
            f"Could not find {base_name} (task={self.task}) in {self.raw_dir}")

    def _load_data(self):
        """Load and process all data files."""
        # Edge index (1-indexed in MATLAB -> 0-indexed for PyG)
        ei_data = self._load_mat(self._resolve_filename('edge_index.mat'))
        key = [k for k in ei_data if not k.startswith('_')][0]
        edge_index_np = np.array(ei_data[key], dtype=np.int64)
        if edge_index_np.shape[0] == 2:
            self.edge_index = torch.tensor(edge_index_np - 1, dtype=torch.long)
        else:
            self.edge_index = torch.tensor(edge_index_np.T - 1, dtype=torch.long)

        # Edge attributes
        ea_data = self._load_mat(self._resolve_filename('edge_attr.mat'))
        key = [k for k in ea_data if not k.startswith('_')][0]
        edge_attr_np = np.array(ea_data[key], dtype=np.float32)
        self.edge_attr = F.normalize(torch.tensor(edge_attr_np, dtype=torch.float32), dim=0)

        # Node features
        x_data = self._load_mat(self._resolve_filename('X.mat'))
        key = [k for k in x_data if not k.startswith('_')][0]
        self.X_raw = np.array(x_data[key], dtype=np.float64)

        # Targets
        y_data = self._load_mat(self._resolve_filename('Y_polar.mat'))
        key = [k for k in y_data if not k.startswith('_')][0]
        self.Y_raw = np.array(y_data[key], dtype=np.float64)

        # Apply target column selection
        if self.target_cols is not None:
            self.Y_raw = self.Y_raw[..., self.target_cols]

        self.num_nodes = self.X_raw.shape[1] if self.X_raw.ndim == 3 else self.X_raw.shape[0]
        self.input_dim = self.X_raw.shape[-1]
        self.output_dim = self.Y_raw.shape[-1]
        self.edge_dim = self.edge_attr.shape[1]
        self.num_samples = self.X_raw.shape[0] if self.X_raw.ndim == 3 else 1

        print(f"PowerFlowDataset: {self.grid_name}")
        print(f"  Samples: {self.num_samples}, Nodes: {self.num_nodes}")
        print(f"  Input dim: {self.input_dim}, Output dim: {self.output_dim}")
        print(f"  Edge dim: {self.edge_dim}, Edges: {self.edge_index.shape[1]}")

    def normalize(self):
        """Apply max normalization and return stats."""
        if self.X_raw.ndim == 3:
            self.maxs_X = np.max(np.abs(self.X_raw), axis=(0, 1))
            self.maxs_Y = np.max(np.abs(self.Y_raw), axis=(0, 1))
        else:
            self.maxs_X = np.max(np.abs(self.X_raw), axis=0)
            self.maxs_Y = np.max(np.abs(self.Y_raw), axis=0)

        self.maxs_X[self.maxs_X == 0] = 1.0
        self.maxs_Y[self.maxs_Y == 0] = 1.0

        self.X_norm = self.X_raw / self.maxs_X
        self.Y_norm = self.Y_raw / self.maxs_Y

        return {'X_max': self.maxs_X, 'Y_max': self.maxs_Y}

    def get_pyg_data_list(self, normalized=True):
        """Create list of PyG Data objects."""
        X = self.X_norm if normalized and hasattr(self, 'X_norm') else self.X_raw
        Y = self.Y_norm if normalized and hasattr(self, 'Y_norm') else self.Y_raw

        data_list = []
        if X.ndim == 3:
            for i in range(X.shape[0]):
                data = Data(
                    x=torch.tensor(X[i], dtype=torch.float32),
                    y=torch.tensor(Y[i], dtype=torch.float32),
                    edge_index=self.edge_index,
                    edge_attr=self.edge_attr,
                )
                data_list.append(data)
        else:
            data = Data(
                x=torch.tensor(X, dtype=torch.float32),
                y=torch.tensor(Y, dtype=torch.float32),
                edge_index=self.edge_index,
                edge_attr=self.edge_attr,
            )
            data_list.append(data)

        return data_list

    def split(self, train_ratio=0.85, val_ratio=0.05, seed=42):
        """Split dataset into train/val/test."""
        from sklearn.model_selection import train_test_split

        data_list = self.get_pyg_data_list()
        n = len(data_list)
        indices = list(range(n))

        test_ratio = 1.0 - train_ratio - val_ratio
        train_idx, temp_idx = train_test_split(
            indices, test_size=(val_ratio + test_ratio), random_state=seed)
        val_size = val_ratio / (val_ratio + test_ratio)
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=(1 - val_size), random_state=seed)

        train = [data_list[i] for i in train_idx]
        val = [data_list[i] for i in val_idx]
        test = [data_list[i] for i in test_idx]

        print(f"  Split: {len(train)} train, {len(val)} val, {len(test)} test")
        return train, val, test
