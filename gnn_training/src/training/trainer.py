"""Training loop for GNN models."""

import time
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader


class Trainer:
    """Generic trainer for GNN models."""

    def __init__(self, model, model_type, lr=0.01, weight_decay=5e-4,
                 batch_size=16, device=None):
        self.model = model
        self.model_type = model_type
        self.batch_size = batch_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay)

    def train_epoch(self, train_data):
        """Run one training epoch."""
        self.model.train()
        loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True)
        total_loss = 0
        num_batches = 0

        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            pred = self._forward(batch)
            loss = F.mse_loss(pred, batch.y)

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def evaluate(self, data_list):
        """Evaluate model on dataset."""
        self.model.eval()
        loader = DataLoader(data_list, batch_size=self.batch_size)
        total_loss = 0
        num_batches = 0

        for batch in loader:
            batch = batch.to(self.device)
            pred = self._forward(batch)
            loss = F.mse_loss(pred, batch.y)
            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def train(self, train_data, val_data, num_epochs=200, print_every=20):
        """Full training loop."""
        best_val_loss = float('inf')
        best_state = None

        print(f"Training {self.model_type} on {self.device} for {num_epochs} epochs")
        t_start = time.time()

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(train_data)

            if epoch % print_every == 0 or epoch == 1:
                val_loss = self.evaluate(val_data)
                elapsed = time.time() - t_start
                print(f"  Epoch {epoch:4d} | Train: {train_loss:.6f} | "
                      f"Val: {val_loss:.6f} | Time: {elapsed:.1f}s")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone()
                                  for k, v in self.model.state_dict().items()}

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model = self.model.to(self.device)

        total_time = time.time() - t_start
        print(f"Training complete in {total_time:.1f}s. Best val loss: {best_val_loss:.6f}")
        return best_val_loss

    def _forward(self, batch):
        """Forward pass dispatching by model type."""
        if self.model_type == 'gcn':
            return self.model(batch.x, batch.edge_index,
                              getattr(batch, 'edge_weight', None))
        elif self.model_type == 'sage':
            return self.model(batch.x, batch.edge_index)
        else:
            return self.model(batch.x, batch.edge_index,
                              getattr(batch, 'edge_attr', None),
                              getattr(batch, 'edge_weight', None))
