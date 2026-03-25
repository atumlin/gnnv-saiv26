#!/usr/bin/env python3
"""Train GIN+E (Hu et al. ICLR 2020) for Power Flow prediction and export to .mat.

Architecture from "Strategies for Pre-training Graph Neural Networks":
  h_v^(k) = ReLU( MLP^(k)( sum_{u in N(v) U {v}} h_u^(k-1)
                           + sum_{e=(v,u)} h_e^(k-1) ) )
"""

import argparse
import os
import sys
import yaml
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import PowerFlowGINEPretrain
from src.data import PowerFlowDataset
from src.training.trainer import Trainer
from src.export import export_to_mat


def main():
    parser = argparse.ArgumentParser(description='Train GIN+E (Hu et al.) for Power Flow')
    parser.add_argument('--config', type=str, default='configs/gine_pretrain_pf_ieee24.yaml')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Root data directory containing grid folders')
    parser.add_argument('--output_dir', type=str, default='outputs')
    parser.add_argument('--task', type=str, default='pf', choices=['pf', 'opf'],
                        help='Task type: pf (power flow) or opf (optimal power flow)')
    parser.add_argument('--num_test_graphs', type=int, default=100,
                        help='Number of test graphs to export')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    args = parser.parse_args()

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    grid_name = cfg['data']['grid_name']
    model_cfg = cfg['model']
    train_cfg = cfg['training']
    model_type = 'gine_pretrain'

    # Load dataset
    dataset = PowerFlowDataset(args.data_dir, grid_name,
                                target_cols=cfg['data'].get('target_cols'),
                                task=args.task)
    norm_stats = dataset.normalize()
    train_data, val_data, test_data = dataset.split(seed=args.seed)

    # Create model
    model = PowerFlowGINEPretrain(
        input_dim=dataset.input_dim,
        hidden_dim=model_cfg['hidden_dim'],
        output_dim=dataset.output_dim,
        edge_dim=dataset.edge_dim,
        num_layers=model_cfg['num_layers'],
    )

    print(f"\nModel ({model_type}): {model}")

    # Train
    trainer = Trainer(model, model_type,
                      lr=train_cfg['lr'],
                      weight_decay=train_cfg['weight_decay'],
                      batch_size=train_cfg['batch_size'])
    trainer.train(train_data, val_data,
                  num_epochs=train_cfg['num_epochs'],
                  print_every=train_cfg['print_every'])

    # Evaluate on test set
    test_loss = trainer.evaluate(test_data)
    print(f"\nTest loss: {test_loss:.6f}")

    # Export to .mat
    os.makedirs(args.output_dir, exist_ok=True)
    test_sample = test_data[0].to(trainer.device)

    num_export = min(args.num_test_graphs, len(test_data))
    extra = [test_data[i].to(trainer.device) for i in range(num_export)] if num_export > 1 else None

    task_tag = args.task
    output_path = os.path.join(args.output_dir, f'{model_type}_{task_tag}_{grid_name}.mat')
    export_to_mat(model, model_type, test_sample, output_path,
                  norm_stats=norm_stats, extra_test_data=extra)


if __name__ == '__main__':
    main()
