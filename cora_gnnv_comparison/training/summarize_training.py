#!/usr/bin/env python3
"""Summarize multi-seed training results for ENZYMES, PROTEINS, IEEE24 CFA.

Reads eval_results.json from each seed directory and produces:
  - CSV with per-seed results
  - Summary table with mean +/- std
  - Identifies best seed per dataset

Usage:
    python summarize_training.py --model_dir training/models
    python summarize_training.py --model_dir training/models --output training_results.csv
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np


DATASETS = ['ENZYMES', 'PROTEINS', 'IEEE24_CFA']
SEEDS = [1, 2, 3, 4, 5]


def load_results(model_dir):
    """Load eval_results.json from all seed directories."""
    results = []
    for dataset in DATASETS:
        for seed in SEEDS:
            dir_name = f'{dataset}_relu_{seed}'
            eval_path = os.path.join(model_dir, dir_name, 'eval_results.json')
            if not os.path.isfile(eval_path):
                print(f'  WARNING: {eval_path} not found, skipping')
                continue
            with open(eval_path) as f:
                data = json.load(f)

            # Normalize field names (ENZYMES/PROTEINS use test_accuracy,
            # CFA uses test_accuracy too after our modification)
            acc = data.get('test_accuracy', data.get('final_test_acc', 0))
            loss = data.get('test_loss_mean', data.get('test_loss', 0))
            best_epoch = data.get('best_epoch', data.get('epochs', 0))

            results.append({
                'dataset': dataset,
                'seed': seed,
                'test_accuracy': acc,
                'test_loss': loss,
                'best_epoch': best_epoch,
            })
    return results


def write_csv(results, output_path):
    """Write per-seed CSV."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['dataset', 'seed', 'test_accuracy', 'test_loss', 'best_epoch'])
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f'Saved: {output_path}')


def print_summary(results):
    """Print mean +/- std summary and identify best seeds."""
    by_dataset = defaultdict(list)
    for r in results:
        by_dataset[r['dataset']].append(r)

    print(f'\n{"Dataset":<15} {"Seeds":>5} {"Mean Acc":>10} {"± Std":>8} {"Best Seed":>10} {"Best Acc":>10}')
    print('-' * 60)

    best_seeds = {}
    for dataset in DATASETS:
        entries = by_dataset.get(dataset, [])
        if not entries:
            print(f'{dataset:<15} {"0":>5} {"N/A":>10} {"N/A":>8} {"N/A":>10} {"N/A":>10}')
            continue

        accs = [e['test_accuracy'] for e in entries]
        mean_acc = np.mean(accs)
        std_acc = np.std(accs)
        best_entry = max(entries, key=lambda e: e['test_accuracy'])
        best_seeds[dataset] = best_entry['seed']

        print(f'{dataset:<15} {len(entries):>5} {mean_acc:>10.4f} {std_acc:>8.4f} '
              f'{best_entry["seed"]:>10} {best_entry["test_accuracy"]:>10.4f}')

    print()
    print('Best seeds for verification:')
    for dataset, seed in best_seeds.items():
        print(f'  {dataset}: seed {seed}')

    return best_seeds


def main():
    parser = argparse.ArgumentParser(description='Summarize multi-seed training results')
    parser.add_argument('--model_dir', type=str, default='training/models',
                        help='Directory containing seed model subdirectories')
    parser.add_argument('--output', type=str, default='training_results.csv',
                        help='Output CSV path')
    args = parser.parse_args()

    results = load_results(args.model_dir)
    if not results:
        print('No results found. Check --model_dir path.')
        sys.exit(1)

    print(f'Loaded {len(results)} results from {args.model_dir}')
    write_csv(results, args.output)
    print_summary(results)


if __name__ == '__main__':
    main()
