#!/usr/bin/env python3
"""Summarize multi-seed training results from CSV.

Reads the CSV produced by train_all_seeds_v2.sh and prints
mean ± std tables for test MSE across seeds.

Usage:
    python scripts/summarize_results.py --csv multi_seed_results_v2.csv
"""

import argparse
import csv
import sys
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description='Summarize multi-seed results')
    parser.add_argument('--csv', type=str, default='multi_seed_results_v2.csv',
                        help='Path to results CSV')
    parser.add_argument('--latex', action='store_true',
                        help='Output LaTeX table format')
    args = parser.parse_args()

    # Parse CSV
    results = defaultdict(list)  # (task, grid, model) -> [test_mse, ...]
    val_results = defaultdict(list)
    best_seeds = {}  # (task, grid, model) -> (best_mse, seed)

    try:
        with open(args.csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row['task'], row['grid'], row['model'])
                test_mse = row['test_mse']
                val_mse = row['val_mse']

                if test_mse == 'NA':
                    continue

                mse = float(test_mse)
                results[key].append(mse)

                if val_mse != 'NA':
                    val_results[key].append(float(val_mse))

                if key not in best_seeds or mse < best_seeds[key][0]:
                    best_seeds[key] = (mse, row['seed'])
    except FileNotFoundError:
        print(f"Error: CSV file not found: {args.csv}")
        sys.exit(1)

    if not results:
        print("No results found in CSV.")
        sys.exit(1)

    # Compute statistics
    stats = {}
    for key, mses in results.items():
        import numpy as np
        arr = np.array(mses)
        stats[key] = {
            'mean': arr.mean(),
            'std': arr.std(),
            'min': arr.min(),
            'max': arr.max(),
            'n': len(arr),
            'best_mse': best_seeds[key][0],
            'best_seed': best_seeds[key][1],
        }

    # Sort keys
    task_order = ['pf', 'opf']
    grid_order = ['ieee24', 'ieee39', 'ieee118']
    model_order = ['gcn', 'sage', 'gine_conv', 'gine_pretrain']

    sorted_keys = sorted(stats.keys(),
                         key=lambda k: (task_order.index(k[0]) if k[0] in task_order else 99,
                                        grid_order.index(k[1]) if k[1] in grid_order else 99,
                                        model_order.index(k[2]) if k[2] in model_order else 99))

    # Print table
    if args.latex:
        print_latex_table(sorted_keys, stats, task_order, grid_order, model_order)
    else:
        print_text_table(sorted_keys, stats)


def print_text_table(sorted_keys, stats):
    """Print formatted text table."""
    print(f"{'Task':<5} {'Grid':<8} {'Model':<15} {'Seeds':>5} {'Mean MSE':>12} {'± Std':>12} {'Best MSE':>12} {'Best Seed':>10}")
    print("-" * 85)

    prev_task = None
    prev_grid = None
    for key in sorted_keys:
        task, grid, model = key
        s = stats[key]

        if prev_task is not None and task != prev_task:
            print()
        if prev_grid is not None and grid != prev_grid and task == prev_task:
            print()

        print(f"{task:<5} {grid:<8} {model:<15} {s['n']:>5} {s['mean']:>12.6f} {s['std']:>12.6f} {s['best_mse']:>12.6f} {s['best_seed']:>10}")

        prev_task = task
        prev_grid = grid

    # Print per-task model ranking
    print()
    print("=== Model Rankings (by mean test MSE) ===")

    tasks = sorted(set(k[0] for k in sorted_keys))
    for task in tasks:
        print(f"\n--- {task.upper()} ---")
        task_keys = [k for k in sorted_keys if k[0] == task]

        # Group by model, average across grids
        model_avgs = defaultdict(list)
        for key in task_keys:
            model_avgs[key[2]].append(stats[key]['mean'])

        rankings = []
        for model, means in model_avgs.items():
            import numpy as np
            rankings.append((model, np.mean(means)))

        rankings.sort(key=lambda x: x[1])
        for rank, (model, avg) in enumerate(rankings, 1):
            print(f"  {rank}. {model:<15} avg MSE = {avg:.6f}")


def print_latex_table(sorted_keys, stats, task_order, grid_order, model_order):
    """Print LaTeX table format."""
    models = [m for m in model_order if any(k[2] == m for k in sorted_keys)]

    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Test MSE (mean $\\pm$ std) across 5 seeds.}")
    print("\\label{tab:results}")
    col_spec = "ll" + "c" * len(models)
    print(f"\\begin{{tabular}}{{{col_spec}}}")
    print("\\toprule")

    header = "Task & Grid & " + " & ".join(m.replace("_", "\\_") for m in models) + " \\\\"
    print(header)
    print("\\midrule")

    for task in task_order:
        for gi, grid in enumerate(grid_order):
            cells = []
            for model in models:
                key = (task, grid, model)
                if key in stats:
                    s = stats[key]
                    cells.append(f"${s['mean']:.4f} \\pm {s['std']:.4f}$")
                else:
                    cells.append("--")
            task_label = task.upper() if gi == 0 else ""
            print(f"{task_label} & {grid} & " + " & ".join(cells) + " \\\\")
        print("\\midrule")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


if __name__ == '__main__':
    main()
