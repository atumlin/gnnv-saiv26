#!/usr/bin/env python3
"""Generate LaTeX comparison tables from CORA vs GNNV results.

Reads summary.csv files from each dataset directory and produces:
  - Main comparison table (CORA vs approx-star vs relax-star 0.8)
  - Full ablation table (all relax factors)
  - Training results table (mean +/- std accuracy)

Usage:
    python generate_comparison_tables.py results/260318-120000/ -o results/260318-120000/tables
    python generate_comparison_tables.py results/260318-120000/ --training_csv training/training_results.csv
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np


DATASET_ORDER = ['ENZYMES', 'PROTEINS', 'IEEE24_CFA']
DATASET_LABELS = {
    'ENZYMES': 'ENZYMES',
    'PROTEINS': 'PROTEINS',
    'IEEE24_CFA': 'IEEE-24 CFA',
}


def load_summaries(results_dir):
    """Load summary.csv from each dataset subdirectory."""
    results = defaultdict(list)
    for ds in DATASET_ORDER:
        csv_path = os.path.join(results_dir, ds, 'summary.csv')
        if not os.path.isfile(csv_path):
            continue
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                row['dataset'] = ds
                row['Epsilon'] = float(row['Epsilon'])
                row['Verified'] = int(row['Verified'])
                row['Total'] = int(row['Total'])
                row['Pct_Verified'] = float(row['Pct_Verified'])
                row['Time_s'] = float(row['Time_s'])
                row['Time_Per_Graph'] = float(row['Time_Per_Graph'])
                results[ds].append(row)
    return results


def write_main_comparison_table(results, output_dir):
    """Write main CORA vs approx-star vs relax-star(0.8) table."""
    lines = []
    lines.append(r'\begin{table}[t]')
    lines.append(r'\centering')
    lines.append(r'\caption{Comparison of CORA (polyZonotope-based) and GNNV (star-set-based) for graph classification robustness verification. GNNV is evaluated with two reachability methods: approx-star (full LP per uncertain neuron) and relax-star with relaxation factor 0.8. Per-graph time (s/g) reported for fair comparison. Bold indicates the highest verification count per row.}')
    lines.append(r'\label{tab:cora_gnnv_comparison}')
    lines.append(r'\setlength{\tabcolsep}{6pt}')
    lines.append(r'\begin{tabular}{l l r r r r r r}')
    lines.append(r'\toprule')
    lines.append(r'& & \multicolumn{2}{c}{\textbf{CORA}} & \multicolumn{2}{c}{\textbf{Approx-star}} & \multicolumn{2}{c}{\textbf{Relax-star (0.8)}} \\')
    lines.append(r'\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}')
    lines.append(r'\textbf{Dataset} & $\epsilon$ & Verified & s/g & Verified & s/g & Verified & s/g \\')
    lines.append(r'\midrule')

    for di, ds in enumerate(DATASET_ORDER):
        if ds not in results:
            continue
        if di > 0:
            lines.append(r'\midrule')

        rows = results[ds]
        eps_vals = sorted(set(r['Epsilon'] for r in rows))
        label = DATASET_LABELS.get(ds, ds)
        n_eps = len(eps_vals)

        for ei, eps in enumerate(eps_vals):
            prefix = r'\multirow{' + str(n_eps) + '}{*}{' + label + '}' if ei == 0 else ''

            # Get results for each method
            cora = [r for r in rows if r['Epsilon'] == eps and r['Method'] == 'CORA']
            approx = [r for r in rows if r['Epsilon'] == eps and r['Method'] == 'GNNV_approx_star']
            relax08 = [r for r in rows if r['Epsilon'] == eps and 'relax_0.8' in r['Method']]

            def fmt_verified(r_list):
                if not r_list:
                    return '--', '--'
                r = r_list[0]
                return f'{r["Verified"]}/{r["Total"]}', f'{r["Time_Per_Graph"]:.2f}'

            cv, ct = fmt_verified(cora)
            av, at_ = fmt_verified(approx)
            rv, rt = fmt_verified(relax08)

            # Bold the highest verified count
            counts = []
            for r_list in [cora, approx, relax08]:
                if r_list:
                    counts.append(r_list[0]['Verified'])
                else:
                    counts.append(-1)
            max_v = max(counts)

            def bold_if_max(r_list, val_str):
                if r_list and r_list[0]['Verified'] == max_v and max_v > 0:
                    return r'\\textbf{' + val_str + '}'
                return val_str

            cv = bold_if_max(cora, cv)
            av = bold_if_max(approx, av)
            rv = bold_if_max(relax08, rv)

            lines.append(f'{prefix} & {eps:.3f} & {cv} & {ct} & {av} & {at_} & {rv} & {rt} \\\\')

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')

    path = os.path.join(output_dir, 'cora_gnnv_comparison_table.tex')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  Saved: {path}')


def write_ablation_table(results, output_dir):
    """Write full ablation table with all relax factors."""
    lines = []
    lines.append(r'\begin{table}[t]')
    lines.append(r'\centering')
    lines.append(r'\caption{Relax-star ablation study. Verified count and per-graph time (s/g) for different relaxation factors. Lower factor means more LP calls skipped.}')
    lines.append(r'\label{tab:relax_ablation}')
    lines.append(r'\setlength{\tabcolsep}{5pt}')
    lines.append(r'\begin{tabular}{l l r r r r r r r r}')
    lines.append(r'\toprule')
    lines.append(r'& & \multicolumn{2}{c}{\textbf{Approx-star}} & \multicolumn{2}{c}{\textbf{Relax (0.9)}} & \multicolumn{2}{c}{\textbf{Relax (0.8)}} & \multicolumn{2}{c}{\textbf{Relax (0.5)}} \\')
    lines.append(r'\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(lr){9-10}')
    lines.append(r'\textbf{Dataset} & $\epsilon$ & Ver. & s/g & Ver. & s/g & Ver. & s/g & Ver. & s/g \\')
    lines.append(r'\midrule')

    method_keys = ['GNNV_approx_star', 'GNNV_relax_0.9', 'GNNV_relax_0.8', 'GNNV_relax_0.5']

    for di, ds in enumerate(DATASET_ORDER):
        if ds not in results:
            continue
        if di > 0:
            lines.append(r'\midrule')

        rows = results[ds]
        eps_vals = sorted(set(r['Epsilon'] for r in rows))
        label = DATASET_LABELS.get(ds, ds)
        n_eps = len(eps_vals)

        for ei, eps in enumerate(eps_vals):
            prefix = r'\multirow{' + str(n_eps) + '}{*}{' + label + '}' if ei == 0 else ''
            parts = [prefix, f'{eps:.3f}']

            for mk in method_keys:
                m_rows = [r for r in rows if r['Epsilon'] == eps and r['Method'] == mk]
                if m_rows:
                    r = m_rows[0]
                    parts.append(f'{r["Verified"]}/{r["Total"]}')
                    parts.append(f'{r["Time_Per_Graph"]:.2f}')
                else:
                    parts.extend(['--', '--'])

            lines.append(' & '.join(parts) + r' \\')

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')

    path = os.path.join(output_dir, 'relax_ablation_table.tex')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  Saved: {path}')


def write_training_table(training_csv, output_dir):
    """Write training results table (mean +/- std accuracy)."""
    if not os.path.isfile(training_csv):
        print(f'  WARNING: {training_csv} not found, skipping training table')
        return

    by_dataset = defaultdict(list)
    with open(training_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_dataset[row['dataset']].append(float(row['test_accuracy']))

    lines = []
    lines.append(r'\begin{table}[t]')
    lines.append(r'\centering')
    lines.append(r'\caption{GCN graph classification training results across 5 seeds. All models use ReLU activation with global mean pooling.}')
    lines.append(r'\label{tab:training_results}')
    lines.append(r'\begin{tabular}{l c c c c}')
    lines.append(r'\toprule')
    lines.append(r'\textbf{Dataset} & \textbf{Seeds} & \textbf{Mean Acc.} & \textbf{Std} & \textbf{Best Acc.} \\')
    lines.append(r'\midrule')

    for ds in DATASET_ORDER:
        accs = by_dataset.get(ds, [])
        if not accs:
            continue
        label = DATASET_LABELS.get(ds, ds)
        mean_a = np.mean(accs)
        std_a = np.std(accs)
        best_a = max(accs)
        lines.append(f'{label} & {len(accs)} & {mean_a:.4f} & {std_a:.4f} & {best_a:.4f} \\\\')

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')

    path = os.path.join(output_dir, 'training_results_table.tex')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  Saved: {path}')


def main():
    parser = argparse.ArgumentParser(description='Generate CORA vs GNNV LaTeX tables')
    parser.add_argument('results_dir', help='Results directory with dataset subdirectories')
    parser.add_argument('-o', '--output', default=None, help='Output directory (default: results_dir/tables)')
    parser.add_argument('--training_csv', default=None, help='Path to training_results.csv')
    args = parser.parse_args()

    output_dir = args.output or os.path.join(args.results_dir, 'tables')
    os.makedirs(output_dir, exist_ok=True)

    results = load_summaries(args.results_dir)
    if not results:
        print(f'No summary.csv files found in {args.results_dir}')
        sys.exit(1)

    print(f'Loaded results for: {list(results.keys())}')

    write_main_comparison_table(results, output_dir)
    write_ablation_table(results, output_dir)

    if args.training_csv:
        write_training_table(args.training_csv, output_dir)

    print(f'\nAll tables saved to: {output_dir}')


if __name__ == '__main__':
    main()
