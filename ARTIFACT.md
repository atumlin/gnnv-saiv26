# Artifact Reproduction Guide

This guide describes how to reproduce all experimental results in the paper.

## Environment Setup

### 1. MATLAB

Add NNV to the MATLAB path:
```matlab
addpath(genpath('nnv/code/nnv/engine'));
```

### 2. Python (for training only)

```bash
conda create -n gnnv python=3.10
conda activate gnnv
pip install torch torch-geometric scipy numpy pyyaml
```

## Experiments

All experiments are run from the NNV examples directory:
```bash
cd nnv/code/nnv/examples/NN/GNN/SAIV26
```

### RQ1: Scalability (Node-Only Verification)

Verifies GINE models on PF and OPF tasks across IEEE-24, IEEE-39, and IEEE-118 under node perturbations.

```matlab
addpath(genpath('../../../../engine'));
run_hugine_full_experiments('mode', 'node_only');
```

**Expected output:** Results saved to `results/hugine_<timestamp>/hugine_results.csv`
**Expected runtime:** ~2 hours (serial)

### RQ2: Edge Perturbation Impact

Verifies PF models under joint node and edge perturbations.

```matlab
addpath(genpath('../../../../engine'));
run_hugine_full_experiments('task', 'pf', 'mode', 'node_edge');
```

**Expected output:** CSV with node-only vs node+edge comparison
**Expected runtime:** ~3 hours (serial)

### RQ3: CORA Comparison

Compares GNNV with CORA on ENZYMES, PROTEINS, and IEEE-24 CFA benchmarks.

```bash
cd ../../../../  # back to repo root
cd cora_gnnv_comparison
bash run_comparison_suite.sh
```

**Expected output:** Results in `results/<timestamp>/`, LaTeX tables in `tables/`
**Expected runtime:** ~8 hours (serial, includes training)

### Retraining Models (Optional)

To retrain all GNN models from scratch:

```bash
cd gnn_training
conda activate gnnv
bash train_all_seeds_v2.sh
```

**Expected output:** `.mat` files in `outputs/`, results in `multi_seed_results_v2.csv`
**Expected runtime:** ~1 hour

### Generating Figures

```bash
cd nnv/code/nnv/examples/NN/GNN/SAIV26
conda activate gnnv
python generate_hugine_figures.py results/hugine_<timestamp>/hugine_results.csv -o figures/
```

## Pre-computed Results

The repository includes pre-computed results from the paper:
- `nnv/code/nnv/examples/NN/GNN/SAIV26/results/hugine_260318-234658/` — RQ1 and RQ2 results
- `cora_gnnv_comparison/results/260319-*/` — RQ3 results

## Trained Models

Pre-trained models (best seed) are included as `.mat` files:
- PF/OPF GINE models: `SAIV26/PowerFlow/IEEE*/models/gine_pretrain_*.mat`
- CFA/ENZYMES/PROTEINS GCN models: `cora_gnnv_comparison/training/models/`
