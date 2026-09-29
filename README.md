# GNNV: Graph Neural Network Verification with GraphStar Sets

Code artifact for the paper:

> **Reachability-Based Formal Verification of Graph Neural Networks with Node and Edge Features**
> Anne M. Tumlin, Ben Wooding, Zhenxuan Shao, Diego Manzanas Lopez, Tyler Derr, Taylor T. Johnson
> Vanderbilt University
> *AI Verification (SAIV 2026)*, Lecture Notes in Computer Science, vol. 16831, pp. 271–298. Springer, Cham.
> DOI: [10.1007/978-3-032-32357-6_13](https://doi.org/10.1007/978-3-032-32357-6_13)

## Overview

This repository contains the complete code for reproducing the experimental results in the paper. GNNV extends the [NNV](https://github.com/verivital/nnv) neural network verification framework with support for graph neural networks (GNNs), introducing *GraphStar sets* that capture uncertainty over both node and edge features for sound reachability analysis.

The framework supports:
- **GCN** and **GINE** (Hu et al., ICLR 2020) architectures
- Node-only and joint node-edge perturbations
- Subgraph verification for scalable per-node analysis
- Comparison with CORA (polynomial zonotope-based GNN verification)

## Quick Start

```bash
# Clone with submodule
git clone --recursive https://github.com/atumlin/gnnv-saiv26.git
cd gnnv-saiv26

# Setup
./scripts/setup.sh
```

See [ARTIFACT.md](ARTIFACT.md) for detailed reproduction instructions.

## Repository Structure

```
gnnv-saiv26/
├── nnv/                         # NNV verification framework (git submodule)
│   └── code/nnv/
│       ├── engine/              # Core verification engine
│       │   ├── nn/layers/       # GCN, GINE, HuGINEConvLayer
│       │   ├── set/             # Star, GraphStar
│       │   └── utils/           # gnn2nnv, subgraph utilities
│       ├── examples/NN/GNN/
│       │   └── SAIV26/          # Paper verification experiments
│       └── tests/               # Unit and soundness tests
├── gnn_training/                # Python GNN training pipeline
│   ├── src/                     # Models (GCN, SAGEConv, GINE), data, export
│   ├── scripts/                 # Training scripts
│   ├── configs/                 # YAML configurations
│   └── outputs/                 # Trained model .mat files
├── cora_gnnv_comparison/        # CORA vs GNNV comparison (RQ3)
│   ├── cora/                    # CORA evaluation functions
│   ├── gnnv/                    # GNNV evaluation functions
│   ├── training/                # GCN models for comparison
│   └── results/                 # Comparison results
├── cora_gnn_verification/       # CORA toolbox reference
├── scripts/
│   └── setup.sh                 # Environment setup
└── ARTIFACT.md                  # Reproduction guide
```

## Prerequisites

- MATLAB R2024a with Optimization Toolbox
- Python 3.10+ with PyTorch and PyTorch Geometric
- 64 GB RAM recommended for IEEE-118 experiments

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{tumlin2027gnnv,
  author    = {Tumlin, Anne M. and Wooding, Ben and Shao, Zhenxuan and Manzanas Lopez, Diego and Derr, Tyler and Johnson, Taylor T.},
  title     = {Reachability-Based Formal Verification of Graph Neural Networks with Node and Edge Features},
  booktitle = {AI Verification (SAIV 2026)},
  editor    = {Avni, Guy and Schilling, Christian},
  series    = {Lecture Notes in Computer Science},
  volume    = {16831},
  pages     = {271--298},
  publisher = {Springer, Cham},
  year      = {2027},
  doi       = {10.1007/978-3-032-32357-6_13}
}
```
