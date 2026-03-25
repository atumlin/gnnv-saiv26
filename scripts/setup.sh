#!/bin/bash
# setup.sh — Environment setup for GNNV SAIV26 artifact
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "  GNNV SAIV26 Artifact Setup"
echo "============================================"

# Check submodule
if [ ! -f "$ROOT_DIR/nnv/code/nnv/engine/nn/GNN.m" ]; then
    echo "NNV submodule not found. Initializing..."
    cd "$ROOT_DIR"
    git submodule update --init --recursive
else
    echo "[OK] NNV submodule present"
fi

# Check MATLAB
if command -v matlab &>/dev/null; then
    echo "[OK] MATLAB found: $(matlab -batch "disp(version)" 2>/dev/null | tail -1)"
else
    echo "[WARN] MATLAB not found in PATH. Required for verification experiments."
fi

# Check Python
if command -v python3 &>/dev/null; then
    echo "[OK] Python found: $(python3 --version)"
else
    echo "[WARN] Python not found. Required for training and figure generation."
fi

# Check conda
if command -v conda &>/dev/null; then
    echo "[OK] Conda found"
    if conda env list | grep -q "gnnv"; then
        echo "[OK] Conda env 'gnnv' exists"
    else
        echo "[INFO] Creating conda env 'gnnv'..."
        conda create -n gnnv python=3.10 -y
        conda activate gnnv
        pip install torch torch-geometric scipy numpy pyyaml matplotlib
        echo "[OK] Conda env 'gnnv' created"
    fi
else
    echo "[WARN] Conda not found. Install Miniconda for Python training."
fi

# Print MATLAB setup instructions
echo ""
echo "============================================"
echo "  MATLAB Setup"
echo "============================================"
echo "Add NNV to your MATLAB path by running:"
echo "  addpath(genpath('$ROOT_DIR/nnv/code/nnv/engine'));"
echo ""
echo "Or add to your startup.m file for persistence."
echo ""
echo "============================================"
echo "  Setup complete. See ARTIFACT.md for usage."
echo "============================================"
