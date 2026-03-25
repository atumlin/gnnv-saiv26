#!/usr/bin/env bash
set -euo pipefail
# train_multi_seed.sh
# Train ENZYMES, PROTEINS, and IEEE24 CFA models on 5 seeds.
# Usage: bash train_multi_seed.sh

SEEDS=(1 2 3 4 5)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
COMPARISON_DIR="$(dirname "$SCRIPT_DIR")"
TRAIN_SCRIPT="$SCRIPT_DIR/../../cora_gnn_verification/experiments/train_relu_models.py"
CFA_SCRIPT="$SCRIPT_DIR/train_cfa_gcn.py"
CFA_DATA_DIR="/home/verivital/Anne/graph_verification/gnnv_model_training/dataset_cascades"
MODEL_DIR="$SCRIPT_DIR/models"
CONDA_ENV="at_ml"

mkdir -p "$MODEL_DIR"

echo "============================================"
echo "  Multi-Seed Training (5 seeds × 3 datasets)"
echo "  Seeds: ${SEEDS[*]}"
echo "  Output: $MODEL_DIR"
echo "  Started: $(date)"
echo "============================================"

# ── ENZYMES ──────────────────────────────────────────────────────────────
echo ""
echo "=== ENZYMES ==="
for s in "${SEEDS[@]}"; do
    OUT="$MODEL_DIR/ENZYMES_relu_${s}"
    if [ -f "$OUT/eval_results.json" ]; then
        echo "  Seed $s: already done, skipping"
        continue
    fi
    echo "  Seed $s: training..."
    conda run -n "$CONDA_ENV" python "$TRAIN_SCRIPT" \
        --dataset ENZYMES --act relu --seed "$s" --output_dir "$OUT" \
        2>&1 | tail -3
done

# ── PROTEINS ─────────────────────────────────────────────────────────────
echo ""
echo "=== PROTEINS ==="
for s in "${SEEDS[@]}"; do
    OUT="$MODEL_DIR/PROTEINS_relu_${s}"
    if [ -f "$OUT/eval_results.json" ]; then
        echo "  Seed $s: already done, skipping"
        continue
    fi
    echo "  Seed $s: training..."
    conda run -n "$CONDA_ENV" python "$TRAIN_SCRIPT" \
        --dataset PROTEINS --act relu --seed "$s" --output_dir "$OUT" \
        2>&1 | tail -3
done

# ── IEEE24 CFA ───────────────────────────────────────────────────────────
echo ""
echo "=== IEEE24 CFA ==="
for s in "${SEEDS[@]}"; do
    OUT="$MODEL_DIR/IEEE24_CFA_relu_${s}"
    if [ -f "$OUT/eval_results.json" ]; then
        echo "  Seed $s: already done, skipping"
        continue
    fi
    echo "  Seed $s: training..."
    conda run -n "$CONDA_ENV" python "$CFA_SCRIPT" \
        --data_dir "$CFA_DATA_DIR" --grid ieee24 --seed "$s" --results_dir "$OUT" \
        2>&1 | tail -3
done

echo ""
echo "=== Training Complete ==="
echo "Finished: $(date)"

# Summarize results
echo ""
echo "=== Generating Summary ==="
conda run -n "$CONDA_ENV" python "$SCRIPT_DIR/summarize_training.py" \
    --model_dir "$MODEL_DIR" --output "$SCRIPT_DIR/training_results.csv"
