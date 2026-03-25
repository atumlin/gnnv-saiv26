#!/bin/bash
# Train all PF and OPF models with 5 seeds for mean±std MSE reporting.
# Architectures: GCN, SAGEConv, GINE Conv, GIN+E Hu (Hu et al. ICLR 2020)
# Seeds run in parallel (5 concurrent jobs per config) for ~5x speedup.
# Only exports the best model (lowest val loss) per architecture for verification.
#
# Usage:
#   bash train_all_seeds_v2.sh                    # Full run
#   nohup bash train_all_seeds_v2.sh > training_overnight.log 2>&1 &  # Overnight
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="/home/verivital/Anne/graph_verification/gnnv/data"
cd "$SCRIPT_DIR"

SEEDS="1 2 3 4 5"
GRIDS="ieee24 ieee39 ieee118"
TASKS="pf opf"
MODELS="gcn sage gine_conv gine_pretrain"
RESULTS_FILE="$SCRIPT_DIR/multi_seed_results_v2.csv"
SEED_LOG_DIR="$SCRIPT_DIR/seed_logs"
mkdir -p "$SEED_LOG_DIR"

# Count total runs
N_SEEDS=$(echo $SEEDS | wc -w)
N_GRIDS=$(echo $GRIDS | wc -w)
N_TASKS=$(echo $TASKS | wc -w)
N_MODELS=$(echo $MODELS | wc -w)
TOTAL=$((N_SEEDS * N_GRIDS * N_TASKS * N_MODELS))

echo "================================================================"
echo "  Multi-Seed Training: $N_MODELS models × $N_GRIDS grids × $N_TASKS tasks × $N_SEEDS seeds = $TOTAL runs"
echo "  Models: $MODELS"
echo "  Data: $DATA_DIR"
echo "  Results: $RESULTS_FILE"
echo "  Started: $(date)"
echo "================================================================"

# CSV header
echo "task,grid,model,seed,test_mse,val_mse" > "$RESULTS_FILE"

COMPLETED=0

for TASK in $TASKS; do
    for GRID in $GRIDS; do
        OUT_BASE="outputs/${GRID}_${TASK}"
        echo ""
        echo "================================================================"
        echo "  $TASK / $GRID"
        echo "================================================================"

        for MODEL_TYPE in $MODELS; do
            echo ""
            echo "--- $MODEL_TYPE ($N_SEEDS seeds, parallel) ---"

            # Determine training script and config
            case "$MODEL_TYPE" in
                gcn)
                    TRAIN_SCRIPT="scripts/train_gcn.py"
                    CONFIG="configs/gcn_${TASK}_${GRID}.yaml"
                    EXTRA_ARGS=""
                    ;;
                sage)
                    TRAIN_SCRIPT="scripts/train_sage.py"
                    CONFIG="configs/sage_${TASK}_${GRID}.yaml"
                    EXTRA_ARGS=""
                    ;;
                gine_conv)
                    TRAIN_SCRIPT="scripts/train_gine.py"
                    CONFIG="configs/gine_${TASK}_${GRID}.yaml"
                    EXTRA_ARGS="--model_type gine_conv"
                    ;;
                gine_pretrain)
                    TRAIN_SCRIPT="scripts/train_gine_pretrain.py"
                    CONFIG="configs/gine_pretrain_${TASK}_${GRID}.yaml"
                    EXTRA_ARGS=""
                    ;;
                *)
                    echo "  ERROR: Unknown model type $MODEL_TYPE"
                    continue
                    ;;
            esac

            # Verify config exists
            if [ ! -f "$CONFIG" ]; then
                echo "  ERROR: Config not found: $CONFIG"
                continue
            fi

            # Launch all seeds in parallel
            PIDS=()
            for SEED in $SEEDS; do
                SEED_DIR="${OUT_BASE}/seed_${SEED}"
                SEED_LOG="${SEED_LOG_DIR}/${TASK}_${GRID}_${MODEL_TYPE}_seed${SEED}.log"
                mkdir -p "$SEED_DIR"

                conda run -n at_ml python "$TRAIN_SCRIPT" \
                    --config "$CONFIG" \
                    --data_dir "$DATA_DIR" \
                    --output_dir "$SEED_DIR" \
                    --task "$TASK" \
                    --seed "$SEED" \
                    --num_test_graphs 100 \
                    $EXTRA_ARGS > "$SEED_LOG" 2>&1 &

                PIDS+=($!)
                echo "  Launched seed $SEED (PID $!)"
            done

            # Wait for all seeds to finish
            echo "  Waiting for all seeds..."
            FAILED=0
            for PID in "${PIDS[@]}"; do
                if ! wait "$PID"; then
                    echo "  Warning: PID $PID exited with error"
                    FAILED=$((FAILED + 1))
                fi
            done
            if [ $FAILED -gt 0 ]; then
                echo "  $FAILED/$N_SEEDS seeds failed"
            else
                echo "  All seeds complete."
            fi

            # Parse results and find best seed
            BEST_SEED=""
            BEST_VAL="999"

            for SEED in $SEEDS; do
                SEED_LOG="${SEED_LOG_DIR}/${TASK}_${GRID}_${MODEL_TYPE}_seed${SEED}.log"

                TEST_MSE=$(grep "Test loss:" "$SEED_LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
                VAL_MSE=$(grep "Best val loss:" "$SEED_LOG" 2>/dev/null | tail -1 | awk '{print $NF}')

                if [ -z "$TEST_MSE" ]; then TEST_MSE="NA"; fi
                if [ -z "$VAL_MSE" ]; then VAL_MSE="NA"; fi

                echo "    Seed $SEED: test=$TEST_MSE, val=$VAL_MSE"
                echo "$TASK,$GRID,$MODEL_TYPE,$SEED,$TEST_MSE,$VAL_MSE" >> "$RESULTS_FILE"

                # Track best seed by val loss
                if [ "$VAL_MSE" != "NA" ]; then
                    BETTER=$(python3 -c "print('yes' if float('$VAL_MSE') < float('$BEST_VAL') else 'no')")
                    if [ "$BETTER" = "yes" ]; then
                        BEST_SEED="$SEED"
                        BEST_VAL="$VAL_MSE"
                    fi
                fi
            done

            # Copy best seed's exported model to the main output directory
            if [ -n "$BEST_SEED" ]; then
                echo "  Best: seed $BEST_SEED (val=$BEST_VAL)"
                BEST_DIR="${OUT_BASE}/seed_${BEST_SEED}"
                cp "$BEST_DIR"/*.mat "$OUT_BASE"/ 2>/dev/null || true
            fi

            COMPLETED=$((COMPLETED + N_SEEDS))
            echo "  Progress: $COMPLETED / $TOTAL runs"
        done
    done
done

echo ""
echo "================================================================"
echo "  All multi-seed training complete: $(date)"
echo "  Results: $RESULTS_FILE"
echo "================================================================"

# Print summary statistics
echo ""
echo "=== Summary (mean ± std test MSE) ==="
conda run -n at_ml python "$SCRIPT_DIR/scripts/summarize_results.py" \
    --csv "$RESULTS_FILE" 2>/dev/null || echo "(Run scripts/summarize_results.py manually)"
