#!/usr/bin/env bash
set -euo pipefail
# run_comparison_suite.sh
# Full CORA vs GNNV comparison: training + verification + figures.
# Launch with: nohup ./run_comparison_suite.sh > /dev/null 2>&1 &

NTFY_TOPIC="gnnv-$(hostname -s)-comparison"
COMP_ROOT="$(cd "$(dirname "$0")" && pwd)"
NNV_ROOT="$COMP_ROOT/../nnv/code/nnv"
MATLAB="/usr/local/MATLAB/R2024a/bin/matlab"
CURL="/home/verivital/anaconda3/bin/curl"
LOG_DIR="$COMP_ROOT/results/logs"
mkdir -p "$LOG_DIR"
SUITE_LOG="$LOG_DIR/comparison_suite_$(date +%Y%m%d-%H%M%S).log"

notify() {
    local title="$1" msg="$2" priority="${3:-default}"
    "$CURL" -s \
        -H "Title: $title" \
        -H "Priority: $priority" \
        -H "Tags: zap" \
        -d "$msg" \
        "https://ntfy.sh/$NTFY_TOPIC" >/dev/null 2>&1 || true
    notify-send "$title" "$msg" 2>/dev/null || true
}

step_time() { date +%H:%M:%S; }

check_exit() {
    local exit_code=$1 step_name="$2"
    if [ "$exit_code" -ne 0 ]; then
        echo "FAILED: $step_name (exit $exit_code) $(step_time)" | tee -a "$SUITE_LOG"
        notify "Comparison FAILED" "$step_name failed (exit $exit_code)" "high"
    else
        echo "OK: $step_name $(step_time)" | tee -a "$SUITE_LOG"
    fi
}

echo "============================================" | tee "$SUITE_LOG"
echo "  CORA vs GNNV Comparison Suite"             | tee -a "$SUITE_LOG"
echo "  ntfy: https://ntfy.sh/$NTFY_TOPIC"          | tee -a "$SUITE_LOG"
echo "  Started: $(date)"                           | tee -a "$SUITE_LOG"
echo "============================================" | tee -a "$SUITE_LOG"

notify "Comparison Suite Started" "Full suite started at $(step_time). Steps: Train -> ENZYMES -> PROTEINS -> IEEE24 -> Tables -> Figures."

# ── Step 0: Multi-seed training ──────────────────────────────────────────
echo "--- Step 0: Multi-seed training --- $(step_time)" | tee -a "$SUITE_LOG"
notify "Step 0/6: Training" "Multi-seed training starting."

bash "$COMP_ROOT/training/train_multi_seed.sh" 2>&1 | tee "$LOG_DIR/training_$(date +%Y%m%d-%H%M%S).log"
EC=${PIPESTATUS[0]}
check_exit $EC "Multi-seed training"

# ── Step 1: ENZYMES ──────────────────────────────────────────────────────
echo "--- Step 1: ENZYMES verification --- $(step_time)" | tee -a "$SUITE_LOG"
notify "Step 1/6: ENZYMES" "ENZYMES verification starting."

cd "$NNV_ROOT"
"$MATLAB" -nodisplay -nosplash \
    -r "addpath(genpath('.')); cd('$COMP_ROOT'); run_cora_gnnv_comparison('dataset','ENZYMES','model_base_dir','training/models'); exit" \
    2>&1 | tee "$LOG_DIR/enzymes_$(date +%Y%m%d-%H%M%S).log"
EC=${PIPESTATUS[0]}
check_exit $EC "ENZYMES"
notify "Step 1/6 Done" "ENZYMES (exit $EC) at $(step_time)."

# ── Step 2: PROTEINS ─────────────────────────────────────────────────────
echo "--- Step 2: PROTEINS verification --- $(step_time)" | tee -a "$SUITE_LOG"
notify "Step 2/6: PROTEINS" "PROTEINS verification starting."

"$MATLAB" -nodisplay -nosplash \
    -r "addpath(genpath('.')); cd('$COMP_ROOT'); run_cora_gnnv_comparison('dataset','PROTEINS','model_base_dir','training/models'); exit" \
    2>&1 | tee "$LOG_DIR/proteins_$(date +%Y%m%d-%H%M%S).log"
EC=${PIPESTATUS[0]}
check_exit $EC "PROTEINS"
notify "Step 2/6 Done" "PROTEINS (exit $EC) at $(step_time)."

# ── Step 3: IEEE24 CFA ──────────────────────────────────────────────────
echo "--- Step 3: IEEE24 CFA verification --- $(step_time)" | tee -a "$SUITE_LOG"
notify "Step 3/6: IEEE24" "IEEE24 CFA verification starting."

"$MATLAB" -nodisplay -nosplash \
    -r "addpath(genpath('.')); cd('$COMP_ROOT'); run_cora_gnnv_comparison('dataset','IEEE24_CFA','model_base_dir','training/models'); exit" \
    2>&1 | tee "$LOG_DIR/ieee24_$(date +%Y%m%d-%H%M%S).log"
EC=${PIPESTATUS[0]}
check_exit $EC "IEEE24 CFA"
notify "Step 3/6 Done" "IEEE24 CFA (exit $EC) at $(step_time)."

# ── Step 4: Generate LaTeX tables ────────────────────────────────────────
echo "--- Step 4: LaTeX tables --- $(step_time)" | tee -a "$SUITE_LOG"
notify "Step 4/6: Tables" "Generating LaTeX tables."

LATEST_RESULTS=$(ls -td "$COMP_ROOT"/results/2* 2>/dev/null | head -1)
if [ -n "$LATEST_RESULTS" ]; then
    conda run -n at_ml python3 "$COMP_ROOT/generate_comparison_tables.py" \
        "$LATEST_RESULTS" \
        --training_csv "$COMP_ROOT/training/training_results.csv" \
        -o "$LATEST_RESULTS/tables" \
        2>&1 | tee -a "$SUITE_LOG"
    check_exit $? "Table generation"
else
    echo "WARNING: No results directory found" | tee -a "$SUITE_LOG"
fi

# ── Step 5: Generate figures (post-processing) ──────────────────────────
echo "--- Step 5: Figures --- $(step_time)" | tee -a "$SUITE_LOG"
notify "Step 5/6: Figures" "Generating comparison figures."

if [ -n "$LATEST_RESULTS" ]; then
    cd "$NNV_ROOT"
    "$MATLAB" -nodisplay -nosplash \
        -r "addpath(genpath('.')); cd('$COMP_ROOT/figures'); generate_comparison_figures_enzymes; generate_comparison_figures_ieee24; exit" \
        2>&1 | tee "$LOG_DIR/figures_$(date +%Y%m%d-%H%M%S).log"
    check_exit ${PIPESTATUS[0]} "Figure generation"
fi

echo "" | tee -a "$SUITE_LOG"
echo "=== Comparison Suite Complete === $(date)" | tee -a "$SUITE_LOG"
notify "Comparison Suite Complete" "All steps finished at $(step_time)." "default"
