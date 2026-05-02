#!/usr/bin/env bash
# =============================================================================
# run_all.sh — End-to-end pipeline for the SVG Scaling Laws project
#
# Edit the variables in SECTION 0 before running.
# Run each section independently or pipe the whole script.
# =============================================================================

set -e   # stop on first error

# =============================================================================
# SECTION 0: Configuration — EDIT THESE
# =============================================================================
DATA_DIR="data/tokenized"
CKPT_DIR="checkpoints"
PLOT_DIR="plots"
GEN_DIR="generated"
EVAL_DIR="eval_results"

DEVICE="cuda"          # "cuda" | "mps" | "cpu"
DTYPE="bfloat16"       # "float32" | "bfloat16" | "float16"
MICRO_BATCH=16         # sequences per GPU step; reduce if OOM
SEQ_LEN=512
BATCH_TOKENS=131072    # 128K tokens per optimizer step

# LR found from sweep (update after running SECTION 2)
BEST_LR_SP=3e-4
BEST_LR_MUP=3e-4

# =============================================================================
# SECTION 1: Data — Download, Preprocess, Tokenize
# =============================================================================
echo "====== SECTION 1: Data ======"

python data/download.py --output_dir data/raw --with_emoji

python data/preprocess.py \
    --input_dir data/raw \
    --output_dir data/processed \
    --max_chars 8192

python data/tokenize_data.py \
    --input_file data/processed/all_svgs.jsonl \
    --output_dir "$DATA_DIR" \
    --vocab_size 4096

python data/stats.py --data_dir "$DATA_DIR"

echo "Section 1 complete."

# =============================================================================
# SECTION 2: LR Sweep (Standard Parameterization)
# =============================================================================
echo "====== SECTION 2: LR Sweep (SP) ======"

python lr_sweep.py \
    --data_dir "$DATA_DIR" \
    --out_dir "$CKPT_DIR/lr_sweep" \
    --micro_batch "$MICRO_BATCH" \
    --seq_len "$SEQ_LEN" \
    --device "$DEVICE" \
    --dtype "$DTYPE"

# After running, read the best LR from results.json:
BEST_LR_SP=$(python -c "import json; d=json.load(open('$CKPT_DIR/lr_sweep/results.json')); print(d['best_lr'])")
echo "Best SP LR: $BEST_LR_SP"

# =============================================================================
# SECTION 3: Scaling Study — Train 5 Model Sizes (1 epoch each)
# =============================================================================
echo "====== SECTION 3: Scaling Study (SP) ======"

for SIZE in tiny small medium large xl; do
    echo "--- Training $SIZE ---"
    python train.py \
        --config "configs/$SIZE.json" \
        --data_dir "$DATA_DIR" \
        --out_dir "$CKPT_DIR/$SIZE" \
        --lr "$BEST_LR_SP" \
        --micro_batch "$MICRO_BATCH" \
        --seq_len "$SEQ_LEN" \
        --batch_size_tokens "$BATCH_TOKENS" \
        --epochs 1 \
        --device "$DEVICE" \
        --dtype "$DTYPE"
done

echo "Section 3 complete."

# =============================================================================
# SECTION 4: µP LR Sweep
# =============================================================================
echo "====== SECTION 4: LR Sweep (µP) ======"

python lr_sweep_mup.py \
    --data_dir "$DATA_DIR" \
    --out_dir "$CKPT_DIR/lr_sweep_mup" \
    --micro_batch "$MICRO_BATCH" \
    --seq_len "$SEQ_LEN" \
    --device "$DEVICE" \
    --dtype "$DTYPE"

BEST_LR_MUP=$(python -c "import json; d=json.load(open('$CKPT_DIR/lr_sweep_mup/results.json')); print(d['best_lr'])")
echo "Best µP LR: $BEST_LR_MUP"

# =============================================================================
# SECTION 5: µP Scaling Study
# =============================================================================
echo "====== SECTION 5: µP Scaling Study ======"

for SIZE in tiny small medium large xl; do
    echo "--- Training µP $SIZE ---"
    python train_mup.py \
        --config "configs/$SIZE.json" \
        --data_dir "$DATA_DIR" \
        --out_dir "$CKPT_DIR/mup_$SIZE" \
        --lr "$BEST_LR_MUP" \
        --micro_batch "$MICRO_BATCH" \
        --seq_len "$SEQ_LEN" \
        --batch_size_tokens "$BATCH_TOKENS" \
        --epochs 1 \
        --device "$DEVICE" \
        --dtype "$DTYPE"
done

echo "Section 5 complete."

# =============================================================================
# SECTION 6: Scaling Analysis and Plots
# =============================================================================
echo "====== SECTION 6: Scaling Analysis ======"

python scaling_analysis.py \
    --sp_dirs  "$CKPT_DIR/tiny"  "$CKPT_DIR/small"  "$CKPT_DIR/medium"  "$CKPT_DIR/large"  "$CKPT_DIR/xl" \
    --mup_dirs "$CKPT_DIR/mup_tiny" "$CKPT_DIR/mup_small" "$CKPT_DIR/mup_medium" "$CKPT_DIR/mup_large" "$CKPT_DIR/mup_xl" \
    --out_dir "$PLOT_DIR"

echo "Section 6 complete. Plots in $PLOT_DIR/"

# =============================================================================
# SECTION 7: Best Model — Extended Training (Part 4)
# =============================================================================
echo "====== SECTION 7: Best Model Extended Training ======"

python train.py \
    --config configs/xl.json \
    --data_dir "$DATA_DIR" \
    --out_dir "$CKPT_DIR/xl_best" \
    --lr "$BEST_LR_SP" \
    --micro_batch "$MICRO_BATCH" \
    --seq_len "$SEQ_LEN" \
    --batch_size_tokens "$BATCH_TOKENS" \
    --epochs 3 \
    --device "$DEVICE" \
    --dtype "$DTYPE"

echo "Section 7 complete."

# =============================================================================
# SECTION 8: Generation
# =============================================================================
echo "====== SECTION 8: Generation ======"

BEST_CKPT="$CKPT_DIR/xl_best/best.pt"

# Unconditional samples at multiple temperatures
python generate.py \
    --checkpoint "$BEST_CKPT" \
    --data_dir "$DATA_DIR" \
    --n_samples 10 \
    --out_dir "$GEN_DIR/unconditional" \
    --temperatures 0.5 0.8 1.0 \
    --device "$DEVICE"

# Prefix-conditioned: partial face
python generate.py \
    --checkpoint "$BEST_CKPT" \
    --data_dir "$DATA_DIR" \
    --n_samples 5 \
    --prefix '<svg viewBox="0 0 100 100"><circle cx="50" cy="40" r="20"/><circle cx="42" cy="35" r="4"/>' \
    --out_dir "$GEN_DIR/prefix_face" \
    --temperature 0.8 \
    --device "$DEVICE"

# Prefix-conditioned: open path
python generate.py \
    --checkpoint "$BEST_CKPT" \
    --data_dir "$DATA_DIR" \
    --n_samples 5 \
    --prefix '<svg viewBox="0 0 100 100"><path d="M10 50 Q50 10' \
    --out_dir "$GEN_DIR/prefix_path" \
    --temperature 0.8 \
    --device "$DEVICE"

# Prefix-conditioned: group with one shape
python generate.py \
    --checkpoint "$BEST_CKPT" \
    --data_dir "$DATA_DIR" \
    --n_samples 5 \
    --prefix '<svg viewBox="0 0 24 24"><g fill="none" stroke="currentColor"><rect x="2" y="2" width="8" height="8"/>' \
    --out_dir "$GEN_DIR/prefix_group" \
    --temperature 0.8 \
    --device "$DEVICE"

echo "Section 8 complete. Samples in $GEN_DIR/"

# =============================================================================
# SECTION 9: Evaluation
# =============================================================================
echo "====== SECTION 9: Evaluation ======"

python evaluate.py \
    --checkpoint "$BEST_CKPT" \
    --data_dir "$DATA_DIR" \
    --out_dir "$EVAL_DIR" \
    --n_gen_samples 100 \
    --temperature 0.8 \
    --device "$DEVICE"

echo "Section 9 complete. Results in $EVAL_DIR/"
echo ""
echo "====== ALL SECTIONS COMPLETE ======"
