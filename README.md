# SVG Scaling Laws: Standard vs. Maximal Update Parameterization

A study of transformer scaling laws on SVG generation, comparing Standard Parameterization (SP) against Maximal Update Parameterization (µP). The central question: **does µP enable learning rate transfer across model sizes, and does it affect scaling exponents?**

---

## Overview

Decoder-only causal transformers are trained on ~100M tokens of SVG markup from HuggingFace's `starvector/svg-icons-simple` and `starvector/svg-emoji-simple` datasets. Five model sizes (1M–88M params) are trained under both parameterization schemes, power-law fits are computed, and the best model is evaluated on generation quality and XML validity.

---

## Model Sizes

| Size   | d_model | Layers | Heads | d_ff | Params |
|--------|---------|--------|-------|------|--------|
| Tiny   | 128     | 4      | 4     | 512  | ~1M    |
| Small  | 192     | 6      | 6     | 768  | ~3M    |
| Medium | 384     | 6      | 6     | 1536 | ~10M   |
| Large  | 512     | 10     | 8     | 2048 | ~30M   |
| XL     | 768     | 12     | 12    | 3072 | ~88M   |

All models use a 4096-token BPE vocabulary, 512-token context window, no bias, no dropout.

---

## µP vs. Standard Parameterization

**Standard (SP):** Attention scaled by `1/sqrt(d_head)`. Each model size requires its own LR sweep.

**Maximal Update Parameterization (µP):** Attention scaled by `1/d_head`, output head uses `MuReadout`, optimizer is `MuAdamW` with per-layer LR scaling. A single LR found on the Tiny model transfers to all larger models without retuning.

Base shapes files (`base_shapes_tiny.bsh`, `base_shapes_large.bsh`) are required before µP training.

---

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.9+, PyTorch 2.1+, and a CUDA GPU for reasonable training times.

---

## Pipeline

### 1. Prepare Data

```bash
python data/download.py --output_dir data/raw --with_emoji
python data/preprocess.py --input_dir data/raw --output_dir data/processed
python data/tokenize_data.py --input_file data/processed/all_svgs.jsonl --output_dir data/tokenized
```

Preprocessing rounds floats to 1 decimal, strips comments/DOCTYPE, and filters SVGs to 50–8192 chars. Tokenization produces `train.bin`, `val.bin`, `test.bin` (98/1/1 split) and a `tokenizer.json`.

### 2. SP Scaling Study

```bash
# Find best LR on Tiny
python lr_sweep.py --data_dir data/tokenized --out_dir checkpoints/lr_sweep

# Train all sizes (replace 3e-4 with best LR from results.json)
for SIZE in tiny small medium large xl; do
  python train.py --config configs/$SIZE.json --data_dir data/tokenized \
    --out_dir checkpoints/$SIZE --lr 3e-4
done
```

### 3. µP Scaling Study

```bash
# LR sweep on Tiny µP model (one-time — result transfers to all sizes)
python lr_sweep_mup.py --data_dir data/tokenized --out_dir checkpoints/lr_sweep_mup

# Train all sizes with the same LR
for SIZE in tiny small medium large xl; do
  python train_mup.py --config configs/$SIZE.json --data_dir data/tokenized \
    --out_dir checkpoints/mup_$SIZE --lr 3e-4
done
```

### 4. Scaling Analysis

```bash
python scaling_analysis.py \
  --sp_dirs  checkpoints/tiny checkpoints/small checkpoints/medium checkpoints/large checkpoints/xl \
  --mup_dirs checkpoints/mup_tiny checkpoints/mup_small checkpoints/mup_medium checkpoints/mup_large checkpoints/mup_xl \
  --out_dir plots
```

Fits `L(N) = a·N^(-α) + c` to both curves and extrapolates to 10× XL.

### 5. Generation & Evaluation

```bash
# Extended training on XL (3 epochs)
python train.py --config configs/xl.json --data_dir data/tokenized \
  --out_dir checkpoints/xl_best --lr 3e-4 --epochs 3

# Unconditional and prefix-conditioned generation
python generate.py --checkpoint checkpoints/xl_best/best.pt \
  --data_dir data/tokenized --n_samples 10 \
  --temperatures 0.5 0.8 1.0 --out_dir generated

# Evaluation metrics
python evaluate.py --checkpoint checkpoints/xl_best/best.pt \
  --data_dir data/tokenized --n_gen_samples 100 --out_dir eval_results
```

### Full Pipeline (automated)

```bash
./run_all.sh 2>&1 | tee run_all.log
```

---

## Outputs

```
plots/
├── scaling_sp.png               # SP power-law fit
├── scaling_sp_vs_mup.png        # SP vs µP comparison
├── training_curves_sp.png       # Training loss over steps
├── training_curves_mup.png
├── lr_sweep_plot.png
└── scaling_report.json          # α values, extrapolation, 95% CI

eval_results/
└── eval_results.json            # Perplexity, XML validity, render success rate

generated/
├── unconditional/temp_{0.5,0.8,1.0}/
├── prefix_face/
├── prefix_path/
└── prefix_group/
```

---

## Key Metrics

| Metric | Source |
|---|---|
| Scaling exponent α (SP & µP) | `plots/scaling_report.json` |
| Extrapolated loss at 10× XL (±95% CI) | `plots/scaling_report.json` |
| Test perplexity | `eval_results/eval_results.json` |
| XML validity rate | `eval_results/eval_results.json` |
| Render success rate | `eval_results/eval_results.json` |

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Batch size | 131,072 tokens (gradient accumulation) |
| Sequence length | 512 |
| Optimizer | AdamW (β1=0.9, β2=0.95, wd=0.1) |
| LR schedule | Cosine with 100-step warmup |
| Gradient clip | 1.0 |
| Precision | bfloat16 (A100 recommended) |

---

## References

- Yang et al. (2021) — [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466)
- Hoffmann et al. (2022) — Chinchilla scaling laws
- `starvector/svg-icons-simple` and `starvector/svg-emoji-simple` on HuggingFace
