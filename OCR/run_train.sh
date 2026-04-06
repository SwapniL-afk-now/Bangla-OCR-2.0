#!/usr/bin/env bash
# =============================================================================
# run_train.sh — Launch object-detection fine-tuning on GPU 0
# =============================================================================
#
# This script runs train_object_detection.py with sensible defaults for
# fine-tuning Qwen3-VL-2B-Instruct on the BN-HTR handwritten dataset using
# LoRA adapters.
#
# Usage:
#   ./run_train.sh                       # run with defaults below
#   CUDA_VISIBLE_DEVICES=1 ./run_train.sh  # override GPU
# =============================================================================

# Exit immediately on any error, undefined variable, or pipe failure
set -euo pipefail

# ---------------------------------------------------------------------------
# GPU selection
# ---------------------------------------------------------------------------
# Only GPU 0 is visible to the process. Change the index or override the
# env-var to pick a different device (e.g. CUDA_VISIBLE_DEVICES=2).
export CUDA_VISIBLE_DEVICES=0

# ---------------------------------------------------------------------------
# Print diagnostic information
# ---------------------------------------------------------------------------
echo "============================================"
echo "  Object Detection Training — Qwen3-VL"
echo "============================================"
echo "GPU device(s) : CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Start time    : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "============================================"

# ---------------------------------------------------------------------------
# Training arguments
# ---------------------------------------------------------------------------
# --model_name        : Hugging Face model identifier for the base VLM.
#                       Qwen3-VL-2B-Instruct is a compact vision-language model
#                       with strong OCR / grounding capabilities.
#
# --dataset_name      : Hugging Face dataset repository containing the
#                       BN-HTR handwritten line-level images and bounding-box
#                       annotations.
#
# --output_dir        : Directory where checkpoints, LoRA adapter weights, and
#                       training logs are saved.
#
# --num_epochs        : Number of full passes over the training set.  3 epochs
#                       is a good starting point for LoRA fine-tuning.
#
# --batch_size        : Per-device micro-batch size.  Kept small (2) to fit
#                       within typical GPU memory limits for vision models.
#
# --grad_accum_steps  : Gradient accumulation steps.  Effective batch size =
#                       batch_size × grad_accum_steps = 2 × 4 = 8.
#
# --learning_rate     : Peak learning rate for the AdamW optimizer.  1e-5 is
#                       conservative enough for LoRA to avoid catastrophic
#                       forgetting.
#
# --lora_r            : LoRA rank (number of low-rank dimensions).  Higher
#                       values increase expressiveness but also memory usage.
#
# --lora_alpha        : LoRA scaling factor.  A common rule-of-thumb is
#                       lora_alpha = 2 × lora_r.
#
# --max_resolution    : Maximum image resolution (pixels on the longest side)
#                       fed to the vision encoder.  896 balances detail and
#                       memory consumption.
#
# --seed              : Random seed for reproducibility (data shuffling, weight
#                       init, dropout).
# ---------------------------------------------------------------------------

python train_object_detection.py \
    --model_name      Qwen/Qwen3-VL-2B-Instruct \
    --dataset_name    swapnillo/BN-HTR-Handwritten-Dataset \
    --output_dir      ./qwen3-vl-line-detector \
    --num_epochs      3 \
    --batch_size      2 \
    --grad_accum_steps 4 \
    --learning_rate   1e-5 \
    --lora_r          8 \
    --lora_alpha      16 \
    --max_resolution  896 \
    --seed            42

echo "============================================"
echo "  Training complete!"
echo "  End time : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "============================================"
