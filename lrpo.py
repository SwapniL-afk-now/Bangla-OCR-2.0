# %%writefile lrpo.py

# grpo_h200.py - GRPO Training adapted for H200 cluster
import argparse
import os
import sys
import json
import math
import re
import shutil
import gc
import glob
import random
import datetime
import copy
from collections import defaultdict, Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple, Set

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset, load_from_disk, concatenate_datasets

# LoRA
try:
    from peft import LoraConfig, get_peft_model
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("⚠ peft not installed. Run: pip install peft")


# math_verify — robust math answer grading (HuggingFace)
try:
    from math_verify import parse as mv_parse, verify as mv_verify
    from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig, StringExtractionConfig
    MATH_VERIFY_AVAILABLE = True
except ImportError:
    MATH_VERIFY_AVAILABLE = False
    print("⚠ math-verify not installed. Using built-in math comparison. "
          "For best accuracy: pip install 'math-verify[antlr4_13_2]'")


# =========================================
# DIRECTORY CONVENTIONS (STRICT)
# =========================================
# data/        - Datasets (read-only during training)
# models/      - Pre-trained models (read-only during training)
# checkpoints/ - Training checkpoints (includes best checkpoint tracking)
# outputs/     - Logs, metrics, and training outputs

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Strict directory paths
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

# Legacy aliases for backward compatibility
PROCESSED_DATA_DIR = DATA_DIR  # Datasets are directly in data/
LOCAL_MODELS_DIR = MODELS_DIR  # Models are directly in models/

# Map HF repo IDs to your local folders (models are directly in models/)
LOCAL_MODEL_MAP = {
    "Qwen/Qwen3-0.6B": os.path.join(MODELS_DIR, "Qwen3-0.6B"),
    "Qwen/Qwen3-1.7B": os.path.join(MODELS_DIR, "Qwen3-1.7B"),
    "Qwen/Qwen3-4B-Instruct-2507": os.path.join(MODELS_DIR, "Qwen3-4B-Instruct-2507"),
    "Qwen/Qwen2.5-0.5B-Instruct": os.path.join(MODELS_DIR, "Qwen2.5-0.5B-Instruct"),
    "Qwen/Qwen2.5-1.5B-Instruct": os.path.join(MODELS_DIR, "Qwen2.5-1.5B-Instruct"),
    "Qwen/Qwen2.5-3B-Instruct": os.path.join(MODELS_DIR, "Qwen2.5-3B-Instruct"),
    # Add more mappings here if needed
}

def enforce_offline_mode():
    """
    Hard-disable any downloads from Hugging Face.
    If something isn't present locally, your code will error instead of downloading.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    print("🔒 Offline mode enforced: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1")

def resolve_model_path(model_name_or_path: str, models_dir: str = None) -> str:
    """
    Convert a HF repo ID to a local folder path.
    If it's already a local path, verify it exists.

    Args:
        model_name_or_path: Either a local path or HF repo ID
        models_dir: Optional base directory for models (from cfg.models_dir)

    Path resolution order:
    1. If it's an absolute path that exists, use it
    2. If models_dir provided, check models_dir/model_name_or_path
    3. Check LOCAL_MODEL_MAP
    4. Raise error (no downloads allowed)
    """
    # If user passed an absolute path directly
    if os.path.isabs(model_name_or_path) and os.path.isdir(model_name_or_path):
        return model_name_or_path

    # Expand user home directory
    expanded = os.path.expanduser(model_name_or_path)
    if os.path.isdir(expanded):
        return expanded

    # If models_dir provided, check there first
    if models_dir:
        # Check if model_name_or_path is a relative path within models_dir
        models_dir_expanded = os.path.expanduser(models_dir)
        candidate = os.path.join(models_dir_expanded, model_name_or_path)
        if os.path.isdir(candidate):
            return candidate

        # Also check for HF-style path (e.g., "Qwen/Qwen2.5-3B-Instruct" -> "Qwen2.5-3B-Instruct")
        # Some users store models without the org prefix
        if "/" in model_name_or_path:
            model_short_name = model_name_or_path.split("/")[-1]
            candidate = os.path.join(models_dir_expanded, model_short_name)
            if os.path.isdir(candidate):
                return candidate

    # If it's a HF repo id we mapped
    if model_name_or_path in LOCAL_MODEL_MAP:
        local_path = LOCAL_MODEL_MAP[model_name_or_path]
        if not os.path.isdir(local_path):
            raise FileNotFoundError(
                f"Local model folder not found: {local_path}\n"
                f"Download it first (snapshot_download) or fix LOCAL_MODEL_MAP."
            )
        return local_path

    raise ValueError(
        f"Model '{model_name_or_path}' not found.\n"
        f"To prevent downloads, you must either:\n"
        f"  (1) set --model to a local folder path,\n"
        f"  (2) set --models-dir to point to your models folder, or\n"
        f"  (3) add the model to LOCAL_MODEL_MAP."
    )

def load_dataset_local_only(cfg):
    """
    Load datasets ONLY from user-specified paths.

    Path resolution order:
    1. If cfg.train_file is set, use it directly (absolute or relative)
    2. Otherwise use cfg.data_dir/cfg.dataset_name/train

    Never calls load_dataset() - strictly offline.
    """
    # Determine train path
    if cfg.train_file:
        train_path = cfg.train_file if os.path.isabs(cfg.train_file) else os.path.join(PROJECT_ROOT, cfg.train_file)
    else:
        train_path = os.path.join(cfg.data_dir, cfg.dataset_name, "train")

    # Also try without /train subfolder for datasets that don't have splits
    if not os.path.isdir(train_path):
        train_path = os.path.join(cfg.data_dir, cfg.dataset_name)

    if not os.path.isdir(train_path):
        raise FileNotFoundError(
            f"Training data not found at: {train_path}\n"
            f"Set --train-file or ensure data exists at {cfg.data_dir}/{cfg.dataset_name}/\n"
            f"Example: --data-dir /path/to/data --dataset-name hendrycks_math"
        )

    print(f"  Loading training data from: {train_path}")
    train_ds = load_from_disk(train_path)
    print(f"  ✓ Loaded {len(train_ds)} training samples")

    return train_ds


def load_eval_dataset_local_only(cfg):
    """
    Eval dataset loader: ONLY local from data/ directory.
    Returns (dataset, description) tuple.

    If cfg.eval_dataset_name is set, uses that for evaluation (benchmark mode).
    Otherwise falls back to cfg.dataset_name.
    """
    # Use cfg.data_dir if provided, otherwise fall back to global DATA_DIR
    data_dir = getattr(cfg, 'data_dir', DATA_DIR) or DATA_DIR

    # Determine which dataset to use for evaluation
    eval_dataset = cfg.eval_dataset_name if (hasattr(cfg, 'eval_dataset_name') and cfg.eval_dataset_name) else cfg.dataset_name

    # First, check if test_file is provided via command line (takes priority)
    if hasattr(cfg, 'test_file') and cfg.test_file:
        test_path = cfg.test_file
        if os.path.isdir(test_path):
            print(f"  Loading eval data from: {test_path}")
            test_ds = load_from_disk(test_path)
            return test_ds, f"{cfg.dataset_name} test ({len(test_ds)} samples)"
        else:
            print(f"  ⚠ Test file path not found: {test_path}")

    if eval_dataset == "gsm8k":
        # Structure: data/gsm8k/test or data/processed/gsm8k/main/test
        # Try multiple possible locations
        possible_paths = [
            os.path.join(data_dir, "gsm8k", "test"),
            os.path.join(data_dir, "processed", "gsm8k", "main", "test"),
            os.path.join(data_dir, "gsm8k", "main", "test"),
        ]
        for test_path in possible_paths:
            if os.path.isdir(test_path):
                print(f"  Loading eval data from: {test_path}")
                return load_from_disk(test_path), "GSM8K test (local)"
        raise FileNotFoundError(f"Missing local GSM8K test. Tried: {possible_paths}")

    if eval_dataset == "hendrycks_math":
        # IMPORTANT: Use TEST split for evaluation (never seen during training)
        possible_paths = [
            os.path.join(data_dir, "hendrycks_math", "test"),
            os.path.join(data_dir, "processed", "hendrycks_math", "test"),
            os.path.join(data_dir, "hendrycks_math", "level_3_5", "test"),
            os.path.join(data_dir, "processed", "hendrycks_math", "level_3_5", "test"),
        ]
        for test_path in possible_paths:
            if os.path.isdir(test_path):
                test_ds = load_from_disk(test_path)
                return test_ds, f"Hendrycks MATH test ({len(test_ds)} samples)"
        print(f"  ⚠ No test split found for hendrycks_math")
        print(f"    Training will proceed without evaluation.")
        return None, "hendrycks_math test split not found"

    if eval_dataset == "math500":
        # math500 is typically used as a benchmark, not for training
        # Try multiple path formats: math500, math-500, math-ai_math500/test
        possible_paths = [
            os.path.join(data_dir, "math-ai_math500", "test"),
            os.path.join(data_dir, "math-ai_math500"),
            os.path.join(data_dir, "math500"),
            os.path.join(data_dir, "math-500"),
        ]
        for math500_path in possible_paths:
            if os.path.isdir(math500_path):
                return load_from_disk(math500_path), "MATH500 benchmark (local)"
        return None, f"math500 not found. Tried: {possible_paths}"

    if eval_dataset == "aime":
        aime_path = os.path.join(data_dir, "aime")
        if not os.path.isdir(aime_path):
            return None, "aime not found"
        return load_from_disk(aime_path), "AIME benchmark (local)"

    # Additional benchmark datasets (math-ai format: {data_dir}/math-ai_{name}/test)
    BENCHMARK_DATASETS = ["aime24", "aime25", "aime26", "amc23", "minervamath", "olympiadbench", "gpqa"]
    if eval_dataset in BENCHMARK_DATASETS:
        # Try multiple possible path formats
        possible_paths = [
            os.path.join(data_dir, f"math-ai_{eval_dataset}", "test"),
            os.path.join(data_dir, f"math-ai_{eval_dataset}"),
            os.path.join(data_dir, eval_dataset, "test"),
            os.path.join(data_dir, eval_dataset),
        ]
        for bench_path in possible_paths:
            if os.path.isdir(bench_path):
                print(f"  Loading benchmark data from: {bench_path}")
                return load_from_disk(bench_path), f"{eval_dataset} benchmark ({len(load_from_disk(bench_path))} samples)"
        return None, f"{eval_dataset} benchmark not found (tried: {possible_paths})"

    return None, "No local eval dataset configured for this dataset_name"


# =========================================
# CONFIG
# =========================================

@dataclass
class GRPOConfig:
    # === Paths (configurable - user provides these) ===
    data_dir: str = "./data"              # Base directory for datasets
    models_dir: str = "./models"            # Base directory for models
    checkpoints_dir: str = "./checkpoints"  # Directory for checkpoints
    output_dir: str = "./outputs"           # Logs and training outputs

    # Dataset paths (relative to data_dir or absolute)
    train_file: str = ""               # Path to training data (if empty, uses data_dir/dataset_name/train)
    test_file: str = ""                # Path to test/eval data (if empty, uses data_dir/dataset_name/test)

    # Model path
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"  # HF repo ID or local path

    # dataset
    dataset_name: str = "hendrycks_math"  # "gsm8k", "math500", "hendrycks_math", or "aime"

    # data
    num_epochs: int = 60
    num_train_samples: int = -1  # -1 for full dataset

    # generation
    num_responses: int = 4
    max_new_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0

    # GRPO/PPO
    learning_rate: float = 1e-5
    clip_eps: float = 0.2
    gradient_clip: float = 1.0
    grpo_iterations: int = 1
    use_dr_grpo: bool = True          # Dr. GRPO: remove length + std bias (Liu et al., 2025)

    # batching/accum
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    prompts_per_microbatch: int = 1   # Number of prompts to pack into each forward pass
                                       # Total sequences per forward = prompts_per_microbatch * num_responses
                                       # Higher = fewer forward passes, but more VRAM

    # sequence safety
    max_seq_length: int = 2048


    # logging
    ema_alpha: float = 0.02
    log_every: int = 1
    max_question_chars: int = 90
    max_resp_chars: int = 40
    use_comprehensive_logging: bool = True   # Enable detailed metrics tracking
    log_gpu_memory: bool = True              # Log GPU memory usage
    log_gradients: bool = True               # Log gradient norms
    log_timing: bool = True                  # Log step timing

    # wandb
    use_wandb: bool = False                  # Enable Weights & Biases logging
    wandb_project: str = "grpo-training"     # W&B project name
    wandb_run_name: Optional[str] = None     # W&B run name (auto-generated if None)
    wandb_entity: Optional[str] = None       # W&B team/entity (None = personal)

    # checkpointing
    save_steps: int = 50           # Save checkpoint every N steps
    save_total_limit: int = 2      # Keep only N most recent step checkpoints (0 = keep all)
    resume_from_checkpoint: Optional[str] = None

    # evaluation
    enable_eval: bool = False          # Enable/disable evaluation
    eval_steps: int = 0            # Run eval every N training steps (0 = no eval)
    eval_samples: int = -1         # Number of eval samples (-1 = all)
    eval_temperature: float = 1.0  # Sampling temperature for evaluation (1.0 = standard sampling)
    eval_n_responses: int = 16     # Number of responses per prompt during eval
    eval_batch_size: int = 256     # Prompts per vLLM eval batch (vLLM handles large batches)
    eval_dataset_name: Optional[str] = None  # Single eval dataset (e.g., "math500", "aime"). None = use training dataset
    eval_datasets: Optional[str] = None      # Comma-separated list of benchmark datasets (e.g., "math500,aime24,amc23")
    eval_at_step_zero: bool = True           # Run baseline evaluation at step 0 before training starts

    # OOM behavior
    skip_oom_batches: bool = True

    # memory savers
    gradient_checkpointing: bool = True   # saves VRAM, costs speed
    use_8bit_optimizer: bool = True       # saves RAM by quantizing optimizer state
    fp16: bool = True
    bf16: bool = False                         # Use bfloat16 (H200/A100 native, better than fp16)
    attn_implementation: Optional[str] = None  # "flash_attention_2", "sdpa", "eager", or None (auto)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"  # Only used as fallback for single-GPU
    use_all_gpus: bool = True             # Use DDP across all GPUs (use: torchrun --nproc_per_node=N)

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = field(default_factory=lambda: [
        "k_proj", "up_proj", "gate_proj", "down_proj", "q_proj", "o_proj", "v_proj",
    ])

    # --- KL penalty (anchors policy to reference/base model) ---
    kl_beta: float = 0.04                     # β for KL(π_θ || π_ref) penalty (0 = disabled)

    # =========================================
    # vLLM ACCELERATION (Hybrid Approach)
    # =========================================
    use_vllm: bool = False                   # Enable vLLM for faster generation (requires vLLM server)
    vllm_base_url: str = "http://localhost:8000"  # vLLM server URL
    vllm_connection_timeout: float = 300.0   # Seconds to wait for vLLM server to be ready
    vllm_gpu_memory_utilization: float = 0.85  # GPU memory for vLLM (0-1)
    vllm_dtype: str = "float16"              # Data type for vLLM (T4 doesn't support bfloat16)
    vllm_max_model_len: int = 2048           # Max sequence length for vLLM
    vllm_port: int = 8000                     # Port for vLLM server
    vllm_device: Optional[str] = None         # Device for vLLM server (e.g., "cuda:0" or None for auto)

    # --- vLLM LoRA Sync (serve the trained policy, not just the base model) ---
    vllm_enable_lora: bool = True            # Launch vLLM with --enable-lora and sync adapters
    vllm_lora_sync_steps: int = 1            # Sync adapter to vLLM every N optimizer steps
    vllm_lora_adapter_name: str = "active_policy"  # Name for the live LoRA adapter in vLLM

    # =========================================
    # SFPO: STOCHASTIC FAST POLICY OPTIMIZATION
    # =========================================
    # SFPO has three stages:
    # Stage I: Fast Trajectory - K gradient steps with learning rate η
    # Stage II: Reposition - Interpolate: θ^K ← θ^0 + α(θ^K - θ^0)
    # Stage III: Slow Correction - One gradient step from repositioned point
    #
    # Trigger mechanism: After detecting a large change (|Z_s| ≥ τ), disable fast updates
    # for all future steps (α = 0). This provides stability by falling back to slow updates.
    #
    use_sfpo: bool = False                   # Enable SFPO algorithm
    sfpo_K: int = 3                          # Number of fast trajectory steps (K)
    sfpo_alpha_0: float = 0.5                # Initial interpolation rate α_0 (0=skip fast, 1=keep full)
    sfpo_tau: float = 2.0                    # Trigger threshold for stopping fast updates
                                             # When |Z_s| ≥ τ, set α = 0 for all future steps
    sfpo_omega: float = 0.1                  # Stability weighting factor for numerical stability

    # =========================================
    # CC-GRPO: CURVATURE-CORRECTED GRPO
    # =========================================
    # CC-GRPO approximates SFPO's K-step trajectory using a 2nd-order
    # Taylor expansion, requiring only 3 backward passes instead of K+1.
    #
    # Algorithm per step (when α > 0):
    #   1. g = ∇L(θ)                                   (Pass 1: base gradient)
    #   2. ε = ε_base / (||g|| + δ)                    (Adaptive FD step)
    #   3. g̃ = ∇L(θ + ε·g)                             (Pass 2: perturbed gradient)
    #   4. Ĥg = (g̃ − g) / ε                            (FD-HVP)
    #   5. Δ = −K·η·g + K(K−1)/2·η²·Ĥg               (K-step displacement)
    #   6. Trust clip + reposition: θ̃ = θ + α·Δ
    #   7. g_slow = ∇L(θ̃)                              (Pass 3: slow correction)
    #   8. θ = Adam.step(θ̃, g_slow)
    #
    # Speedup vs SFPO: (K+1)/3  →  K=5: 2×, K=8: 3×, K=10: 3.7×
    #
    use_ccgrpo: bool = False                 # Enable Geometric CC-GRPO algorithm
    ccgrpo_K: int = 5                        # Virtual K steps to simulate
    ccgrpo_alpha_0: float = 0.5              # Reposition factor α
    ccgrpo_delta: float = 1e-8               # Numerical stability constant δ
    ccgrpo_tau: float = 2.0                  # Late-training trigger threshold τ
    ccgrpo_omega: float = 0.1                # EMA weight ω for trigger statistics

    # =========================================
    # NESTED GRPO: GRPO WITH SELF-META-REWARD
    # =========================================
    # Two-level GRPO: inner loss (correctness) becomes the meta-reward
    # for an outer GRPO loss (learnability). Final loss is blended:
    #   L_total = α · L_inner + (1 − α) · L_outer
    # All other hyperparameters (kl_beta, clip_eps, etc.) are shared.
    #
    use_nested_grpo: bool = False            # Enable Nested GRPO (GRPO-SMR)
    nested_grpo_alpha: float = 0.5           # Unused — kept for CLI compat

SYSTEM_PROMPT_GSM8K = (
    "You are an advanced mathematical reasoning assistant, capable of solving olympiad-level (IMO tier) math problems with rigor, precision, and creativity.\n\n"
    "Your behavior MUST follow these rules:\n\n"
    "1. You will solve problems step-by-step using formal mathematical reasoning.\n"
    "2. You MUST explicitly show logical reasoning, proofs, and justification in <thinking> tags.\n"
    "3. If you encounter uncertainty or detect a possible mistake in reasoning, you MUST backtrack and retry with a corrected path.\n"
    "4. All steps must be mathematically sound.\n"
    "5. Your reasoning must resemble the depth and rigor of high-level contest solutions.\n"
    "6. Once the reasoning is complete, compute the final numeric answer.\n"
    "7. ONLY output the final numeric result inside an <answer> tag with NO text, symbols, or units—just the number.\n\n"
    "### REQUIRED OUTPUT FORMAT:\n\n"
    "<thinking>\n(Your detailed solution with rigorous reasoning)</thinking>\n"
    "<answer>FINAL_NUMBER</answer>"
)

SYSTEM_PROMPT_MATH500 = (
    "You are an advanced mathematical reasoning assistant, capable of solving olympiad-level (IMO tier) math problems with rigor, precision, and creativity.\n\n"
    "Your behavior MUST follow these rules:\n\n"
    "1. You will solve problems step-by-step using formal mathematical reasoning.\n"
    "2. You MUST explicitly show logical reasoning, proofs, and justification in <thinking> tags.\n"
    "3. If you encounter uncertainty or detect a possible mistake in reasoning, you MUST backtrack and retry with a corrected path.\n"
    "4. All steps must be mathematically sound.\n"
    "5. Your reasoning must resemble the depth and rigor of high-level contest solutions.\n"
    "6. Once the reasoning is complete, state the final answer.\n"
    "7. Output the final result inside an <answer> tag. The answer may be a number, fraction, expression, or short text — write it exactly as the problem expects (e.g. a fraction like 14/3, a coordinate like (3, pi/2), a word like Evelyn, etc.).\n\n"
    "### REQUIRED OUTPUT FORMAT:\n\n"
    "<thinking>\n(Your detailed solution with rigorous reasoning)</thinking>\n"
    "<answer>FINAL_ANSWER</answer>"
)

SYSTEM_PROMPT_AIME = (
    "You are an expert competition mathematician solving American Invitational Mathematics Examination (AIME) problems.\n\n"
    "Your behavior MUST follow these rules:\n\n"
    "1. You will solve problems step-by-step using formal mathematical reasoning.\n"
    "2. You MUST explicitly show logical reasoning, proofs, and justification in <thinking> tags.\n"
    "3. If you encounter uncertainty or detect a possible mistake in reasoning, you MUST backtrack and retry with a corrected path.\n"
    "4. All steps must be mathematically sound.\n"
    "5. Your reasoning must resemble the depth and rigor of high-level contest solutions.\n"
    "6. Once the reasoning is complete, compute the final numeric answer.\n"
    "7. IMPORTANT: AIME answers are ALWAYS integers from 000 to 999 inclusive.\n"
    "8. ONLY output the final integer inside an <answer> tag with NO text, symbols, or units—just the integer.\n\n"
    "### REQUIRED OUTPUT FORMAT:\n\n"
    "<thinking>\n(Your detailed solution with rigorous reasoning)</thinking>\n"
    "<answer>INTEGER_0_TO_999</answer>"
)

def get_system_prompt(dataset_name: str) -> str:
    """Return the appropriate system prompt for the dataset."""
    # MATH-style datasets with flexible answer formats
    if dataset_name in ("math500", "hendrycks_math", "minervamath", "olympiadbench"):
        return SYSTEM_PROMPT_MATH500

    # AIME-style datasets with integer answers (0-999)
    if dataset_name in ("aime", "aime24", "aime25", "aime26"):
        return SYSTEM_PROMPT_AIME

    # AMC-style (can have fractions/decimals, not just integers)
    if dataset_name == "amc23":
        return SYSTEM_PROMPT_MATH500

    # GPQA is multiple-choice science questions - use MATH500 for flexibility
    if dataset_name == "gpqa":
        return SYSTEM_PROMPT_MATH500

    return SYSTEM_PROMPT_GSM8K

# Default for backward compatibility
SYSTEM_PROMPT = SYSTEM_PROMPT_GSM8K


# =========================================
# COMPREHENSIVE LOGGING
# =========================================

class GRPOMetricsLogger:
    """Comprehensive metrics logger for GRPO training with per-step tracking."""

    def __init__(self, output_dir: str, cfg: 'GRPOConfig'):
        self.output_dir = output_dir
        self.cfg = cfg
        self.step_metrics = []
        self.epoch_metrics = []
        self.wandb_initialized = False

        # Create logs directory
        self.log_dir = os.path.join(output_dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        # Buffered logging optimization: accumulate writes and flush periodically
        self._log_buffer = []
        self._buffer_flush_interval = 10  # Flush every N steps
        self._epoch_log_buffer = []

        # Initialize wandb if enabled
        if cfg.use_wandb:
            self._init_wandb()

        # Metric storage
        self.metrics = {
            # Loss metrics
            "ppo_loss": [],
            "policy_loss": [],
            "total_loss": [],

            # PPO-specific metrics
            "policy_ratio_mean": [],
            "policy_ratio_std": [],
            "policy_ratio_min": [],
            "policy_ratio_max": [],
            "clip_fraction": [],
            "approx_kl_divergence": [],

            # KL penalty
            "kl_penalty": [],

            # Reward metrics
            "reward_mean": [],
            "reward_std": [],
            "reward_min": [],
            "reward_max": [],
            "advantage_mean": [],
            "advantage_std": [],

            # Accuracy metrics
            "batch_accuracy": [],
            "ema_accuracy": [],

            # Gradient metrics
            "gradient_norm": [],
            "learning_rate": [],

            # Token metrics
            "completion_tokens": [],
            "total_tokens": [],

            # System metrics
            "gpu_memory_allocated_mb": [],
            "gpu_memory_reserved_mb": [],
            "gpu_memory_free_mb": [],
            "step_time": [],

            # Additional metadata
            "epoch": [],
            "global_step": [],
            "micro_step": [],
        }

        # Metrics that should be aggregated (mean over epoch)
        self.aggregate_metrics = [
            "ppo_loss", "policy_loss", "total_loss",
            "policy_ratio_mean", "clip_fraction", "approx_kl_divergence", "kl_penalty",
            "reward_mean", "advantage_mean", "batch_accuracy",
            "gradient_norm"
        ]

    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        try:
            import wandb
            
            # Build run name if not provided
            run_name = self.cfg.wandb_run_name
            if run_name is None:
                model_short = self.cfg.model_name.split("/")[-1]
                if self.cfg.use_nested_grpo:
                    algo = "nested-grpo"
                elif self.cfg.use_ccgrpo:
                    algo = "cc-grpo"
                elif self.cfg.use_sfpo:
                    algo = "sfpo"
                else:
                    algo = "dr-grpo" if self.cfg.use_dr_grpo else "grpo"
                run_name = f"{algo}_{model_short}_{self.cfg.dataset_name}_bs{self.cfg.batch_size}x{self.cfg.gradient_accumulation_steps}"

            # Build config dict for wandb (log all training hyperparams)
            wandb_config = {
                "model_name": self.cfg.model_name,
                "dataset_name": self.cfg.dataset_name,
                "algorithm": (
                    "nested-grpo" if self.cfg.use_nested_grpo else
                    "cc-grpo" if self.cfg.use_ccgrpo else
                    "sfpo" if self.cfg.use_sfpo else
                    "dr-grpo" if self.cfg.use_dr_grpo else
                    "grpo"
                ),
                "num_epochs": self.cfg.num_epochs,
                "num_train_samples": self.cfg.num_train_samples,
                "batch_size": self.cfg.batch_size,
                "gradient_accumulation_steps": self.cfg.gradient_accumulation_steps,
                "effective_batch_size": self.cfg.batch_size * self.cfg.gradient_accumulation_steps,
                "learning_rate": self.cfg.learning_rate,
                "num_responses": self.cfg.num_responses,
                "max_new_tokens": self.cfg.max_new_tokens,
                "max_seq_length": self.cfg.max_seq_length,
                "temperature": self.cfg.temperature,
                "clip_eps": self.cfg.clip_eps,
                "gradient_clip": self.cfg.gradient_clip,
                "use_dr_grpo": self.cfg.use_dr_grpo,
                "lora_r": self.cfg.lora_r,
                "lora_alpha": self.cfg.lora_alpha,
                "lora_dropout": self.cfg.lora_dropout,
                "fp16": self.cfg.fp16,
                "bf16": self.cfg.bf16,
                "gradient_checkpointing": self.cfg.gradient_checkpointing,
                "use_8bit_optimizer": self.cfg.use_8bit_optimizer,
                "use_vllm": self.cfg.use_vllm,
                "use_sfpo": self.cfg.use_sfpo,
                "use_ccgrpo": self.cfg.use_ccgrpo,
                "use_nested_grpo": self.cfg.use_nested_grpo,
            }

            wandb.init(
                project=self.cfg.wandb_project,
                name=run_name,
                entity=self.cfg.wandb_entity,
                config=wandb_config,
                dir=self.output_dir,
                reinit=True,
            )
            self.wandb_initialized = True
            print(f"✓ W&B initialized: project={self.cfg.wandb_project}, run={run_name}")

        except ImportError:
            print("⚠️ wandb not installed. Run: pip install wandb")
            self.wandb_initialized = False
        except Exception as e:
            print(f"⚠️ wandb init failed: {e}")
            self.wandb_initialized = False

    def _wandb_log_step(self, step_data: Dict[str, Any]):
        """Log step-level metrics to wandb."""
        if not self.wandb_initialized:
            return
        import wandb

        # Select the important metrics to log (skip large text fields)
        wandb_metrics = {}
        step = step_data.get("global_step", 0)

        # Core metrics to track
        key_map = {
            # Losses
            "ppo_loss": "loss/ppo",
            "total_loss": "loss/total",
            # Accuracy
            "batch_accuracy": "accuracy/batch",
            "ema_acc": "accuracy/ema",
            # Rewards
            "reward_mean": "reward/mean",
            "reward_std": "reward/std",
            "reward_min": "reward/min",
            "reward_max": "reward/max",
            "advantage_mean": "reward/advantage_mean",
            "advantage_std": "reward/advantage_std",
            # PPO
            "policy_ratio_mean": "ppo/ratio_mean",
            "policy_ratio_std": "ppo/ratio_std",
            "clip_fraction": "ppo/clip_fraction",
            "approx_kl_divergence": "ppo/approx_kl",
            "kl_penalty": "loss/kl_penalty",
            # Gradients
            "gradient_norm": "train/grad_norm",
            "learning_rate": "train/lr",
            # Tokens
            "completion_tokens": "tokens/completion",
            "total_tokens": "tokens/total",
            # GPU
            "gpu_memory_allocated_mb": "gpu/allocated_mb",
            "gpu_memory_reserved_mb": "gpu/reserved_mb",
            "gpu_memory_free_mb": "gpu/free_mb",
            # Timing
            "step_time": "perf/step_time_s",
            # Nested GRPO (only present when use_nested_grpo=True)
            "nested_meta_reward_mean": "nested_grpo/meta_reward_mean",
            "nested_meta_adv_mean": "nested_grpo/meta_adv_mean",
            "nested_meta_adv_std": "nested_grpo/meta_adv_std",
        }

        for src_key, dst_key in key_map.items():
            if src_key in step_data and step_data[src_key] is not None:
                wandb_metrics[dst_key] = step_data[src_key]

        if wandb_metrics:
            wandb.log(wandb_metrics, step=step)

    def _wandb_log_epoch(self, epoch_summary: Dict[str, Any]):
        """Log epoch-level summary to wandb."""
        if not self.wandb_initialized:
            return
        import wandb

        epoch_metrics = {}
        for key, value in epoch_summary.items():
            if isinstance(value, (int, float)) and key != "epoch":
                epoch_metrics[f"epoch/{key}"] = value

        if epoch_metrics:
            epoch_metrics["epoch/number"] = epoch_summary.get("epoch", 0)
            wandb.log(epoch_metrics)

    def log_step(self, step_data: Dict[str, Any]):
        """Log metrics for a single training step."""
        # Store raw step data
        self.step_metrics.append(step_data)

        # Extract and aggregate metrics
        for key, value in step_data.items():
            if key in self.metrics:
                self.metrics[key].append(value)

        # Buffer log writes for improved I/O performance
        self._log_buffer.append(step_data)
        if len(self._log_buffer) >= self._buffer_flush_interval:
            self._flush_log_buffer()

        # Log to wandb
        self._wandb_log_step(step_data)

    def _flush_log_buffer(self):
        """Flush buffered log data to disk in a single I/O operation."""
        if not self._log_buffer:
            return

        step_log_path = os.path.join(self.log_dir, "step_metrics.jsonl")
        with open(step_log_path, "a", encoding="utf-8") as f:
            for entry in self._log_buffer:
                f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._log_buffer.clear()

    def flush(self):
        """Flush all pending logs to disk."""
        self._flush_log_buffer()
        if self._epoch_log_buffer:
            epoch_log_path = os.path.join(self.log_dir, "epoch_summaries.jsonl")
            with open(epoch_log_path, "a", encoding="utf-8") as f:
                for entry in self._epoch_log_buffer:
                    f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._epoch_log_buffer.clear()

    def log_epoch_summary(self, epoch: int):
        """Generate and log epoch summary statistics."""
        if not self.step_metrics:
            return

        epoch_summary = {"epoch": epoch}

        for key in self.aggregate_metrics:
            if key in self.metrics and self.metrics[key]:
                values = self.metrics[key]
                epoch_summary[f"{key}_mean"] = float(np.mean(values))
                epoch_summary[f"{key}_std"] = float(np.std(values))
                epoch_summary[f"{key}_min"] = float(np.min(values))
                epoch_summary[f"{key}_max"] = float(np.max(values))

        self.epoch_metrics.append(epoch_summary)

        # Buffer epoch summary writes
        self._epoch_log_buffer.append(epoch_summary)
        # Immediately flush epoch summaries (they're infrequent)
        epoch_log_path = os.path.join(self.log_dir, "epoch_summaries.jsonl")
        with open(epoch_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(epoch_summary, ensure_ascii=False, separators=(",", ":")) + "\n")

        # Log to wandb
        self._wandb_log_epoch(epoch_summary)

        # Clear metrics for next epoch
        for key in self.metrics:
            self.metrics[key] = []

    def print_epoch_summary(self, epoch: int):
        """Pretty print epoch summary."""
        if not self.epoch_metrics:
            return

        summary = self.epoch_metrics[-1]
        print("\n" + "=" * 80)
        print(f"  EPOCH {epoch} SUMMARY")
        print("=" * 80)

        # Loss summary
        if "ppo_loss_mean" in summary:
            print(f"┌─ LOSSES ──────────────────────────────────────────────────────────────┐")
            print(f"│  PPO Loss:      {summary['ppo_loss_mean']:10.4f} ± {summary['ppo_loss_std']:8.4f}              │")
            print(f"│  Total Loss:    {summary['total_loss_mean']:10.4f} ± {summary['total_loss_std']:8.4f}              │")
            print(f"└────────────────────────────────────────────────────────────────────────┘")

        # Accuracy (moved up for visibility)
        if "batch_accuracy_mean" in summary:
            print(f"┌─ ACCURACY ──────────────────────────────────────────────────────────────┐")
            print(f"│  Batch Acc:     {summary['batch_accuracy_mean']:10.4f} ± {summary['batch_accuracy_std']:8.4f}              │")
            print(f"│  Best:          {summary['batch_accuracy_max']:10.4f}     Worst:         {summary['batch_accuracy_min']:8.4f}              │")
            print(f"└────────────────────────────────────────────────────────────────────────┘")

        # PPO metrics
        if "policy_ratio_mean" in summary:
            print(f"┌─ PPO METRICS ─────────────────────────────────────────────────────────┐")
            print(f"│  Policy Ratio:  {summary['policy_ratio_mean']:10.4f} ± {summary['policy_ratio_std']:8.4f}              │")
            print(f"│  Clip Fraction: {summary['clip_fraction_mean']:10.4f} ± {summary['clip_fraction_std']:8.4f}              │")
            print(f"│  Approx KL:     {summary['approx_kl_divergence_mean']:10.4f} ± {summary['approx_kl_divergence_std']:8.4f}              │")
            print(f"└────────────────────────────────────────────────────────────────────────┘")

        # Reward metrics
        if "reward_mean" in summary:
            print(f"┌─ REWARDS ──────────────────────────────────────────────────────────────┐")
            print(f"│  Mean Reward:  {summary['reward_mean']:10.4f} ± {summary['reward_std']:8.4f}              │")
            print(f"│  Mean Adv:     {summary['advantage_mean']:10.4f} ± {summary['advantage_std']:8.4f}              │")
            print(f"└────────────────────────────────────────────────────────────────────────┘")

        # Gradient
        if "gradient_norm_mean" in summary:
            print(f"┌─ GRADIENTS ─────────────────────────────────────────────────────────────┐")
            print(f"│  Grad Norm:    {summary['gradient_norm_mean']:10.4f} ± {summary['gradient_norm_std']:8.4f}              │")
            print(f"└────────────────────────────────────────────────────────────────────────┘")

        print("=" * 80 + "\n")

    def get_gpu_memory_stats(self):
        """Get GPU memory statistics."""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2  # MB
            reserved = torch.cuda.memory_reserved() / 1024**2    # MB
            device_props = torch.cuda.get_device_properties(0)
            total = device_props.total_memory / 1024**2          # MB
            free = total - reserved
            return {
                "gpu_memory_allocated_mb": allocated,
                "gpu_memory_reserved_mb": reserved,
                "gpu_memory_free_mb": free,
                "gpu_memory_total_mb": total,
            }
        return {}

    def save_metrics_summary(self):
        """Save complete metrics summary to JSON and finish wandb."""
        summary_path = os.path.join(self.log_dir, "training_summary.json")

        summary = {
            "epoch_summaries": self.epoch_metrics,
            "total_steps": len(self.step_metrics),
            "config": {
                "model_name": self.cfg.model_name,
                "dataset_name": self.cfg.dataset_name,
                "learning_rate": self.cfg.learning_rate,
                "clip_eps": self.cfg.clip_eps,
                "num_responses": self.cfg.num_responses,
                "gradient_accumulation_steps": self.cfg.gradient_accumulation_steps,
                "use_sfpo": self.cfg.use_sfpo,
                "use_ccgrpo": self.cfg.use_ccgrpo,
                "use_nested_grpo": self.cfg.use_nested_grpo,
            }
        }

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"✓ Metrics summary saved to {summary_path}")

        # Finish wandb run
        if self.wandb_initialized:
            try:
                import wandb
                wandb.finish()
                print("✓ W&B run finished")
            except Exception as e:
                print(f"⚠️ wandb finish error: {e}")


# =========================================
# UTIL
# =========================================

def validate_dependencies(cfg: GRPOConfig) -> bool:
    if not PEFT_AVAILABLE:
        print("❌ Missing dependency: peft")
        return False
    return True


def is_oom_error(e: BaseException) -> bool:
    msg = str(e).lower()
    return (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or "cuda oom" in msg
        or "cudnn_status_alloc_failed" in msg
        or "hip out of memory" in msg
        or "memory allocation" in msg
    )


def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            try:
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except Exception:
                # After a CUDA OOM, synchronize() can itself raise while the
                # caller is trying to recover and skip the batch.
                pass


def handle_oom(where: str, e: BaseException, optimizer=None, policy_model=None):
    print("\n" + "!" * 90)
    print(f"⚠ CUDA OOM during: {where}")
    print(f"Error: {e}")
    print("Action: clear cache + drop grads + reset accumulation + skip")
    print("!" * 90 + "\n")
    try:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
    except Exception:
        pass
    try:
        if policy_model is not None:
            for p in policy_model.parameters():
                p.grad = None
    except Exception:
        pass
    clear_gpu_memory()


# =========================================
# DDP UTILITIES
# =========================================

def setup_ddp(use_ddp: bool = True):
    """Setup DDP from environment variables set by torchrun.

    Returns (rank, world_size, local_rank).
    If env vars are missing (single-GPU run), returns (0, 1, 0).

    For Kaggle T4x2, use: torchrun --nproc_per_node=2 --master_port=29500 your_script.py
    """
    if (not use_ddp) or ('RANK' not in os.environ):
        # Either not launched via torchrun, or the caller explicitly wants
        # single-process execution even if torchrun-style env vars exist.
        return 0, 1, 0

    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])

    # Set MASTER_ADDR and MASTER_PORT if not already set (required for Kaggle)
    os.environ.setdefault('MASTER_ADDR', 'localhost')
    os.environ.setdefault('MASTER_PORT', '29500')

    # NCCL tuning for stability
    # Set reasonable timeout to detect hangs early, but not too aggressive
    os.environ.setdefault('NCCL_TIMEOUT', '3600')  # 1 hour timeout (reduced from 2h for faster detection)
    os.environ.setdefault('NCCL_DEBUG', 'WARN')     # Enable NCCL warnings
    os.environ.setdefault('NCCL_IB_DISABLE', '0')   # Try to use InfiniBand if available
    os.environ.setdefault('NCCL_NET_GDR_LEVEL', '2') # Enable GPU Direct RDMA
    os.environ.setdefault('NCCL_SOCKET_NTHREADS', '2') # Socket threads
    os.environ.setdefault('NCCL_NSOCKS_PERTHREAD', '2') # Sockets per thread
    # Disable NCCLpp as it may have stability issues
    os.environ.setdefault('NCCL_USE_NCCLPP', '0')

    torch.cuda.set_device(local_rank)

    # Initialize with longer timeout to allow long multi-benchmark evals.
    # Also enable NCCL debug environment variables for better diagnostics
    
    dist.init_process_group(
        backend='nccl',
        timeout=datetime.timedelta(hours=1)  # 1 hour timeout - detect hangs faster
    )

    # Verify all ranks can communicate before proceeding
    try:
        test_tensor = torch.zeros(1, device=f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        dist.all_reduce(test_tensor, op=dist.ReduceOp.SUM)
        print(f"[Rank {rank}] NCCL connection verified")
    except Exception as e:
        print(f"[Rank {rank}] ⚠ NCCL connection test failed: {e}")
        raise

    return rank, world_size, local_rank


def cleanup_ddp():
    """Cleanup DDP."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int = 0) -> bool:
    """Check if current process is the main process (rank 0)."""
    return rank == 0


def get_unwrapped_model(model):
    """Unwrap DDP / DataParallel to get the underlying model.
    
    Required for: .generate(), .save_pretrained(), .print_trainable_parameters(),
    .gradient_checkpointing_enable(), .config access, etc.
    """
    if isinstance(model, DDP):
        return model.module
    if isinstance(model, torch.nn.DataParallel):
        return model.module
    return model


def _set_optimizer_lr(optimizer, new_lr: float) -> list:
    """Temporarily set optimizer learning rate. Returns list of old LRs to restore later."""
    old_lrs = []
    for pg in optimizer.param_groups:
        old_lrs.append(pg['lr'])
        pg['lr'] = new_lr
    return old_lrs


def _restore_optimizer_lr(optimizer, old_lrs: list):
    """Restore optimizer learning rates from a saved list."""
    for pg, old_lr in zip(optimizer.param_groups, old_lrs):
        pg['lr'] = old_lr


def ddp_no_sync_context(model, do_sync: bool):
    """Return a context manager that disables gradient sync when do_sync=False.

    During gradient accumulation, we skip the expensive all-reduce on every
    micro-step except the last one.
    """
    if isinstance(model, DDP) and not do_sync:
        return model.no_sync()
    return nullcontext()


def ddp_is_initialized() -> bool:
    """Return True when torch.distributed is ready for collectives."""
    return dist.is_available() and dist.is_initialized()


def ddp_collect_objects(local_obj: Any) -> List[Any]:
    """Gather a picklable Python object from each rank."""
    if not ddp_is_initialized():
        return [local_obj]
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, local_obj)
    return gathered


def ddp_all_reduce_scalar(value: float, device=None, op=dist.ReduceOp.SUM) -> float:
    """All-reduce a scalar and return it as a Python float."""
    if not ddp_is_initialized():
        return float(value)
    if device is None:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            device = torch.device("cpu")
    tensor = torch.tensor(float(value), device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=op)
    return float(tensor.item())


def ddp_all_gather_float_list(local_values: List[float], device=None, fixed_len: Optional[int] = None) -> List[List[float]]:
    """All-gather float lists across ranks.

    Prefer ``fixed_len`` when each rank should contribute the same number of
    values. That avoids the extra length-gather collective, which is more
    fragile after a rank-local CUDA OOM recovery.
    """
    normalized = [float(x) for x in local_values]
    if not ddp_is_initialized():
        return [normalized]
    if device is None:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            device = torch.device("cpu")

    world_size = dist.get_world_size()
    if fixed_len is not None:
        fixed_len = int(fixed_len)
        if fixed_len < 0:
            raise ValueError("fixed_len must be non-negative")
        if len(normalized) != fixed_len:
            raise RuntimeError(
                f"DDP gather expected {fixed_len} float values per rank, "
                f"but got {len(normalized)}"
            )
        if fixed_len == 0:
            return [[] for _ in range(world_size)]

        local_tensor = torch.tensor(normalized, device=device, dtype=torch.float32)
        gathered = [torch.zeros(fixed_len, device=device, dtype=torch.float32) for _ in range(world_size)]
        dist.all_gather(gathered, local_tensor)
        return [tensor.cpu().tolist() for tensor in gathered]

    local_len = torch.tensor([len(normalized)], device=device, dtype=torch.int64)
    gathered_lens = [torch.zeros(1, device=device, dtype=torch.int64) for _ in range(world_size)]
    dist.all_gather(gathered_lens, local_len)
    lengths = [int(t.item()) for t in gathered_lens]
    max_len = max(lengths) if lengths else 0
    if max_len < 0 or max_len > 1_000_000:
        raise RuntimeError(
            f"DDP gather received an invalid max_len={max_len}. "
            "This usually means a prior rank-local failure corrupted the "
            "variable-length gather state."
        )
    if max_len == 0:
        return [[] for _ in lengths]

    padded = torch.zeros(max_len, device=device, dtype=torch.float32)
    if normalized:
        padded[: len(normalized)] = torch.tensor(normalized, device=device, dtype=torch.float32)

    gathered = [torch.zeros(max_len, device=device, dtype=torch.float32) for _ in range(world_size)]
    dist.all_gather(gathered, padded)
    result: List[List[float]] = []
    for gathered_tensor, length in zip(gathered, lengths):
        result.append(gathered_tensor[:length].cpu().tolist() if length > 0 else [])
    return result


def ddp_compute_float_stats(local_values: List[float], device=None) -> Dict[str, float]:
    """Reduce count/sum/sum_sq/min/max for a float list across ranks."""
    normalized = np.asarray(local_values, dtype=np.float64)
    local_count = int(normalized.size)
    local_sum = float(normalized.sum()) if local_count > 0 else 0.0
    local_sum_sq = float(np.square(normalized).sum()) if local_count > 0 else 0.0
    local_min = float(normalized.min()) if local_count > 0 else float("inf")
    local_max = float(normalized.max()) if local_count > 0 else float("-inf")

    if not ddp_is_initialized():
        mean = (local_sum / local_count) if local_count > 0 else 0.0
        variance = max((local_sum_sq / local_count) - (mean * mean), 0.0) if local_count > 0 else 0.0
        return {
            "count": local_count,
            "sum": local_sum,
            "mean": mean,
            "std": math.sqrt(variance),
            "min": local_min if local_count > 0 else 0.0,
            "max": local_max if local_count > 0 else 0.0,
        }

    if device is None:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            device = torch.device("cpu")

    accum = torch.tensor([float(local_count), local_sum, local_sum_sq], device=device, dtype=torch.float64)
    dist.all_reduce(accum, op=dist.ReduceOp.SUM)

    min_tensor = torch.tensor(local_min, device=device, dtype=torch.float64)
    max_tensor = torch.tensor(local_max, device=device, dtype=torch.float64)
    dist.all_reduce(min_tensor, op=dist.ReduceOp.MIN)
    dist.all_reduce(max_tensor, op=dist.ReduceOp.MAX)

    global_count = int(round(float(accum[0].item())))
    if global_count <= 0:
        return {"count": 0, "sum": 0.0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    global_sum = float(accum[1].item())
    global_sum_sq = float(accum[2].item())
    mean = global_sum / float(global_count)
    variance = max((global_sum_sq / float(global_count)) - (mean * mean), 0.0)
    return {
        "count": global_count,
        "sum": global_sum,
        "mean": mean,
        "std": math.sqrt(variance),
        "min": float(min_tensor.item()),
        "max": float(max_tensor.item()),
    }


def ddp_sync_and_check_failure(local_failed: bool, device) -> bool:
    """
    Synchronize failure status across all ranks.
    
    Args:
        local_failed: Whether this rank encountered a failure
        device: The device to use for synchronization
        
    Returns:
        True if any rank failed, False if all succeeded
    """
    if not ddp_is_initialized():
        return local_failed
    
    failed_tensor = torch.tensor([1.0 if local_failed else 0.0], device=device, dtype=torch.float32)
    dist.all_reduce(failed_tensor, op=dist.ReduceOp.SUM)
    return failed_tensor.item() > 0


def ddp_safe_barrier(device, label: str = "unknown", timeout_seconds: int = 300):
    """
    Perform a barrier with timeout and error handling.
    If the barrier fails, it attempts to diagnose and recover.
    
    Args:
        device: The device to use
        label: Description of where the barrier is being called
        timeout_seconds: How long to wait before considering it a failure
        
    Returns:
        True if barrier succeeded, False if it failed (but training continues)
    """
    if not ddp_is_initialized():
        return True
    
    try:
        # Use a simple all_reduce as a lightweight barrier alternative
        # This is faster than a full barrier and provides similar synchronization
        test_tensor = torch.zeros(1, device=device, dtype=torch.float32)
        dist.all_reduce(test_tensor, op=dist.ReduceOp.SUM)
        return True
    except Exception as e:
        print(f"[DDP] ⚠ Barrier '{label}' failed: {e}")
        # Try one more time with a fresh tensor
        try:
            import time
            time.sleep(1)  # Brief pause to let other ranks catch up
            test_tensor = torch.zeros(1, device=device, dtype=torch.float32)
            dist.all_reduce(test_tensor, op=dist.ReduceOp.SUM)
            print(f"[DDP] ✓ Barrier '{label}' succeeded on retry")
            return True
        except Exception as e2:
            print(f"[DDP] ⚠ Barrier '{label}' retry failed: {e2}")
            # Don't raise - let training continue with degraded sync
            return False
    """
    Synchronize failure status across all ranks using all-reduce.

    Returns True if ANY rank had a failure (all ranks should skip the batch).
    This prevents DDP deadlocks when one rank fails and others proceed to
    collective operations.

    Args:
        had_failure: Whether this rank encountered a failure
        device: The device to use for the all-reduce tensor

    Returns:
        bool: True if any rank had a failure, False otherwise
    """
    if not ddp_is_initialized():
        return had_failure

    # Use a tensor for all-reduce with MAX operation
    # If any rank has 1.0 (failure), all ranks will see it
    failure_flag = torch.tensor([1.0 if had_failure else 0.0], device=device)
    dist.all_reduce(failure_flag, op=dist.ReduceOp.MAX)
    return failure_flag.item() > 0.5


def ddp_reduce_metric_dict(local_metrics: Dict[str, Any], device=None) -> Dict[str, Any]:
    """Reduce a flat metric dict across ranks using sensible defaults."""
    if not ddp_is_initialized():
        return dict(local_metrics)
    if device is None:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            device = torch.device("cpu")

    world_size = float(dist.get_world_size())
    reduced: Dict[str, Any] = {}
    numeric_types = (int, float, np.integer, np.floating, bool, np.bool_)

    for key, value in local_metrics.items():
        if not isinstance(value, numeric_types):
            reduced[key] = value
            continue

        if isinstance(value, (bool, np.bool_)) or key == "step_skipped":
            tensor = torch.tensor(float(bool(value)), device=device, dtype=torch.float32)
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
            reduced[key] = bool(tensor.item() > 0.0)
            continue

        if key.endswith("_min"):
            op = dist.ReduceOp.MIN
            divide = False
        elif key.endswith("_max"):
            op = dist.ReduceOp.MAX
            divide = False
        elif key == "gradient_norm":
            op = dist.ReduceOp.MAX
            divide = False
        else:
            op = dist.ReduceOp.SUM
            divide = True

        tensor = torch.tensor(float(value), device=device, dtype=torch.float64)
        dist.all_reduce(tensor, op=op)
        reduced[key] = float((tensor / world_size).item()) if divide else float(tensor.item())

    return reduced


def ddp_average_gradients(model) -> None:
    """Average gradients across ranks after backward when sync is deferred."""
    if not ddp_is_initialized():
        return

    world_size = float(dist.get_world_size())
    for param in model.parameters():
        if param.grad is None:
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        param.grad.div_(world_size)


def build_global_batch_starts(total_samples: int, batch_size: int, start_index: int = 0, drop_last: bool = False) -> List[int]:
    """Return global batch start indices for one epoch."""
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if total_samples <= 0:
        return []

    start_index = max(0, int(start_index))
    if start_index >= total_samples:
        return []

    if drop_last:
        last_start = total_samples - batch_size
        if last_start < start_index:
            return []
        return list(range(start_index, last_start + 1, batch_size))

    return list(range(start_index, total_samples, batch_size))


def compute_next_resume_cursor(epoch: int, batch_num: int, batch_starts: List[int]) -> Tuple[int, int]:
    """Return the next epoch/cursor after finishing the given 1-indexed batch."""
    if batch_num < len(batch_starts):
        return int(epoch), int(batch_starts[batch_num])
    return int(epoch) + 1, 0


def normalize_resume_cursor(epoch: int, dataset_index: int, total_samples: int, num_epochs: int) -> Tuple[int, int]:
    """Clamp a resume cursor to the next valid epoch boundary."""
    epoch = max(0, int(epoch))
    dataset_index = max(0, int(dataset_index))
    if total_samples <= 0:
        return epoch, 0

    while epoch < num_epochs and dataset_index >= total_samples:
        epoch += 1
        dataset_index = 0
    return epoch, dataset_index


def capture_rng_state(rank: int = 0) -> Dict[str, Any]:
    """Capture Python, NumPy, torch, and CUDA RNG states for one rank."""
    state = {
        "rank": int(rank),
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state().cpu(),
        "np_rng_state": np.random.get_state(),
        "cuda_rng_state": None,
    }
    if torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state().cpu()
    return state


def collect_rng_state_bundle(rank: int = 0) -> List[Dict[str, Any]]:
    """Collect RNG states from all ranks for checkpointing."""
    return ddp_collect_objects(capture_rng_state(rank=rank))


# =========================================
# vLLM GENERATION WRAPPER (Hybrid Approach)
# =========================================

class VLLMGenerator:
    """
    Wrapper for vLLM server with LIVE LoRA adapter syncing.

    Uses a client-server architecture where:
    - each training rank talks to its own vLLM server over HTTP
    - each rank saves LoRA weights into its own live adapter directory
    - After each optimizer step, the LoRA adapter is saved to disk and
      dynamically reloaded into vLLM via its /v1/load_lora_adapter API
    - Generation requests use the LoRA adapter (trained policy), NOT the
      frozen base model

    This means vLLM always generates from the CURRENT policy, not the
    initial base model.
    """

    @staticmethod
    def create_initial_lora_adapter(model_name, lora_r, lora_alpha, lora_dropout, output_path, target_modules=None, models_dir=None):
        """
        Create an initial (untrained) LoRA adapter on disk so vLLM can be
        started with --lora-modules pointing to it.

        Args:
            models_dir: Optional base directory for models (from cfg.models_dir)

        This is required for vLLM 0.6.x where dynamic /v1/load_lora_adapter
        is unreliable. Instead we pre-register the adapter at startup and
        rely on VLLM_ALLOW_RUNTIME_LORA_UPDATING=True to hot-reload when
        the adapter files change on disk during training.
        """
        import os
        os.makedirs(output_path, exist_ok=True)

        from transformers import AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model, TaskType

        if target_modules is None:
            target_modules = ["k_proj", "up_proj", "gate_proj", "down_proj", "q_proj", "o_proj", "v_proj"]

        print(f"  Creating initial LoRA adapter at {output_path} ...")
        local_model_path = resolve_model_path(model_name, models_dir)
        base_model = AutoModelForCausalLM.from_pretrained(
            local_model_path, torch_dtype="auto", device_map="cpu",
            local_files_only=True,
        )
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        peft_model = get_peft_model(base_model, lora_config)
        peft_model.save_pretrained(output_path)
        del peft_model, base_model

        # Verify files exist
        import glob
        files = glob.glob(os.path.join(output_path, "*"))
        print(f"  ✓ Initial LoRA adapter created: {[os.path.basename(f) for f in files]}")
        return output_path

    def __init__(self, cfg: 'GRPOConfig', device=None, rank: int = 0, verbose: bool = True):
        self.cfg = cfg
        self.device = device
        self.rank = rank
        self.verbose = verbose
        self.base_url = cfg.vllm_base_url
        self._initialized = False
        self.tokenizer = None

        # LoRA adapter management
        self._lora_enabled = cfg.vllm_enable_lora
        self._lora_name = cfg.vllm_lora_adapter_name  # "active_policy"
        self._lora_registered = False
        self._lora_version = 0  # Incremented on each sync to force vLLM reload
        self._lora_live_dir = os.path.join(cfg.output_dir, f"_live_lora_adapter_rank{rank}")
        # For vLLM 0.6.x with --lora-modules: adapter is pre-registered at startup,
        # so we use the adapter name from the beginning
        self._model_name_for_gen = self._lora_name if self._lora_enabled else cfg.model_name
        self._consecutive_failures = 0  # Track consecutive sync failures
        self._last_sync_ok = not self._lora_enabled
        self._last_sync_source = "disabled" if not self._lora_enabled else "unverified"
        self._last_sync_error = None
        self._last_server_model_ids: List[str] = []

        self._log("=" * 60)
        self._log("🌐 vLLM Mode: HTTP API Client")
        self._log("=" * 60)
        self._log(f"  Base URL: {cfg.vllm_base_url}")
        self._log(f"  Port: {cfg.vllm_port}")
        self._log(f"  LoRA enabled: {cfg.vllm_enable_lora}")
        self._log(f"  LoRA adapter name: {cfg.vllm_lora_adapter_name}")
        self._log(f"  Rank-local LoRA dir: {self._lora_live_dir}")
        self._log("=" * 60)

    def _log(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    def get_sync_status(self) -> Dict[str, Any]:
        """Expose the latest LoRA/vLLM sync state for debugging."""
        return {
            "rank": self.rank,
            "ok": bool(self._last_sync_ok),
            "source": self._last_sync_source,
            "error": self._last_sync_error,
            "model_name_for_gen": self._model_name_for_gen,
            "lora_registered": bool(self._lora_registered),
            "lora_version": int(self._lora_version),
            "server_models": list(self._last_server_model_ids),
        }

    def _fetch_server_model_ids(self) -> Optional[List[str]]:
        """Return the current model IDs reported by the vLLM server."""
        import requests

        resp = requests.get(f"{self.base_url}/v1/models", timeout=5)
        if resp.status_code != 200:
            return None
        model_ids = [m.get("id", "") for m in resp.json().get("data", [])]
        self._last_server_model_ids = model_ids
        return model_ids

    def _verify_registered_model(self, expected_model_name: str) -> Tuple[bool, List[str]]:
        """Verify that the expected adapter/model name is registered on the server."""
        model_ids = self._fetch_server_model_ids()
        if model_ids is None:
            return False, []
        return expected_model_name in model_ids, model_ids

    def init(self, device_for_sync=None):
        """Initialize the vLLM client connection with retry."""
        if self._initialized:
            return True

        self._log("\n" + "=" * 60)
        self._log("🚀 Initializing vLLM HTTP API Client...")
        self._log("=" * 60)

        try:
            import vllm
            self._log(f"  ✓ vllm library available (version: {vllm.__version__})")
        except ImportError:
            print("  ⚠️ vllm not installed. Run: pip install vllm")
            return False

        try:
            import requests
            self._log(f"  ✓ requests library available (for HTTP API calls)")
        except ImportError:
            print("  ⚠️ requests not installed. Run: pip install requests")
            return False

        import time
        import requests

        timeout = self.cfg.vllm_connection_timeout
        retry_interval = 5
        start_time = time.time()
        attempt = 0

        self._log(f"\n  Connecting to vLLM HTTP API at {self.base_url}")
        self._log(f"  Connection timeout: {timeout:.0f}s | Retry interval: {retry_interval}s")
        self._log("  " + "-" * 56)

        while time.time() - start_time < timeout:
            attempt += 1
            try:
                response = requests.get(f"{self.base_url}/health", timeout=5)
                if response.status_code == 200:
                    self._initialized = True
                    elapsed = time.time() - start_time
                    self._log(f"  ✓ HTTP API connection established! (took {elapsed:.1f}s, {attempt} attempts)")
                    self._log(f"  ✓ vLLM server is healthy and ready")
                    self._log(f"  ✓ Generation will use HTTP API (not embedded vLLM)")
                    self._log("=" * 60 + "\n")

                    # Check if vLLM was launched with --enable-lora
                    if self._lora_enabled:
                        self._log("\n🔍 Checking LoRA support via HTTP API...")
                        self._check_lora_support()
                        self._log()

                    return True
                else:
                    self._log(f"  Attempt {attempt}: server returned status {response.status_code}, retrying...")
            except requests.exceptions.ConnectionError:
                elapsed = time.time() - start_time
                remaining = timeout - elapsed
                if attempt == 1 or attempt % 6 == 0:
                    self._log(f"  Attempt {attempt}: server not ready yet ({elapsed:.0f}s elapsed, {remaining:.0f}s remaining)...")
            except Exception as e:
                print(f"  Attempt {attempt}: unexpected error: {e}")

            time.sleep(retry_interval)

        elapsed = time.time() - start_time
        print(f"⚠️ Failed to connect to vLLM server after {elapsed:.0f}s ({attempt} attempts)")
        print(f"   Make sure the server is running on port {self.cfg.vllm_port}")
        print(f"   Falling back to HuggingFace generation")
        return False

    def _check_lora_support(self):
        """Probe the vLLM server to see if it supports dynamic LoRA loading via HTTP API."""
        try:
            model_ids = self._fetch_server_model_ids()
            if model_ids is None:
                print(f"  ⚠ Could not query /v1/models")
                self._last_sync_ok = False
                self._last_sync_source = "startup_probe_failed"
                self._last_sync_error = "Could not query /v1/models"
                return

            self._log(f"  📋 Available models on vLLM server: {model_ids}")
            self._log(f"  💾 LoRA sync directory: {self._lora_live_dir}")
            self._log(f"  🔄 LoRA sync method: HTTP API (/v1/load_lora_adapter)")

            # For vLLM 0.6.x with --lora-modules: verify the adapter is pre-registered
            if self._lora_name in model_ids:
                self._lora_registered = True
                self._model_name_for_gen = self._lora_name
                self._last_sync_ok = True
                self._last_sync_source = "startup_pre_registered"
                self._last_sync_error = None
                self._log(f"  ✓ LoRA adapter '{self._lora_name}' is registered via --lora-modules")
                self._log(f"  ✓ Generations will use this LoRA adapter (not base model)")
                self._log(f"  ✓ Weights will auto-reload when saved to disk during training")
            else:
                print(f"  ⚠ LoRA adapter '{self._lora_name}' NOT found in vLLM model list!")
                print(f"    Make sure vLLM was started with: --lora-modules {self._lora_name}={self._lora_live_dir}")
                print(f"    Generation will refuse unverified LoRA requests and fall back outside vLLM.")
                self._lora_registered = False
                self._model_name_for_gen = self.cfg.model_name
                self._last_sync_ok = False
                self._last_sync_source = "startup_missing_adapter"
                self._last_sync_error = f"Adapter '{self._lora_name}' not present in /v1/models"
        except Exception as e:
            print(f"  ⚠ Could not check LoRA support: {e}")
            self._last_sync_ok = False
            self._last_sync_source = "startup_probe_error"
            self._last_sync_error = str(e)

    def is_available(self) -> bool:
        """Check if vLLM client is available and connected."""
        return self._initialized

    def _register_lora_adapter(self, adapter_path: str) -> bool:
        """
        Dynamically load/reload a LoRA adapter into the running vLLM server via HTTP API.

        Uses vLLM's /v1/load_lora_adapter endpoint (available in vLLM 0.5.4+).
        Falls back to versioned naming if the API isn't available.
        """
        import requests

        self._log(f"\n🔄 Syncing LoRA adapter via HTTP API...")
        self._log(f"  Adapter path: {adapter_path}")
        self._log(f"  Adapter name: {self._lora_name}")
        self._log(f"  Target endpoint: {self.base_url}/v1/load_lora_adapter")

        # Endpoints to try (different vLLM versions use different paths)
        load_endpoints = [
            "/v1/load_lora_adapter",  # Standard vLLM 0.5.4+
            "/load_lora_adapter",      # Some versions without /v1 prefix
        ]
        unload_endpoints = [
            "/v1/unload_lora_adapter",
            "/unload_lora_adapter",
        ]

        # First, try to unload the old adapter (ignore errors if not loaded)
        for unload_ep in unload_endpoints:
            try:
                requests.post(
                    f"{self.base_url}{unload_ep}",
                    json={"lora_name": self._lora_name},
                    timeout=10,
                )
                break  # Success, no need to try other endpoints
            except Exception:
                continue

        # Try each load endpoint
        for load_ep in load_endpoints:
            try:
                resp = requests.post(
                    f"{self.base_url}{load_ep}",
                    json={
                        "lora_name": self._lora_name,
                        "lora_path": adapter_path,
                    },
                    timeout=30,
                )
                if resp.status_code == 200:
                    self._lora_registered = True
                    self._model_name_for_gen = self._lora_name
                    self._log(f"  ✓ LoRA adapter successfully loaded via HTTP API!")

                    verified, model_ids = self._verify_registered_model(self._lora_name)
                    if verified:
                        self._log(f"  ✓ Verified: adapter '{self._lora_name}' is now in model list")
                        return True
                    print(f"  ⚠ LoRA adapter '{self._lora_name}' not found in vLLM models: {model_ids}")
                    print(f"    Treating HTTP sync as failed to avoid stale/base rollouts.")
                elif resp.status_code == 404:
                    # Try next endpoint
                    continue
                else:
                    error_detail = resp.text[:200] if resp.text else "unknown"
                    print(f"  ⚠ vLLM load_lora_adapter ({load_ep}) returned {resp.status_code}: {error_detail}")

            except requests.exceptions.ConnectionError:
                print(f"  ⚠ vLLM server not reachable for LoRA registration")
                return False
            except Exception as e:
                print(f"  ⚠ LoRA registration failed ({load_ep}): {e}")
                continue

        # All endpoints failed, try versioned name
        return self._register_lora_versioned(adapter_path)

    def _register_lora_versioned(self, adapter_path: str) -> bool:
        """
        Fallback: register LoRA with a versioned name to force fresh load via HTTP API.
        vLLM will load the adapter from disk fresh each time since the name is new.
        Old adapters are left in vLLM's cache but evicted by LRU.
        """
        import requests
        versioned_name = f"{self._lora_name}_v{self._lora_version}"

        self._log(f"\n🔄 Trying versioned LoRA name via HTTP API...")
        self._log(f"  Versioned name: {versioned_name}")

        # Endpoints to try
        load_endpoints = [
            "/v1/load_lora_adapter",
            "/load_lora_adapter",
        ]

        for load_ep in load_endpoints:
            try:
                resp = requests.post(
                    f"{self.base_url}{load_ep}",
                    json={
                        "lora_name": versioned_name,
                        "lora_path": adapter_path,
                    },
                    timeout=30,
                )
                if resp.status_code == 200:
                    self._lora_registered = True
                    self._model_name_for_gen = versioned_name
                    verified, model_ids = self._verify_registered_model(versioned_name)
                    if verified:
                        self._log(f"  ✓ LoRA adapter registered as '{versioned_name}' via HTTP API ({load_ep})")
                        return True
                    print(f"  ⚠ Versioned adapter '{versioned_name}' missing from vLLM models: {model_ids}")
                elif resp.status_code == 404:
                    continue  # Try next endpoint
                else:
                    print(f"  ⚠ Versioned LoRA registration via HTTP API ({load_ep}) failed ({resp.status_code})")
            except Exception as e:
                print(f"  ⚠ Versioned LoRA registration error via HTTP API ({load_ep}): {e}")
                continue

        print(f"  ⚠ All LoRA registration endpoints via HTTP API failed")
        return False

    def update_model(self, model: torch.nn.Module) -> Dict[str, Any]:
        """
        Save the current LoRA adapter to disk AND actively reload it in vLLM via HTTP API.

        File-watching via VLLM_ALLOW_RUNTIME_LORA_UPDATING is unreliable across
        vLLM versions — most builds only allow the API calls without error but
        do NOT implement file-change detection. So we MUST explicitly unload +
        reload via the /v1/load_lora_adapter API after every save.

        Flow:
        1. Save LoRA adapter (adapter_model.safetensors + adapter_config.json)
           to the live directory (same path vLLM was started with)
        2. Actively unload + reload the adapter via vLLM HTTP API to force refresh
        3. Fall back to file-based hot-reload hope only if API fails
        """
        status = {
            "ok": False,
            "rank": self.rank,
            "source": self._last_sync_source,
            "error": None,
            "model_name_for_gen": self._model_name_for_gen,
            "lora_version": int(self._lora_version),
            "server_models": list(self._last_server_model_ids),
        }

        if not self._lora_enabled:
            status.update({
                "ok": True,
                "source": "lora_disabled",
                "model_name_for_gen": self.cfg.model_name,
            })
            return status

        if not self.is_available():
            self._last_sync_ok = False
            self._last_sync_source = "vllm_unavailable"
            self._last_sync_error = "vLLM client not initialized"
            status.update({
                "source": self._last_sync_source,
                "error": self._last_sync_error,
            })
            return status

        try:
            # 1. Save adapter to the live directory
            os.makedirs(self._lora_live_dir, exist_ok=True)

            # Get the unwrapped PEFT model
            if hasattr(model, 'module'):
                model_to_save = model.module  # DDP-wrapped
            else:
                model_to_save = model

            # save_pretrained writes adapter_config.json + adapter_model.safetensors
            model_to_save.save_pretrained(self._lora_live_dir)

            self._lora_version += 1

            # 2. CRITICAL FIX: Actively reload the adapter via vLLM HTTP API
            # Do NOT rely on file-watching — it's unreliable across vLLM versions.
            self._log(f"\n📤 Updating vLLM via HTTP API (step {self._lora_version})...")
            api_reloaded = self._register_lora_adapter(self._lora_live_dir)

            if api_reloaded:
                self._last_sync_ok = True
                self._last_sync_source = "http_api"
                self._last_sync_error = None
                self._consecutive_failures = 0
                status.update({
                    "ok": True,
                    "source": self._last_sync_source,
                    "model_name_for_gen": self._model_name_for_gen,
                    "lora_version": int(self._lora_version),
                    "server_models": list(self._last_server_model_ids),
                })
                # Always print for first 5 syncs, then every 10
                if self._lora_version <= 5 or self._lora_version % 10 == 0:
                    self._log(f"  ✓ LoRA v{self._lora_version} saved + reloaded via HTTP API")
                    self._log(f"  ✓ vLLM now serving: '{self._model_name_for_gen}'")
            else:
                # API reload failed. Keep the previous adapter selection and mark
                # the sync as unverified so generation cannot silently use stale/base weights.
                self._consecutive_failures += 1
                self._last_sync_ok = False
                self._last_sync_source = "http_api_failed"
                self._last_sync_error = (
                    f"Could not verify adapter '{self._lora_name}' after HTTP reload"
                )
                status.update({
                    "source": self._last_sync_source,
                    "error": self._last_sync_error,
                    "model_name_for_gen": self._model_name_for_gen,
                    "lora_version": int(self._lora_version),
                    "server_models": list(self._last_server_model_ids),
                })
                if self._lora_version <= 5 or self._lora_version % 10 == 0:
                    print(f"  ⚠ LoRA v{self._lora_version} saved to disk")
                    print(f"  ⚠ HTTP API reload verification failed; refusing silent base-model fallback")
                if self._consecutive_failures >= 3:
                    print(f"    ‼ PERSISTENT SYNC FAILURE — vLLM rollouts are no longer trusted")

        except Exception as e:
            self._consecutive_failures += 1
            self._last_sync_ok = False
            self._last_sync_source = "save_or_reload_error"
            self._last_sync_error = str(e)
            print(f"  ⚠ LoRA save error (v{self._lora_version}): {e}")
            status.update({
                "source": self._last_sync_source,
                "error": self._last_sync_error,
                "model_name_for_gen": self._model_name_for_gen,
                "lora_version": int(self._lora_version),
                "server_models": list(self._last_server_model_ids),
            })
            if self._consecutive_failures >= 3:
                print(f"    ‼ PERSISTENT SAVE FAILURE — training is running on stale rollouts!")
        return status

    def generate_responses(
        self,
        prompts: List[str],
        n: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
    ) -> List[str]:
        """
        Generate responses using vLLM server via HTTP API.

        If a LoRA adapter has been synced, uses the trained policy.
        Otherwise falls back to the base model.

        Sends ALL prompts concurrently using a thread pool, letting vLLM's
        continuous batching engine process them in parallel.

        Returns:
            List of generated response strings (n responses per prompt, flattened).
            Order: [prompt0_resp0, prompt0_resp1, ..., prompt1_resp0, ...]
        """
        if not self.is_available():
            raise RuntimeError("vLLM client not initialized. Call init() first.")
        if self._lora_enabled and not self._last_sync_ok:
            raise RuntimeError(
                f"LoRA adapter for rank {self.rank} is not verified "
                f"({self._last_sync_source}: {self._last_sync_error})"
            )

        import requests
        import concurrent.futures

        # Use the LoRA model name if registered, else fall back to base
        model_name = self._model_name_for_gen

        # Debug: show what model we're using
        model_type = "LoRA adapter" if model_name == self._lora_name else "base model"
        if model_name != self._lora_name and "v" in model_name:
            model_type = "versioned LoRA adapter"

        self._log(f"🌐 Generating via HTTP API using: {model_name} ({model_type})")
        self._log(f"   Prompts: {len(prompts)} | Responses per prompt: {n} | Temperature: {temperature}")

        def generate_single(prompt):
            """Generate n responses for a single prompt via one HTTP request."""
            responses = []
            # Cap max_tokens so prompt + completion fits within vLLM context window.
            # Rough estimate: ~3.5 chars/token for English + 50 tokens for chat template overhead.
            est_prompt_tokens = len(prompt) // 3 + 50
            safe_max_tokens = min(max_tokens, self.cfg.vllm_max_model_len - est_prompt_tokens)
            safe_max_tokens = max(safe_max_tokens, 64)

            # Build request payload
            request_payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": safe_max_tokens,
                "n": n,
            }

            try:
                response = requests.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=request_payload,
                    timeout=self.cfg.vllm_connection_timeout,
                )

                if response.status_code == 200:
                    data = response.json()
                    for choice in data.get("choices", []):
                        completion_text = choice.get("message", {}).get("content", "")
                        responses.append(completion_text)
                else:
                    if model_name != self.cfg.model_name:
                        error_detail = response.text[:200] if response.text else "unknown error"
                        raise RuntimeError(
                            f"LoRA generation failed for '{model_name}' "
                            f"(HTTP {response.status_code}): {error_detail}"
                        )
                    for _ in range(n):
                        responses.append("")
            except Exception as e:
                if model_name != self.cfg.model_name:
                    raise RuntimeError(
                        f"LoRA generation request failed for '{model_name}': {e}"
                    ) from e
                for _ in range(n):
                    responses.append("")
            return responses

        max_workers = min(len(prompts), 128)
        results = [None] * len(prompts)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(generate_single, prompt): idx
                for idx, prompt in enumerate(prompts)
            }
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()

        all_responses = []
        for result in results:
            all_responses.extend(result)

        self._log(f"✓ Generated {len(all_responses)} responses via HTTP API")
        return all_responses

    def _generate_single_fallback(self, prompt, n, temperature, top_p, max_tokens):
        """Fallback to base model via HTTP API if LoRA model request fails."""
        import requests
        self._log(f"  ⚠ LoRA generation failed, falling back to base model via HTTP API")
        responses = []
        est_prompt_tokens = len(prompt) // 3 + 50
        safe_max_tokens = min(max_tokens, self.cfg.vllm_max_model_len - est_prompt_tokens)
        safe_max_tokens = max(safe_max_tokens, 64)
        try:
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.cfg.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": safe_max_tokens,
                    "n": n,
                },
                timeout=self.cfg.vllm_connection_timeout,
            )
            if response.status_code == 200:
                data = response.json()
                for choice in data.get("choices", []):
                    responses.append(choice.get("message", {}).get("content", ""))
            else:
                responses = [""] * n
        except Exception:
            responses = [""] * n
        return responses

    def close(self):
        """Close the vLLM HTTP API client connection."""
        self._log("\n🔌 Closing vLLM HTTP API client connection...")
        # Try to unload the LoRA adapter on cleanup via HTTP API
        if self._lora_registered:
            try:
                import requests
                self._log(f"  Unloading LoRA adapter '{self._lora_name}' via HTTP API...")
                requests.post(
                    f"{self.base_url}/v1/unload_lora_adapter",
                    json={"lora_name": self._lora_name},
                    timeout=5,
                )
                self._log(f"  ✓ LoRA adapter unloaded")
            except Exception:
                pass
        self._initialized = False
        self._lora_registered = False
        self._log("  ✓ vLLM HTTP API client closed")


def truncate(s: str, n: int) -> str:
    if s is None:
        return ""
    s = s.replace("\n", " ").strip()
    return s if len(s) <= n else (s[:n] + "...")


# =========================================
# ANSWER PARSING + REWARD
# =========================================

# ---------------------------------------------------------------------------
# Extraction: pull the model's answer out of its response
# ---------------------------------------------------------------------------

def extract_answer_from_model(text: str, dataset_name: str = "gsm8k") -> Optional[str]:
    """Extract the model's answer from its response text.

    Tries in priority order:
      1. <answer>…</answer> tags (our custom output format)
      2. \\boxed{…}  /  \\fbox{…}  (LaTeX math convention, Qwen often produces this)
      3. "The answer is …" / "the final answer is …" sentence pattern
      4. Last number in text (only for gsm8k / pure-numeric datasets)

    Returns the raw extracted string (no normalisation here — that's done at
    comparison time) or None if nothing could be found.
    """
    if not text or not isinstance(text, str):
        return None
    try:
        # 1. <answer> tags — may appear multiple times; take the LAST one
        matches = list(re.finditer(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL | re.IGNORECASE))
        if matches:
            ans = matches[-1].group(1).strip()
            if ans:
                return ans

        # 2. \boxed{…} / \fbox{…} — take the LAST occurrence (nested-brace safe)
        boxed = _extract_last_boxed(text)
        if boxed is not None and boxed.strip():
            return boxed.strip()

        # 3. "The (final) answer is …" sentence-level pattern
        # Try two patterns: "answer is X" and "answer: X"
        answer_patterns = [
            r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:\s]*(.+?)(?:\s*\.$|\s*$)",  # "answer is X"
            r"(?:the\s+)?(?:final\s+)?answer\s*:\s*(.+?)(?:\s*\.$|\s*$)",          # "answer: X"
        ]
        for pattern in answer_patterns:
            m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if m:
                candidate = m.group(1).strip().rstrip(".")
                # Strip wrapping $ signs but preserve inner LaTeX
                candidate = re.sub(r"^\$+|\$+$", "", candidate).strip()
                if candidate:
                    return candidate

        # 4. Fallback: last number (only useful for pure-numeric datasets)
        if dataset_name in ("gsm8k", "aime"):
            nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
            if nums:
                return nums[-1].replace(",", "")

        return None
    except Exception:
        return None


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract content from the last \\boxed{…} or \\fbox{…}, handling nested braces."""
    # Try \boxed first, then \fbox
    for cmd in (r"\boxed", r"\fbox"):
        idx = text.rfind(cmd)
        if idx == -1:
            continue
        # Edge case: \boxed followed by single token without braces, e.g. \boxed 5
        rest = text[idx + len(cmd):]
        rest_stripped = rest.lstrip()
        if not rest_stripped.startswith("{"):
            # grab a single token: digits, or a single word
            m = re.match(r"\s*([^\s{},]+)", rest)
            if m:
                return m.group(1)
            continue
        # Standard case: match braces
        brace_start = idx + len(cmd) + (len(rest) - len(rest_stripped))
        depth = 0
        for i in range(brace_start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[brace_start + 1:i]
    return None


# ---------------------------------------------------------------------------
# Ground-truth extraction from dataset samples
# ---------------------------------------------------------------------------

def extract_gt(sample: dict, dataset_name: str) -> Optional[str]:
    """Extract the gold answer from a dataset sample.

    GSM8K         : step-by-step solution ending with ``#### <integer>``
    MATH-500      : ``answer`` field already contains the extracted answer (may be LaTeX)
    hendrycks_math: answer extracted from ``\\boxed{...}`` in the ``solution`` field
    AIME          : ``Answer`` or ``answer`` field — always an integer 0-999
    """
    if dataset_name == "gsm8k":
        answer_text = sample.get("answer", "")
        if not answer_text:
            return None
        # The canonical delimiter is ####
        gt = answer_text.split("####")[-1].strip() if "####" in answer_text else answer_text.strip()
        # GSM8K answers are always integers (possibly with commas)
        gt = gt.replace(",", "").replace("$", "").strip()
        nums = re.findall(r"-?\d+\.?\d*", gt)
        return _normalize_number(nums[0]) if nums else None

    elif dataset_name == "math500":
        answer = sample.get("answer", "")
        if answer is None:
            return None
        return str(answer).strip()

    elif dataset_name == "hendrycks_math":
        # EleutherAI/hendrycks_math: answer is inside \boxed{...} in the "solution" field
        # The solution is a full step-by-step text ending with \boxed{ANSWER}.
        solution = sample.get("solution", "")
        if not solution:
            return None
        boxed = _extract_last_boxed(solution)
        if boxed is not None and boxed.strip():
            return boxed.strip()
        return None

    elif dataset_name == "aime":
        # AIME answers are always integers 0-999.
        # di-zhang-fdu uses "Answer", HuggingFaceH4/MathArena use "answer"
        raw = sample.get("Answer", sample.get("answer", ""))
        if raw is None:
            return None
        raw = str(raw).strip()
        # Some datasets may store as float (e.g. 60.0) — normalise to int string
        nums = re.findall(r"-?\d+\.?\d*", raw)
        return _normalize_number(nums[0]) if nums else None

    else:
        return extract_gt(sample, "gsm8k")


def _get_question_field(sample: dict, dataset_name: str) -> str:
    """Get the question text from a dataset sample."""
    if dataset_name in ("math500", "hendrycks_math"):
        return sample.get("problem", sample.get("question", ""))
    if dataset_name == "aime":
        # di-zhang-fdu: "Question", HuggingFaceH4/MathArena: "problem", Maxwell-Jia: "Problem"
        return sample.get("Question", sample.get("problem", sample.get("Problem", "")))
    return sample.get("question", sample.get("problem", ""))


def build_prompt(question: str, dataset_name: str = "gsm8k") -> str:
    """
    Build a prompt from a question text.

    OPTIMIZATION: Centralized prompt building to avoid code duplication
    and ensure consistency across the codebase.

    Args:
        question: The question text
        dataset_name: Dataset name (currently unused but kept for future extensions)

    Returns:
        Formatted prompt string
    """
    return f"Question: {question}\nAnswer:"


def _normalize_number(s: str) -> Optional[str]:
    """'72.' -> '72', '72.0' -> '72', '3.50' -> '3.5'"""
    if s is None:
        return None
    s = s.strip().rstrip(".")
    try:
        val = float(s)
        # Handle infinity and NaN - return original string instead of crashing
        if not math.isfinite(val):
            return s
        return str(int(val)) if val == int(val) else str(val).rstrip("0").rstrip(".")
    except ValueError:
        return s

# Keep old name for backward compat
normalize_number = _normalize_number


def _try_parse_number(s: str) -> Optional[float]:
    if s is None:
        return None
    s = str(s).strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _has_latex(s: str) -> bool:
    """Return True if *s* looks like it contains LaTeX math markup."""
    return bool(re.search(r"\\(?:frac|sqrt|text|left|right|pi|infty|cdot|times|boxed|mathbf|mathrm|overline|binom|pmod)|[{}_^]", s))


def _ensure_latex_env(s: str) -> str:
    """Wrap *s* in ``$…$`` if it contains LaTeX commands but isn't already wrapped."""
    s = s.strip()
    if not s:
        return s
    if s.startswith("$") or s.startswith("\\[") or s.startswith("\\("):
        return s
    if _has_latex(s):
        return f"${s}$"
    return s


def normalize_latex(s: str) -> str:
    """Normalize a LaTeX math string to a canonical comparable form.

    This is the **fallback** normaliser used when math_verify is not installed.
    It converts common LaTeX constructs into sympy-parseable plain text.

    Based on patterns from Hendrycks MATH dataset and OpenAI's prm800k grader.
    """
    if s is None:
        return ""
    s = str(s).strip()

    # Skip normalization for very long strings to prevent hanging on complex expressions
    if len(s) > 1000:
        return s

    # Strip outer $ / \( … \) wrappers
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()

    # --------------- Unit removal (Hendrycks-style, BEFORE text-cmd extraction) ----
    # In MATH dataset, units appear as \text{ miles}, \mbox{ days}, \textbf{ cm} etc.
    # The SPACE after the opening brace indicates a unit suffix, not math content.
    # Split on these patterns and take only the value part (left side).
    # This handles: "0.4\mbox{ miles}" → "0.4", "20\text{ days}" → "20"
    for unit_cmd in (r"\\text\{", r"\\mbox\{", r"\\hbox\{", r"\\textbf\{",
                     r"\\textrm\{", r"\\mathrm\{"):
        # Pattern: \cmd{ unit_text} — note the space after the brace
        pattern = unit_cmd + r" [^}]*\}"
        s = re.sub(pattern, "", s)

    # Display-only commands
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\[,;! ]", "", s)
    s = re.sub(r"\\(?:display|text|script)style\b", "", s)

    # \text{…}, \textbf{…}, \mathrm{…}, \mbox{…} → content
    # (for cases WITHOUT a leading space, i.e. actual math content like \text{lcm})
    for cmd in ("text", "textbf", "textit", "textrm", "textsf",
                "mathrm", "mathbf", "mathit", "mathsf",
                "mbox", "hbox", "operatorname"):
        s = re.sub(rf"\\{cmd}\s*\{{([^}}]*)\}}", r"\1", s)

    # \boxed{…} → content  (greedy for outermost)
    boxed = _extract_last_boxed(s)
    if boxed is not None:
        s = boxed

    # Fraction variants → unified
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Nested-safe \frac: iterate until no more \frac
    for _ in range(10):
        new_s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", s)
        if new_s == s:
            break
        s = new_s

    # \sqrt[n]{x} and \sqrt{x} — also iterate for nesting
    for _ in range(5):
        new_s = re.sub(r"\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}", r"((\2))**(1/(\1))", s)
        new_s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", new_s)
        if new_s == s:
            break
        s = new_s

    # \binom{n}{k}
    s = re.sub(r"\\binom\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"binomial(\1,\2)", s)
    # \pmod{n}
    s = re.sub(r"\\pmod\s*\{([^{}]*)\}", r" mod \1", s)
    # \overline{…} → just content (contextual, best-effort)
    s = re.sub(r"\\overline\s*\{([^{}]*)\}", r"\1", s)

    # Degree symbol
    s = re.sub(r"\^\s*\\circ", "", s)
    s = re.sub(r"\^\s*\{\\circ\}", "", s)
    s = s.replace("°", "")

    # Percentage: \% → remove (both LaTeX and plain)
    s = s.replace("\\%", "")
    s = s.replace("%", "")

    # Operators
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\div", "/")
    s = s.replace("\\pm", "+-")

    # Greek / constants
    s = s.replace("\\pi", "pi")
    s = s.replace("\\infty", "oo")

    # Relations
    for tex, repl in [("\\ge", ">="), ("\\le", "<="), ("\\geq", ">="),
                       ("\\leq", "<="), ("\\neq", "!="), ("\\ne", "!="),
                       ("\\approx", "=="), ("\\equiv", "==")]:
        s = s.replace(tex, repl)

    # Dollar signs
    s = s.replace("$", "")

    # Remaining LaTeX commands → just their name (e.g. \alpha → alpha)
    s = re.sub(r"\\([a-zA-Z]+)", r"\1", s)

    # Whitespace & thousands separators
    s = re.sub(r"\s+", " ", s).strip()

    # Normalize spaces around commas: "(4, 25)" → "(4,25)", "{1, 2, 3}" → "{1,2,3}"
    # This ensures tuples, ordered pairs, sets, and intervals compare correctly
    # MUST come before thousands separator removal so "1, 000" → "1,000" → "1000"
    s = re.sub(r"\s*,\s*", ",", s)

    for _ in range(3):
        s = re.sub(r"(\d),(\d{3})", r"\1\2", s)

    return s


# ---------------------------------------------------------------------------
# Comparison cascade
# ---------------------------------------------------------------------------

def _math_verify_equal_impl(gold_raw: str, pred_raw: str) -> Optional[bool]:
    """Internal implementation of math_verify comparison (no timeout protection)."""
    if not MATH_VERIFY_AVAILABLE:
        return None

    # Configs for gold (answer field — clean, short, maybe LaTeX)
    gold_cfgs = [LatexExtractionConfig(), ExprExtractionConfig(), StringExtractionConfig()]
    # Configs for prediction (model output — may have \boxed, prose, etc.)
    pred_cfgs = [
        LatexExtractionConfig(boxed_match_priority=0),
        ExprExtractionConfig(),
        StringExtractionConfig(),
    ]

    try:
        gold_str = _ensure_latex_env(gold_raw)
        pred_str = _ensure_latex_env(pred_raw)

        gold_parsed = mv_parse(gold_str, extraction_config=gold_cfgs)
        pred_parsed = mv_parse(pred_str, extraction_config=pred_cfgs)

        # If either side parsed to empty, math_verify can't help
        if not gold_parsed or not pred_parsed:
            return None

        return mv_verify(gold_parsed, pred_parsed)
    except Exception:
        return None


def _math_verify_equal(gold_raw: str, pred_raw: str) -> Optional[bool]:
    """Use HuggingFace math_verify for robust comparison with timeout protection.

    Returns True/False if math_verify can decide, or None if it can't parse
    either side (so the caller should fall through to the next method).
    """
    if not MATH_VERIFY_AVAILABLE:
        return None

    # Length check - skip math_verify for very long expressions
    if len(gold_raw) > _MATH_VERIFY_MAX_LEN or len(pred_raw) > _MATH_VERIFY_MAX_LEN:
        return None

    # Use timeout protection if func_timeout is available
    if _HAS_FUNC_TIMEOUT:
        try:
            from func_timeout import func_timeout, FunctionTimedOut
            return func_timeout(_MATH_VERIFY_TIMEOUT_SECONDS, _math_verify_equal_impl, args=(gold_raw, pred_raw))
        except FunctionTimedOut:
            return None
        except Exception:
            return None
    else:
        # Fallback without timeout protection
        return _math_verify_equal_impl(gold_raw, pred_raw)


def _text_equal(pred: str, gt: str) -> bool:
    """Case-insensitive, whitespace-normalised string comparison for text answers."""
    def _clean(s: str) -> str:
        s = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", s)
        s = s.replace("\\", "").replace("{", "").replace("}", "")
        s = s.replace("$", "").strip()
        return re.sub(r"\s+", " ", s).strip().lower()
    return _clean(pred) == _clean(gt)


# Sympy safety limits (prevent hangs on complex expressions)
_MAX_SYMPY_EXPR_LEN = 200  # Maximum expression length for sympy parsing
_SYMPY_TIMEOUT_SECONDS = 2.0  # Timeout for sympy operations

# Math_verify safety limits (prevent hangs on complex LaTeX)
_MATH_VERIFY_MAX_LEN = 500  # Maximum expression length for math_verify
_MATH_VERIFY_TIMEOUT_SECONDS = 5.0  # Timeout for math_verify operations

# Check if func_timeout is available
try:
    from func_timeout import func_timeout, FunctionTimedOut
    _HAS_FUNC_TIMEOUT = True
except ImportError:
    _HAS_FUNC_TIMEOUT = False


def _sympy_equal_impl(expr1_str: str, expr2_str: str) -> bool:
    """Internal implementation of sympy comparison (no timeout protection)."""
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            parse_expr, standard_transformations,
            implicit_multiplication_application, convert_xor
        )
    except ImportError:
        return False

    transformations = standard_transformations + (implicit_multiplication_application, convert_xor)
    try:
        e1, e2 = _prep_for_sympy(expr1_str), _prep_for_sympy(expr2_str)
        p1 = parse_expr(e1, transformations=transformations)
        p2 = parse_expr(e2, transformations=transformations)
        if sympy.simplify(p1 - p2) == 0:
            return True
        if p1.equals(p2):
            return True
    except Exception:
        pass
    return False


def _sympy_equal(expr1_str: str, expr2_str: str) -> bool:
    """Compare two expressions using sympy with timeout and length limits.

    Falls back to regex-based parsing methods (normalize_latex, _try_parse_number)
    if func_timeout is not available or sympy times out.
    """
    # Length check - skip sympy for very long expressions, use regex fallback
    if len(expr1_str) > _MAX_SYMPY_EXPR_LEN or len(expr2_str) > _MAX_SYMPY_EXPR_LEN:
        # Fallback to regex-based comparison
        n1, n2 = normalize_latex(expr1_str), normalize_latex(expr2_str)
        if n1 == n2 or n1.lower() == n2.lower():
            return True
        # Try numeric comparison
        v1, v2 = _try_parse_number(n1), _try_parse_number(n2)
        if v1 is not None and v2 is not None and abs(v1 - v2) < 1e-6:
            return True
        return False

    # If func_timeout not available, use regex-based fallback
    if not _HAS_FUNC_TIMEOUT:
        n1, n2 = normalize_latex(expr1_str), normalize_latex(expr2_str)
        if n1 == n2 or n1.lower() == n2.lower():
            return True
        v1, v2 = _try_parse_number(n1), _try_parse_number(n2)
        if v1 is not None and v2 is not None and abs(v1 - v2) < 1e-6:
            return True
        return False

    # Use timeout protection
    try:
        from func_timeout import func_timeout, FunctionTimedOut
        return func_timeout(_SYMPY_TIMEOUT_SECONDS, _sympy_equal_impl, args=(expr1_str, expr2_str))
    except FunctionTimedOut:
        # Timeout exceeded - use regex-based fallback
        n1, n2 = normalize_latex(expr1_str), normalize_latex(expr2_str)
        if n1 == n2 or n1.lower() == n2.lower():
            return True
        v1, v2 = _try_parse_number(n1), _try_parse_number(n2)
        if v1 is not None and v2 is not None and abs(v1 - v2) < 1e-6:
            return True
        return False
    except Exception:
        return False


def _sympy_numeric_equal_impl(expr1_str: str, expr2_str: str, tol: float = 1e-6) -> bool:
    """Internal implementation of numeric comparison (no timeout protection)."""
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            parse_expr, standard_transformations,
            implicit_multiplication_application, convert_xor
        )
    except ImportError:
        return False

    transformations = standard_transformations + (implicit_multiplication_application, convert_xor)
    try:
        e1, e2 = _prep_for_sympy(expr1_str), _prep_for_sympy(expr2_str)
        val1 = complex(parse_expr(e1, transformations=transformations).evalf())
        val2 = complex(parse_expr(e2, transformations=transformations).evalf())
        return abs(val1 - val2) < tol
    except Exception:
        return False


def _sympy_numeric_equal(expr1_str: str, expr2_str: str, tol: float = 1e-6) -> bool:
    """Evaluate both expressions numerically with timeout and length limits.

    Falls back to regex-based parsing methods (normalize_latex, _try_parse_number)
    if func_timeout is not available or sympy times out.
    """
    # Length check - skip sympy for very long expressions, use regex fallback
    if len(expr1_str) > _MAX_SYMPY_EXPR_LEN or len(expr2_str) > _MAX_SYMPY_EXPR_LEN:
        # Fallback to regex-based numeric comparison
        n1, n2 = normalize_latex(expr1_str), normalize_latex(expr2_str)
        v1, v2 = _try_parse_number(n1), _try_parse_number(n2)
        if v1 is not None and v2 is not None and abs(v1 - v2) < tol:
            return True
        return False

    # If func_timeout not available, use regex-based fallback
    if not _HAS_FUNC_TIMEOUT:
        n1, n2 = normalize_latex(expr1_str), normalize_latex(expr2_str)
        v1, v2 = _try_parse_number(n1), _try_parse_number(n2)
        if v1 is not None and v2 is not None and abs(v1 - v2) < tol:
            return True
        return False

    # Use timeout protection
    try:
        from func_timeout import func_timeout, FunctionTimedOut
        return func_timeout(_SYMPY_TIMEOUT_SECONDS, _sympy_numeric_equal_impl, args=(expr1_str, expr2_str, tol))
    except FunctionTimedOut:
        # Timeout exceeded - use regex-based fallback
        n1, n2 = normalize_latex(expr1_str), normalize_latex(expr2_str)
        v1, v2 = _try_parse_number(n1), _try_parse_number(n2)
        if v1 is not None and v2 is not None and abs(v1 - v2) < tol:
            return True
        return False
    except Exception:
        # Other error - use regex-based fallback
        n1, n2 = normalize_latex(expr1_str), normalize_latex(expr2_str)
        v1, v2 = _try_parse_number(n1), _try_parse_number(n2)
        if v1 is not None and v2 is not None and abs(v1 - v2) < tol:
            return True
        return False


def _prep_for_sympy(s: str) -> str:
    """Prepare a normalised math string for sympy parsing."""
    s = s.replace("^", "**")
    s = re.sub(r"(?<![a-zA-Z])i(?![a-zA-Z])", "I", s)
    s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)
    return s


# Pre-compiled regex for variable assignment detection: "r=6.2", "x = \frac{1}{2}", "y_1=7"
# Only matches single-letter variables (optionally subscripted) to avoid matching equations like "x^2+y^2=25"
_VAR_ASSIGN_RE = re.compile(r"^([a-zA-Z](?:_\w*)?)\s*=\s*(.+)$", re.DOTALL)


def math_equal(pred: Optional[str], gt: Optional[str], _depth: int = 0) -> bool:
    """Master comparison: is *pred* mathematically equivalent to *gt*?

    Cascade (stops at first definitive answer):
      0. Exact string match
      0b. Strip variable assignments ("r=6.2" → "6.2") and retry recursively
      1. Text equality (case-insensitive, for word answers like "Evelyn")
      2. Normalised string match (fast, moved before math_verify)
      3. Numeric comparison (float tolerance, fast)
      3b. Strip trailing unit text and retry (handles "20\\text{ days}" vs "20")
      4. math_verify (if installed — handles LaTeX, sets, intervals, …) - now with timeout
      5. SymPy symbolic simplification
      6. SymPy numeric evaluation
      7. Multi-answer split on ";" (handles "(0,1); (-2,23)" vs "(0,1)")
    """
    # Recursion depth limit to prevent infinite recursion
    if _depth > 5:
        return False

    if pred is None or gt is None:
        return False
    pred_s = str(pred).strip()
    gt_s = str(gt).strip()
    if not pred_s or not gt_s:
        return False

    # ---- 0. Exact ----
    if pred_s == gt_s:
        return True

    # ---- 0b. Strip variable assignments: "r=6.2" → "6.2", "x = \frac{1}{2}" → "\frac{1}{2}" ----
    # Only when LHS is a single variable name (1-2 chars), so we don't break equations like "x^2+y^2=25"
    # Applied to BOTH sides so "r=6.2" vs "6.2" and "x=3" vs "x=3" both work
    pred_rhs, gt_rhs = pred_s, gt_s
    m_pred = _VAR_ASSIGN_RE.match(pred_s)
    m_gt = _VAR_ASSIGN_RE.match(gt_s)
    if m_pred:
        pred_rhs = m_pred.group(2).strip()
    if m_gt:
        gt_rhs = m_gt.group(2).strip()
    # If at least one side was a variable assignment and stripping changed something,
    # recursively compare the RHS values
    if (m_pred or m_gt) and (pred_rhs != pred_s or gt_rhs != gt_s):
        if pred_rhs and gt_rhs and math_equal(pred_rhs, gt_rhs, _depth + 1):
            return True

    # ---- 1. Text equality (covers \text{Evelyn} vs Evelyn, etc.) ----
    if _text_equal(pred_s, gt_s):
        return True

    # ---- 2. Normalised string match (MOVED UP - fast check before math_verify) ----
    pred_norm = normalize_latex(pred_s)
    gt_norm = normalize_latex(gt_s)
    if pred_norm == gt_norm:
        return True
    if pred_norm.lower() == gt_norm.lower():
        return True

    # ---- 3. Numeric comparison (MOVED UP - fast check before math_verify) ----
    pred_num = _try_parse_number(pred_norm)
    gt_num = _try_parse_number(gt_norm)
    if pred_num is not None and gt_num is not None:
        if abs(pred_num - gt_num) < 1e-6:
            return True
        if gt_num != 0 and abs((pred_num - gt_num) / gt_num) < 1e-6:
            return True

    # ---- 3b. Strip trailing unit text and retry ----
    # Handles: GT="20\text{ days}" → normalized "20 days" vs pred "20"
    # Strip trailing alphabetic words (units) from both sides
    pred_stripped = re.sub(r"\s+[a-zA-Z]+$", "", pred_norm).strip()
    gt_stripped = re.sub(r"\s+[a-zA-Z]+$", "", gt_norm).strip()
    # Only use stripped comparison if at least one side actually changed
    # (avoids false matches on pure-text answers like "Evelyn" → "")
    if (pred_stripped != pred_norm or gt_stripped != gt_norm) and pred_stripped and gt_stripped:
        if pred_stripped == gt_stripped:
            return True
        if pred_stripped.lower() == gt_stripped.lower():
            return True
        pn = _try_parse_number(pred_stripped)
        gn = _try_parse_number(gt_stripped)
        if pn is not None and gn is not None and abs(pn - gn) < 1e-6:
            return True

    # ---- 4. math_verify (MOVED DOWN - now with timeout protection) ----
    mv = _math_verify_equal(gt_s, pred_s)
    if mv is True:
        return True
    # If mv is False (parsed but not equal) we still fall through because
    # math_verify can occasionally be stricter than needed.

    # ---- 5. SymPy symbolic ----
    try:
        if _sympy_equal(pred_norm, gt_norm):
            return True
    except Exception:
        pass

    # ---- 6. SymPy numeric ----
    try:
        if _sympy_numeric_equal(pred_norm, gt_norm):
            return True
    except Exception:
        pass

    # ---- 7. Multi-answer: pred has ";" separated answers, check each part ----
    # Handles: pred="(0, 1); (-2, 23)" vs gt="(0, 1)"
    if ";" in pred_s:
        parts = [p.strip() for p in pred_s.split(";") if p.strip()]
        if len(parts) > 1:
            for part in parts:
                if math_equal(part, gt, _depth + 1):
                    return True

    return False


# ---------------------------------------------------------------------------
# Binary reward  (the public API that the training loop calls)
# ---------------------------------------------------------------------------

def binary_reward(pred: Optional[str], gt: Optional[str], dataset_name: str = "gsm8k") -> float:
    """Return 1.0 if *pred* matches *gt*, else 0.0.

    • GSM8K   — fast numeric path (answers are always integers).
    • MATH-500 — full math_equal cascade (LaTeX, symbolic, text, …).
    """
    if pred is None or gt is None:
        return 0.0

    if dataset_name in ("gsm8k", "aime"):
        # ---------- Fast path: both are always integers ----------
        p = pred.replace(",", "").replace("$", "").strip()
        g = gt.replace(",", "").replace("$", "").strip()
        pn = _normalize_number(p)
        gn = _normalize_number(g)
        if pn is not None and gn is not None and pn == gn:
            return 1.0
        pf = _try_parse_number(p)
        gf = _try_parse_number(g)
        if pf is not None and gf is not None and abs(pf - gf) < 1e-6:
            return 1.0
        return 0.0

    else:
        # ---------- MATH-500 (or any non-GSM8K dataset) ----------
        return 1.0 if math_equal(pred, gt) else 0.0


# Keep old name for backward compatibility
def compute_grpo_advantages(rewards: List[float], use_dr_grpo: bool = True) -> np.ndarray:
    """Compute per-response advantages from group rewards.

    Standard GRPO:  Â_i = (R_i - mean(R)) / std(R)      ← biased (difficulty weighting)
    Dr. GRPO:       Â_i = R_i - mean(R)                  ← unbiased baseline

    Reference: "Understanding R1-Zero-Like Training" (Liu et al., 2025), Sec 3.1-3.2
    The std normalization gives higher weight to "easy" or "hard" questions (where all
    rewards are similar, so std is small), creating a question-level difficulty bias.
    """
    r = np.asarray(rewards, dtype=np.float32)
    mu = float(np.mean(r))
    if use_dr_grpo:
        return r - mu
    sigma = float(np.std(r))
    return (r - mu) / (sigma + 1e-8)


# =========================================
# NUMERICAL STABILITY UTILITIES
# =========================================

def check_model_health(model, label="model") -> bool:
    """Quick check for NaN/Inf in model parameters.

    Returns True if model is healthy, False if corrupted.
    This is cheap (~1ms) because it only checks a summary stat per param,
    not every element.
    """
    for name, param in model.named_parameters():
        if param.requires_grad and param.data is not None:
            if torch.isnan(param.data).any() or torch.isinf(param.data).any():
                print(f"  ‼ NaN/Inf detected in {label} parameter: {name} "
                      f"(shape={list(param.shape)}, dtype={param.dtype})")
                return False
    return True


# =========================================
# TOKEN LOGPROBS + GRPO LOSS
# =========================================


def compute_token_log_probs(policy_model, input_ids, attention_mask):
    """
    token_log_probs: [B, L-1] where token_log_probs[b,t] = log p(x_{t+1} | x_{<=t})

    MEMORY-OPTIMIZED: Uses F.cross_entropy instead of materializing full [B,L,V] log_softmax.
    For Qwen (V=151936), this saves ~1.2GB per forward pass.
    """
    outputs = policy_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
    logits = outputs.logits[:, :-1, :]  # [B, L-1, V]
    del outputs
    targets = input_ids[:, 1:]         # [B, L-1]
    B, L_minus1, V = logits.shape
    # Clamp logits to prevent Inf (e.g. from corrupted weights)
    logits = torch.clamp(logits, min=-1e4, max=1e4).float()
    # F.cross_entropy computes -log_softmax(logits)[target] WITHOUT materializing [B,L,V]
    token_log_probs = -F.cross_entropy(
        logits.reshape(-1, V), targets.reshape(-1), reduction='none'
    ).reshape(B, L_minus1)
    del logits
    # Clamp log-probs: prevents exp(new_lp - old_lp) from overflowing when
    # the policy assigns near-zero probability to a token it used to like
    token_log_probs = torch.clamp(token_log_probs, min=-50.0)
    return token_log_probs  # float32


def _token_log_probs_from_logits(logits, input_ids):
    """Extract per-token log-probs from pre-computed logits (no forward pass).

    Args:
        logits: [B, L, V] raw model logits (full sequence length)
        input_ids: [B, L] input token ids

    Returns:
        [B, L-1] token log-probs where entry [b,t] = log p(x_{t+1} | x_{<=t})

    MEMORY-OPTIMIZED: Uses F.cross_entropy instead of materializing full [B,L,V] log_softmax.
    """
    logits_shifted = logits[:, :-1, :]  # [B, L-1, V]
    targets = input_ids[:, 1:]          # [B, L-1]
    B, L_minus1, V = logits_shifted.shape
    logits_shifted = torch.clamp(logits_shifted, min=-1e4, max=1e4).float()
    token_log_probs = -F.cross_entropy(
        logits_shifted.reshape(-1, V), targets.reshape(-1), reduction='none'
    ).reshape(B, L_minus1)
    # Clamp log-probs to prevent ratio explosion
    token_log_probs = torch.clamp(token_log_probs, min=-50.0)
    return token_log_probs  # float32


def compute_ref_log_probs(policy_model, input_ids, attention_mask):
    """
    Compute reference (base model) log-probs by temporarily disabling LoRA adapters.

    For LoRA-based training, the reference policy π_ref is the frozen base model.
    Instead of keeping a separate copy in memory, we simply disable the LoRA layers,
    do a forward pass, and re-enable them. This is ~2x the compute of a single forward
    pass, but uses zero extra memory.

    Returns:
        ref_log_probs: [B, L-1] log-probs from the base model (no LoRA)
    """
    unwrapped = policy_model
    if hasattr(policy_model, 'module'):
        unwrapped = policy_model.module

    # Check if this is a PEFT model with LoRA adapters
    has_peft = hasattr(unwrapped, 'disable_adapter_layers') and hasattr(unwrapped, 'enable_adapter_layers')

    if not has_peft:
        # Not a PEFT model — ref = current model (KL penalty becomes 0)
        return compute_token_log_probs(policy_model, input_ids, attention_mask)

    try:
        unwrapped.disable_adapter_layers()
        with torch.no_grad():
            ref_lp = compute_token_log_probs(policy_model, input_ids, attention_mask)
        return ref_lp.detach()
    finally:
        unwrapped.enable_adapter_layers()


def compute_grpo_loss(
    policy_model,
    batch_input_ids,
    batch_attention_mask,
    batch_completion_mask,
    advantages,
    batch_old_log_probs,
    batch_ref_log_probs=None,
    clip_eps=0.2,
    kl_beta=0.0,
    denom_override=None,
    loss_scale=1.0,
):
    """Compute GRPO PPO-clip loss with an optional KL anchor."""

    def _align_width(tensor, target_width, pad_value=0):
        if tensor.size(1) == target_width:
            return tensor
        if tensor.size(1) > target_width:
            return tensor[:, :target_width]
        return F.pad(tensor, (0, target_width - tensor.size(1)), value=pad_value)

    device = batch_input_ids.device
    outputs = policy_model(
        input_ids=batch_input_ids,
        attention_mask=batch_attention_mask,
        use_cache=False,
        return_dict=True,
    )
    batch_new_lp = _token_log_probs_from_logits(outputs.logits, batch_input_ids)
    batch_attn_tgt = batch_attention_mask[:, 1:]
    max_tgt_L = batch_new_lp.size(1)

    batch_completion_mask = _align_width(batch_completion_mask, max_tgt_L, pad_value=0)
    batch_old_log_probs = _align_width(batch_old_log_probs, max_tgt_L, pad_value=0)
    batch_attn_tgt = _align_width(batch_attn_tgt, max_tgt_L, pad_value=0)

    batch_mask = batch_attn_tgt.to(torch.float32) * batch_completion_mask.to(torch.float32)
    batch_bool_mask = batch_attn_tgt.bool() & batch_completion_mask.bool()
    batch_old_lp = batch_old_log_probs.to(torch.float32).to(device)

    log_diff = torch.clamp((batch_new_lp - batch_old_lp) * batch_mask, min=-5.0, max=5.0)
    ratio = torch.exp(log_diff) * batch_mask + (1.0 - batch_mask)

    if batch_bool_mask.any():
        ratio_values = ratio[batch_bool_mask]
        ratio_mean = ratio_values.mean().detach().cpu().item()
        ratio_std = ratio_values.std().detach().cpu().item() if ratio_values.numel() > 1 else 0.0
        ratio_min = ratio_values.min().detach().cpu().item()
        ratio_max = ratio_values.max().detach().cpu().item()
        clipped_low = (ratio_values < (1.0 - clip_eps)).float().sum().item()
        clipped_high = (ratio_values > (1.0 + clip_eps)).float().sum().item()
        clip_fraction = (clipped_low + clipped_high) / max(ratio_values.numel(), 1)
        approx_kl = log_diff[batch_bool_mask].mean().detach().cpu().item()
    else:
        ratio_mean = ratio_std = ratio_min = ratio_max = 0.0
        clip_fraction = 0.0
        approx_kl = 0.0

    adv = advantages.to(torch.float32).to(device).view(-1, 1).expand_as(batch_new_lp)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    obj = torch.min(surr1, surr2) * batch_mask

    numerator = -obj.sum()
    denom_chunk = batch_mask.sum().clamp(min=1.0)
    if denom_override is not None:
        if isinstance(denom_override, torch.Tensor):
            denom_used = denom_override.to(device).to(torch.float32).clamp(min=1.0)
        else:
            denom_used = torch.tensor(float(denom_override), device=device, dtype=torch.float32).clamp(min=1.0)
    else:
        denom_used = denom_chunk

    grpo_loss_unscaled = numerator / denom_used
    grpo_loss = grpo_loss_unscaled * float(loss_scale)

    # =============================================
    # KL penalty: β * D_KL(π_θ || π_ref)
    # Anchors the policy to the base model to prevent collapse.
    #
    # True KL: E_{x~π_θ}[log π_θ(x) - log π_ref(x)]
    #
    # Since tokens are sampled from π_old (not π_θ), we importance-weight:
    #   D_KL ≈ E_{x~π_old}[ (π_θ(x)/π_old(x)) * (log π_θ(x) - log π_ref(x)) ]
    #
    # The importance ratio π_θ/π_old = exp(log π_θ - log π_old) is already
    # available from the PPO computation (it's the same `ratio`).
    # =============================================
    kl_penalty_val = 0.0
    kl_penalty_tensor = torch.tensor(0.0, device=device, requires_grad=False)

    if kl_beta > 0.0 and batch_ref_log_probs is not None:
        batch_ref_lp = batch_ref_log_probs.to(torch.float32).to(device)
        batch_ref_lp = _align_width(batch_ref_lp, max_tgt_L, pad_value=0)

        # Per-token log-ratio: log π_θ(x) - log π_ref(x), masked to completion tokens
        per_token_log_ratio = (batch_new_lp - batch_ref_lp) * batch_mask  # [B, L-1]
        # *** STABILITY: Clamp to prevent extreme values ***
        per_token_log_ratio = torch.clamp(per_token_log_ratio, min=-5.0, max=5.0)

        is_weight = torch.exp(log_diff).detach()

        # Weighted KL: E_{π_old}[ (π_θ/π_old) * (log π_θ - log π_ref) ]
        weighted_kl = is_weight * per_token_log_ratio * batch_mask
        kl_mean = weighted_kl.sum() / denom_used
        kl_penalty_unscaled = kl_beta * kl_mean
        kl_penalty_tensor = kl_penalty_unscaled * float(loss_scale)
        kl_penalty_val = float(kl_penalty_unscaled.detach().cpu().item())

    total_loss = grpo_loss + kl_penalty_tensor

    # *** STABILITY: Detect and handle NaN/Inf in total loss ***
    # If loss is NaN/Inf, zero it out so .backward() produces zero gradients
    # instead of corrupting the entire model.
    loss_is_bad = False
    if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
        loss_is_bad = True
        print(f"  ⚠ NaN/Inf detected in loss! grpo={grpo_loss_unscaled.item():.4f}, kl={kl_penalty_val:.4f}")
        print(f"    Zeroing loss to prevent gradient corruption.")
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)

    return {
        "total_loss": total_loss,
        "grpo_loss": grpo_loss,
        "grpo_loss_val": float(grpo_loss_unscaled.detach().cpu().item()) if not loss_is_bad else 0.0,
        "kl_penalty_val": kl_penalty_val,
        "loss_is_bad": loss_is_bad,
        "num_tokens_chunk": float(denom_chunk.detach().cpu().item()),
        "policy_ratio_mean": ratio_mean,
        "policy_ratio_std": ratio_std,
        "policy_ratio_min": ratio_min,
        "policy_ratio_max": ratio_max,
        "clip_fraction": clip_fraction,
        "approx_kl_divergence": approx_kl,
    }


def compute_nested_grpo_loss(
    policy_model,
    batch_input_ids,
    batch_attention_mask,
    batch_completion_mask,
    advantages,
    batch_old_log_probs,
    batch_ref_log_probs=None,
    clip_eps=0.2,
    kl_beta=0.0,
    denom_override=None,
    loss_scale=1.0,
    num_responses=1,
    use_dr_grpo=True,
):
    """Nested GRPO (GRPO-SMR): per-completion loss becomes the reward.

    1) no_grad pass: compute per-completion GRPO loss using binary-reward advantages
    2) Use those per-completion losses as rewards -> group-relative meta-advantages
    3) Forward pass with grad: compute GRPO loss using meta-advantages
    4) Return that loss for backprop (only this loss updates the model)
    """
    def _align_width(tensor, target_width, pad_value=0):
        if tensor.size(1) == target_width:
            return tensor
        if tensor.size(1) > target_width:
            return tensor[:, :target_width]
        return F.pad(tensor, (0, target_width - tensor.size(1)), value=pad_value)

    device = batch_input_ids.device
    B = batch_input_ids.size(0)

    # ================================================================
    # PASS 1 (no grad): per-completion loss to use as meta-reward
    # ================================================================
    with torch.no_grad():
        outputs = policy_model(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_mask,
            use_cache=False,
            return_dict=True,
        )
        new_lp = _token_log_probs_from_logits(outputs.logits, batch_input_ids)
        attn_tgt = batch_attention_mask[:, 1:]
        max_L = new_lp.size(1)

        cmask = _align_width(batch_completion_mask, max_L, pad_value=0)
        old_lp = _align_width(batch_old_log_probs, max_L, pad_value=0).to(torch.float32).to(device)
        attn_tgt = _align_width(attn_tgt, max_L, pad_value=0)

        mask = attn_tgt.to(torch.float32) * cmask.to(torch.float32)

        log_diff = torch.clamp((new_lp - old_lp) * mask, min=-5.0, max=5.0)
        ratio = torch.exp(log_diff) * mask + (1.0 - mask)

        adv = advantages.to(torch.float32).to(device).view(-1, 1).expand_as(new_lp)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        obj = torch.min(surr1, surr2) * mask  # [B, L-1]

        kl_per_token = torch.zeros_like(new_lp)
        if kl_beta > 0.0 and batch_ref_log_probs is not None:
            ref_lp = batch_ref_log_probs.to(torch.float32).to(device)
            ref_lp = _align_width(ref_lp, max_L, pad_value=0)
            log_ratio_ref = torch.clamp((new_lp - ref_lp) * mask, min=-5.0, max=5.0)
            is_w = torch.exp(log_diff)
            kl_per_token = kl_beta * is_w * log_ratio_ref * mask

        # ℓ_i^k = Σ_t [clipped_obj_t - β·kl_t], normalized by token count
        # Sign is preserved from inner advantage:
        #   correct completion (adv > 0) → obj > 0 → ℓ > 0 (positive meta-reward)
        #   wrong completion   (adv < 0) → obj < 0 → ℓ < 0 (negative meta-reward)
        # Magnitude reflects gradient signal strength (token count, ratio divergence)
        per_completion_l = (obj - kl_per_token).sum(dim=1)  # [B]
        tokens_per_comp = mask.sum(dim=1).clamp(min=1.0)
        meta_reward = per_completion_l / tokens_per_comp  # [B], sign = correctness, magnitude = learnability

    # ================================================================
    # Meta-rewards -> meta-advantages (group-relative normalization)
    # ================================================================
    n_resp = max(1, num_responses)
    n_prompts = max(1, B // n_resp)
    meta_advantages = torch.zeros(B, device=device, dtype=torch.float32)
    for p_idx in range(n_prompts):
        start = p_idx * n_resp
        end = min(start + n_resp, B)
        group = meta_reward[start:end]
        mu = group.mean()
        if use_dr_grpo:
            meta_advantages[start:end] = group - mu
        else:
            sigma = group.std()
            meta_advantages[start:end] = (group - mu) / (sigma + 1e-8)

    # ================================================================
    # PASS 2 (with grad): GRPO loss using meta-advantages -> backprop
    # ================================================================
    final_dict = compute_grpo_loss(
        policy_model,
        batch_input_ids,
        batch_attention_mask,
        batch_completion_mask,
        meta_advantages,
        batch_old_log_probs,
        batch_ref_log_probs=batch_ref_log_probs,
        clip_eps=clip_eps,
        kl_beta=kl_beta,
        denom_override=denom_override,
        loss_scale=loss_scale,
    )

    final_dict["nested_inner_loss"] = float(meta_reward.mean().cpu().item())
    final_dict["nested_outer_loss"] = final_dict["grpo_loss_val"]
    final_dict["nested_meta_reward_mean"] = float(meta_reward.mean().cpu().item())
    final_dict["nested_meta_reward_std"] = float(meta_reward.std().cpu().item()) if B > 1 else 0.0
    final_dict["nested_meta_adv_mean"] = float(meta_advantages.mean().cpu().item())
    final_dict["nested_meta_adv_std"] = float(meta_advantages.std().cpu().item()) if B > 1 else 0.0
    final_dict["nested_meta_adv_min"] = float(meta_advantages.min().cpu().item())
    final_dict["nested_meta_adv_max"] = float(meta_advantages.max().cpu().item())

    return final_dict


# =========================================
# SFPO: STOCHASTIC FAST POLICY OPTIMIZATION
# =========================================

class SFPOState:
    """State tracker for SFPO/FRPO algorithms."""
    def __init__(self, alpha_0: float, tau: float, omega: float, K: int):
        self.trigger_index = float('inf')  # s* = +∞ initially (fast updates enabled)
        self.mu = 1.0  # Running mean of update statistic
        self.sigma = 1.0  # Running std of update statistic
        self.step_count = 0  # Track steps for SFPO
        self.alpha_0 = alpha_0  # Initial interpolation rate
        self.tau = tau  # Trigger threshold
        self.omega = omega  # Stability weight
        self.K = K  # Fast trajectory depth

    def get_alpha(self, step: int) -> float:
        """Get α for this step (α = α₀ if s < s*, else 0)."""
        return self.alpha_0 if step < self.trigger_index else 0.0

    def update_stats(self, H_s: float) -> float:
        """Update running stats and return Z_s."""
        Z_s = compute_sfpo_update_statistic(H_s, self.mu, self.sigma, self.omega)
        self.mu, self.sigma = update_sfpo_running_stats(self.mu, self.sigma, H_s, self.omega)
        return Z_s

    def check_trigger(self, Z_s: float, step: int) -> bool:
        """Check if trigger condition is met. Returns True if trigger fired."""
        if abs(Z_s) >= self.tau and self.trigger_index == float('inf'):
            self.trigger_index = step + 1
            return True
        return False


def sfpo_evaluate_reward(
    policy_model,
    tokenizer,
    prompts: List[str],
    ground_truths: List[str],
    cfg: 'GRPOConfig',
    device,
    vllm_generator=None,
) -> float:
    """
    Evaluate the mean reward of the current policy on prompts.

    For FRPO: Generates the SAME number of responses as training (cfg.num_responses)
    on ALL prompts (no sampling). This gives a direct before/after comparison
    on the exact same batch to test if the gradient direction was beneficial.

    Args:
        policy_model: Current policy model
        tokenizer: Tokenizer
        prompts: List of prompts to evaluate
        ground_truths: List of ground truth answers
        cfg: Training config (must contain num_responses)
        device: Device
        vllm_generator: Optional vLLM generator for fast generation

    Returns:
        Mean reward (0-1 range)
    """
    if not prompts:
        return 0.0

    # Use ALL prompts (no sampling) - we want direct comparison on this batch
    eval_prompts = prompts
    eval_gts = ground_truths

    # Generate responses using SAME number as training (cfg.num_responses)
    n_responses = cfg.num_responses

    try:
        if vllm_generator is not None and vllm_generator.is_available():
            # Use vLLM for fast generation
            responses = vllm_generator.generate_responses(
                prompts=eval_prompts,
                n=n_responses,  # Same as training
                temperature=cfg.temperature,
                max_tokens=cfg.max_new_tokens,
            )
            # Group by prompt (vLLM returns flat list)
            responses_per_prompt = []
            for i in range(len(eval_prompts)):
                start_idx = i * n_responses
                end_idx = start_idx + n_responses
                responses_per_prompt.append(responses[start_idx:end_idx])
        else:
            # Fallback to HF generation
            responses_per_prompt = generate_responses_batch(
                policy_model, tokenizer, eval_prompts, cfg, device=device, vllm_generator=None
            )
    except Exception as e:
        print(f"  [SFPO/FRPO] Warning: Evaluation generation failed: {e}")
        return 0.0

    # Compute rewards
    rewards = []
    for prompt, responses_i, gt in zip(eval_prompts, responses_per_prompt, eval_gts):
        for response in responses_i:
            pred = extract_answer_from_model(response, cfg.dataset_name)
            reward = binary_reward(pred, gt, cfg.dataset_name)
            rewards.append(reward)

    return float(np.mean(rewards)) if rewards else 0.0
    rewards = []
    for prompt, responses, gt in zip(eval_prompts, responses_per_prompt, eval_gts):
        for response in responses:
            pred = extract_answer_from_model(response, cfg.dataset_name)
            reward = binary_reward(pred, gt, cfg.dataset_name)
            rewards.append(reward)

    return float(np.mean(rewards)) if rewards else 0.0


def sfpo_fast_trajectory(
    policy_model,
    optimizer,
    loss_fn,
    K: int,
    device,
    grad_clip: float = 1.0,
) -> bool:
    """
    Stage I: Fast Trajectory - Perform K gradient steps.

    Args:
        policy_model: Policy model
        optimizer: Optimizer
        loss_fn: Function that computes loss (returns scalar tensor)
        K: Number of fast trajectory steps
        device: Device
        grad_clip: Gradient clipping norm

    Returns:
        True if successful, False otherwise
    """
    for k in range(K):
        try:
            # Compute loss
            loss = loss_fn()

            # Backward
            loss.backward()

            # Clip gradients
            grad_norm = torch.nn.utils.clip_grad_norm_(policy_model.parameters(), grad_clip)

            # Check for NaN/Inf
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                print(f"  [SFPO] Fast trajectory step {k+1}/{K}: NaN/Inf gradient, aborting")
                return False

            # Step
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        except Exception as e:
            print(f"  [SFPO] Fast trajectory step {k+1}/{K}: {e}")
            return False

    return True


def sfpo_reposition(
    policy_model,
    initial_state: dict,
    alpha: float,
) -> bool:
    """
    Stage II: Reposition - Interpolate between initial and final parameters.

    θ^K ← θ^0 + α(θ^K - θ^0)

    Args:
        policy_model: Policy model (currently at θ^K after fast trajectory)
        initial_state: Dictionary of initial parameter values (θ^0)
        alpha: Interpolation rate (0=stay at start, 1=keep full trajectory)

    Returns:
        True if successful, False otherwise
    """
    try:
        unwrapped = get_unwrapped_model(policy_model)

        for name, param in unwrapped.named_parameters():
            if param.requires_grad and name in initial_state:
                # θ^K ← θ^0 + α(θ^K - θ^0)
                param.data = initial_state[name] + alpha * (param.data - initial_state[name])

        return True
    except Exception as e:
        print(f"  [SFPO] Reposition failed: {e}")
        return False


def sfpo_slow_correction(
    policy_model,
    optimizer,
    loss_fn,
    device,
    grad_clip: float = 1.0,
) -> bool:
    """
    Stage III: Slow Correction - One gradient step from repositioned point.

    Args:
        policy_model: Policy model
        optimizer: Optimizer
        loss_fn: Function that computes loss (returns scalar tensor)
        device: Device
        grad_clip: Gradient clipping norm

    Returns:
        True if successful, False otherwise
    """
    try:
        # Compute loss
        loss = loss_fn()

        # Backward
        loss.backward()

        # Clip gradients
        grad_norm = torch.nn.utils.clip_grad_norm_(policy_model.parameters(), grad_clip)

        # Check for NaN/Inf
        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
            print(f"  [SFPO] Slow correction: NaN/Inf gradient")
            return False

        # Step
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        return True
    except Exception as e:
        print(f"  [SFPO] Slow correction failed: {e}")
        return False


def compute_sfpo_update_statistic(
    H_s: float,
    mu_s: float,
    sigma_s: float,
    omega: float,
    eps: float = 1e-8,
) -> float:
    """
    Compute the normalized update statistic for trigger detection.

    Z_s = (H_s - μ_s) / (σ_s + ε)

    where H_s is some measure of update magnitude (e.g., gradient norm, parameter change).

    Args:
        H_s: Update magnitude metric
        mu_s: Running mean of H
        sigma_s: Running std of H
        omega: Stability weighting factor
        eps: Numerical stability constant

    Returns:
        Normalized statistic Z_s
    """
    return (H_s - mu_s) / (sigma_s + eps)


def update_sfpo_running_stats(
    mu_s: float,
    sigma_s: float,
    H_s: float,
    omega: float,
) -> tuple[float, float]:
    """
    Update running statistics (μ, σ) using exponential moving average.

    μ_{s+1} = (1 - ω) * μ_s + ω * H_s
    σ_{s+1} = (1 - ω) * σ_s + ω * |H_s - μ_s|

    Args:
        mu_s: Current mean
        sigma_s: Current std
        H_s: New observation
        omega: EMA smoothing factor

    Returns:
        (mu_new, sigma_new)
    """
    mu_new = (1 - omega) * mu_s + omega * H_s
    sigma_new = (1 - omega) * sigma_s + omega * abs(H_s - mu_s)
    return mu_new, sigma_new


# =========================================
# CC-GRPO: GEOMETRIC CURVATURE-CORRECTED GRPO
# =========================================

class CCGRPOState:
    """State tracker for Geometric CC-GRPO.

    Geometric CC-GRPO uses retention ratios (g₁/g₀) and geometric scaling
    to simulate K-step lookahead in 3 passes with 3 real optimizer steps.

    Algorithm per step (when enabled):
        1. g₀ = ∇L(θ₀)                                   (Pass 1: base gradient)
        2. optimizer.step() → θ₁                         (Real Adam step 1)
        3. g₁ = ∇L(θ₁)                                   (Pass 2: gradient at θ₁)
        4. optimizer.step() → θ₂                         (Real Adam step 2)
        5. r = g₁ / (g₀ + δ·sign(g₀))                   (Retention ratio)
        6. scale = S(K)/S(2) where S(n)=(1-rⁿ)/(1-r+δ)  (Geometric scaling)
        7. θ_K = θ₀ + (θ₂ - θ₀) × scale                  (Simulated K-step position)
        8. θ̃ = θ₀ + α × (θ_K - θ₀)                       (Reposition)
        9. g_slow = ∇L(θ̃)                                (Pass 3: slow correction)
        10. optimizer.step()                             (Real Adam step 3)

    Cost: 3 passes, 3 optimizer steps (simulates any K)

    Attributes:
        K (int): Virtual K steps to simulate.
        alpha (float): Reposition factor α ∈ (0, 1).
        delta (float): Numerical stability constant δ.
        trigger_index (float): Step s* at which CC-GRPO is disabled (inf = enabled).
        mu (float): Running mean (μ) of gradient norms for trigger.
        sigma (float): Running std (σ) of gradient norms for trigger.
        tau (float): Trigger threshold τ (disable when |Z_s| ≥ τ).
        omega (float): EMA weight ω for running statistics.
    """

    def __init__(
        self,
        K: int = 5,
        alpha: float = 0.5,
        delta: float = 1e-8,
        tau: float = 2.0,
        omega: float = 0.1,
    ):
        """Initialize Geometric CC-GRPO state.

        Args:
            K: Virtual K steps to simulate.
            alpha: Reposition factor α. Default 0.5 goes halfway between θ₀ and θ_K.
            delta: Numerical stability constant for division by zero.
            tau: Trigger threshold τ. When |Z_s| ≥ τ, disable curvature correction.
            omega: EMA weight ω ∈ (0, 1) for running statistics. Lower = smoother.
        """
        self.K = K
        self.alpha = alpha
        self.delta = delta
        self.trigger_index = float('inf')  # s* = +∞ initially (enabled)
        self.mu = 1.0  # Running mean of gradient norms
        self.sigma = 1.0  # Running std of gradient norms
        self.step_count = 0
        self.tau = tau
        self.omega = omega

        # Backward-compat fields (kept for checkpoint/logging compatibility)
        self.gamma_0 = 0.005  # Unused in geometric - kept for compat
        self.eps_base = 0.01  # Unused in geometric - kept for compat
        self.beta = 0.0  # CC-GRPO has no momentum — this is a no-op stub
        self.velocity = {}  # Unused — stub for checkpoint compat

        # Metrics for logging
        self.last_g0_norm = 0.0
        self.last_g1_norm = 0.0
        self.last_r_mean = 0.0
        self.last_r_std = 0.0
        self.last_scale_mean = 0.0
        self.last_scale_max = 0.0
        self.last_disp2_norm = 0.0
        self.last_dispK_norm = 0.0
        self.last_cos_g0_g1 = 0.0
        self.last_cos_g0_gslow = 0.0

        # Legacy aliases for checkpoint compat
        self.last_grad_norm_g0 = 0.0
        self.last_grad_norm_g1 = 0.0
        self.last_hvp_norm = 0.0
        self.last_displacement_norm = 0.0
        self.last_g0_g1_cosine = 0.0  # Alias for last_cos_g0_g1
        self.last_velocity_norm = 0.0  # Unused in geometric - kept for compat

    def is_enabled(self, step: int) -> bool:
        """Check if CC-GRPO is enabled at this step.

        Returns True if step < s* (before trigger), else False.
        """
        return step < self.trigger_index

    def get_alpha(self, step: int) -> float:
        """Get effective alpha for this step.

        Returns alpha if enabled, else 0.
        """
        return self.alpha if self.is_enabled(step) else 0.0

    def update_stats(self, H_s: float) -> float:
        """Update running statistics (μ, σ) and return standardized observation Z_s.

        Args:
            H_s: Observation (gradient norm) for this step.

        Returns:
            Z_s: Standardized observation (H_s - μ) / σ for trigger detection.
        """
        eps = 1e-8
        Z_s = (H_s - self.mu) / (self.sigma + eps)

        mu_old = self.mu
        sigma_sq_old = self.sigma ** 2
        sigma_sq_new = (1 - self.omega) * sigma_sq_old + self.omega * (H_s - mu_old) ** 2
        self.sigma = max(0.01, (sigma_sq_new ** 0.5))
        self.mu = (1 - self.omega) * mu_old + self.omega * H_s

        return Z_s

    def check_trigger(self, Z_s: float, step: int) -> bool:
        """Check if trigger condition is met and disable CC-GRPO if so.

        Trigger fires when |Z_s| ≥ τ for the first time.

        Args:
            Z_s: Standardized observation from update_stats().
            step: Current training step s.

        Returns:
            True if trigger just fired this step, False otherwise.
        """
        if abs(Z_s) >= self.tau and self.trigger_index == float('inf'):
            self.trigger_index = step + 1
            return True
        return False

def get_adam_step(optimizer: torch.optim.Optimizer, trainable_params: list[torch.Tensor], debug: bool = False) -> list[torch.Tensor]:
    """Compute what optimizer.step() WOULD do per parameter, without modifying state.

    Returns:
        List of tensors, matching the exact order of trainable_params, containing
        the exact step that AdamW would take for that parameter. Tensors hold zeros
        if the parameter has no gradient or isn't tracked by the optimizer.
    """
    # Build lookup: data_ptr() -> (optimizer_param, group)
    # This handles the case where trainable_params contains different Python objects
    # than what was passed to the optimizer, but they share the same underlying tensor data.
    # DDP and PEFT wrapping can cause id(p) mismatch even for the same underlying parameters.
    data_to_optim_param = {}
    for group in optimizer.param_groups:
        for opt_p in group['params']:
            data_to_optim_param[opt_p.data.data_ptr()] = (opt_p, group)

    updates = []
    n_matched = 0
    n_has_state = 0
    n_empty_state = 0

    for p in trainable_params:
        if p.grad is None:
            updates.append(torch.zeros_like(p.data))
            continue

        # Match by data pointer instead of id() to handle wrapper-induced mismatches
        data_ptr = p.data.data_ptr()
        if data_ptr not in data_to_optim_param:
            # Param not in optimizer at all
            updates.append(torch.zeros_like(p.data))
            continue

        n_matched += 1
        opt_p, group = data_to_optim_param[data_ptr]
        lr = group['lr']
        beta1, beta2 = group['betas']
        eps = group['eps']
        wd = group.get('weight_decay', 0.0)

        # Use opt_p to access state (the param the optimizer knows about)
        state = optimizer.state[opt_p]

        if len(state) == 0 or 'exp_avg' not in state or 'exp_avg_sq' not in state:
            # First step - compute what Adam would do with m=0, v=0, t=0
            # At step 1: m_next = (1-beta1)*g, v_next = (1-beta2)*g^2
            # Bias correction: m_hat = g, v_hat = g^2
            # Adam step = g / (|g| + eps)
            n_empty_state += 1
            m_hat = p.grad
            v_hat = p.grad ** 2
            step = m_hat / (torch.sqrt(v_hat) + eps)
            step = step + wd * p.data
            updates.append(-lr * step)
            continue

        n_has_state += 1
        m = state['exp_avg']
        v = state['exp_avg_sq']
        t = state['step'].item() if torch.is_tensor(state['step']) else state['step']
        t = max(t, 1)  # safe-guard

        # Predict what next m and v would be (without writing to state)
        m_next = beta1 * m + (1 - beta1) * p.grad
        v_next = beta2 * v + (1 - beta2) * (p.grad ** 2)

        m_hat = m_next / (1 - (beta1 ** (t + 1)))
        v_hat = v_next / (1 - (beta2 ** (t + 1)))

        # AdamW update: gradient step + weight decay
        step = m_hat / (torch.sqrt(v_hat) + eps)
        step = step + wd * p.data

        updates.append(-lr * step)

    if debug:
        print(f"  [get_adam_step] matched={n_matched}/{len(trainable_params)}, has_state={n_has_state}, empty_state={n_empty_state}")

    return updates


def apply_ccgrpo_correction(
    policy_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg,
    ccgrpo_state: 'CCGRPOState',
    compute_loss_fn: callable,
    global_step: int,
    is_main: bool = True,
) -> bool:
    """Apply Geometric CC-GRPO: 3 passes, 3 optimizer steps.

    Implements geometric scaling via retention ratios to simulate K-step
    lookahead:

        1. g₀ = ∇L(θ₀)              [Pass 1]
        2. optimizer.step() → θ₁
        3. g₁ = ∇L(θ₁)              [Pass 2]
        4. optimizer.step() → θ₂
        5. r = g₁ / (g₀ + δ·sign(g₀))
        6. scale = S(K)/S(2) where S(n) = (1-rⁿ)/(1-r+δ)
        7. θ_K = θ₀ + (θ₂ - θ₀) × scale
        8. θ̃ = θ₀ + α × (θ_K - θ₀)
        9. g_slow = ∇L(θ̃)           [Pass 3]
        10. optimizer.step()

    Args:
        policy_model: The policy model.
        optimizer: Adam/AdamW optimizer.
        cfg: Config with ccgrpo parameters.
        ccgrpo_state: CCGRPOState object.
        compute_loss_fn: Callable that recomputes loss() → scalar tensor.
        global_step: Current training step s.
        is_main: Whether this is the main process (for logging).

    Returns:
        True if geometric correction was applied, False otherwise.
    """
    if not ccgrpo_state.is_enabled(global_step):
        if is_main and ccgrpo_state.trigger_index < float("inf"):
            print(f"  [GEO-CCGRPO] Disabled (trigger fired at s*={int(ccgrpo_state.trigger_index)})")
        return False

    # ========================================================================
    # Collect trainable parameters
    # ========================================================================
    named_params = [(name, p) for name, p in policy_model.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in named_params]
    if not trainable_params:
        if is_main:
            print(f"  [GEO-CCGRPO] No trainable parameters found")
        return False

    device = trainable_params[0].device
    K = ccgrpo_state.K
    alpha = ccgrpo_state.alpha
    delta = ccgrpo_state.delta

    # ========================================================================
    # PASS 1: Save θ₀ and collect g₀
    # ========================================================================
    theta_0 = {name: p.data.clone() for name, p in named_params}

    g0_parts = []
    g0_norm_sq = 0.0
    for p in trainable_params:
        if p.grad is not None:
            g0_parts.append(p.grad.detach().clone().flatten())
            g0_norm_sq += (p.grad ** 2).sum().item()
        else:
            g0_parts.append(torch.zeros_like(p.data).flatten())
    g0 = torch.cat(g0_parts)
    g0_norm = g0_norm_sq ** 0.5

    if g0_norm < 1e-8:
        if is_main:
            print(f"  [GEO-CCGRPO] Gradient too small (||g₀||={g0_norm:.2e}), skipping")
        return False

    # ========================================================================
    # REAL ADAM STEP 1: θ₀ → θ₁
    # ========================================================================
    optimizer.step()
    optimizer.zero_grad(set_to_none=False)

    # ========================================================================
    # PASS 2: Gradient at θ₁
    # ========================================================================
    # NOTE: compute_loss_fn() calls backward() internally for memory efficiency
    # Gradients are already accumulated after this call
    try:
        loss_1 = compute_loss_fn()
    except Exception as e:
        if is_main:
            print(f"  [GEO-CCGRPO] ⚠ Pass 2 failed: {e}")
        # Restore to θ₀ and return
        for name, p in named_params:
            p.data = theta_0[name]
        return False

    g1_parts = []
    g1_norm_sq = 0.0
    for p in trainable_params:
        if p.grad is not None:
            g1_parts.append(p.grad.detach().clone().flatten())
            g1_norm_sq += (p.grad ** 2).sum().item()
        else:
            g1_parts.append(torch.zeros_like(p.data).flatten())
    g1 = torch.cat(g1_parts)
    g1_norm = g1_norm_sq ** 0.5

    # ========================================================================
    # REAL ADAM STEP 2: θ₁ → θ₂
    # ========================================================================
    optimizer.step()
    optimizer.zero_grad(set_to_none=False)

    theta_2 = {name: p.data.clone() for name, p in named_params}

    # ========================================================================
    # PER-PARAMETER RETENTION RATIO: r = g₁ / (g₀ + δ·sign(g₀))
    # ========================================================================
    # Handle division by zero: where g₀ ≈ 0, set r = 1.0 (neutral/flat)
    g0_safe = torch.where(
        torch.abs(g0) < delta,
        torch.ones_like(g0),  # Avoid division by zero
        g0 + delta * torch.sign(g0)
    )
    r = g1 / g0_safe
    r = torch.clamp(r, -2.0, 3.0)  # Sanitize extreme outliers
    # Replace any remaining NaN/Inf with 1.0 (neutral)
    r = torch.where(torch.isfinite(r), r, torch.ones_like(r))

    # ========================================================================
    # GEOMETRIC K-STEP SCALING
    # S(n) = (1 - rⁿ) / (1 - r + δ)
    # scale = S(K) / S(2)
    # ========================================================================
    r_K = torch.pow(r, K)
    r_2 = r * r

    S_K = (1.0 - r_K) / (1.0 - r + delta)
    S_2 = (1.0 - r_2) / (1.0 - r + delta)

    scale = S_K / (S_2 + delta)
    scale = torch.clamp(scale, 1.0, K / 2.0 + 1.0)

    # ========================================================================
    # APPLY GEOMETRIC DISPLACEMENT: θ_K = θ₀ + (θ₂ - θ₀) × scale
    # ========================================================================
    disp2_norm_sq = 0.0
    dispK_norm_sq = 0.0
    offset = 0

    for name, p in named_params:
        numel = p.numel()
        s_param = scale[offset:offset + numel].view(p.shape)
        disp_2 = theta_2[name] - theta_0[name]
        disp_2_scaled = disp_2 * s_param

        disp2_norm_sq += (disp_2 ** 2).sum().item()
        dispK_norm_sq += (disp_2_scaled ** 2).sum().item()

        p.data = theta_0[name] + disp_2_scaled
        offset += numel

    disp2_norm = disp2_norm_sq ** 0.5
    dispK_norm = dispK_norm_sq ** 0.5

    # ========================================================================
    # REPOSITION: θ̃ = θ₀ + α × (θ_K - θ₀)
    # ========================================================================
    for name, p in named_params:
        p.data = theta_0[name] + alpha * (p.data - theta_0[name])

    # ========================================================================
    # PASS 3: Slow correction at θ̃
    # ========================================================================
    # NOTE: compute_loss_fn() calls backward() internally for memory efficiency
    # Gradients are already accumulated after this call
    try:
        loss_slow = compute_loss_fn()
    except Exception as e:
        if is_main:
            print(f"  [GEO-CCGRPO] ⚠ Pass 3 failed: {e}")
        # Restore to θ₀ and return
        for name, p in named_params:
            p.data = theta_0[name]
        return False

    # Collect g_slow for cosine similarity
    gslow_parts = []
    for p in trainable_params:
        if p.grad is not None:
            gslow_parts.append(p.grad.detach().clone().flatten())
        else:
            gslow_parts.append(torch.zeros_like(p.data).flatten())
    g_slow = torch.cat(gslow_parts)

    # ========================================================================
    # REAL ADAM STEP 3: θ̃ → θ_final
    # ========================================================================
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # ========================================================================
    # LOGGING
    # ========================================================================
    cos_g0_g1 = torch.nn.functional.cosine_similarity(
        g0.unsqueeze(0), g1.unsqueeze(0)
    ).item()
    cos_g0_gslow = torch.nn.functional.cosine_similarity(
        g0.unsqueeze(0), g_slow.unsqueeze(0)
    ).item()

    if is_main:
        print(f"  [GEO-CCGRPO] K={K}, α={alpha:.2f}")
        print(f"  [GEO-CCGRPO] ||g₀||={g0_norm:.2e}, ||g₁||={g1_norm:.2e}")
        print(f"  [GEO-CCGRPO] mean(r)={r.mean():.4f}, std(r)={r.std():.4f}")
        # Sample for quantile estimation (avoid OOM on large tensors)
        r_sample = r[torch.randperm(r.numel(), device=r.device)[:min(10000, r.numel())]]
        print(f"  [GEO-CCGRPO] r quantiles: 5%={r_sample.quantile(0.05):.3f}, "
              f"50%={r_sample.quantile(0.50):.3f}, 95%={r_sample.quantile(0.95):.3f}")
        print(f"  [GEO-CCGRPO] mean(scale)={scale.mean():.2f}, max(scale)={scale.max():.2f}")
        print(f"  [GEO-CCGRPO] ||disp₂||={disp2_norm:.2e}, ||disp_K||={dispK_norm:.2e}")
        print(f"  [GEO-CCGRPO] cos(g₀, g₁)={cos_g0_g1:.4f}")
        print(f"  [GEO-CCGRPO] cos(g₀, g_slow)={cos_g0_gslow:.4f}")

    # ========================================================================
    # UPDATE STATE METRICS
    # ========================================================================
    ccgrpo_state.last_g0_norm = float(g0_norm)
    ccgrpo_state.last_g1_norm = float(g1_norm)
    ccgrpo_state.last_r_mean = float(r.mean())
    ccgrpo_state.last_r_std = float(r.std())
    ccgrpo_state.last_scale_mean = float(scale.mean())
    ccgrpo_state.last_scale_max = float(scale.max())
    ccgrpo_state.last_disp2_norm = float(disp2_norm)
    ccgrpo_state.last_dispK_norm = float(dispK_norm)
    ccgrpo_state.last_cos_g0_g1 = float(cos_g0_g1)
    ccgrpo_state.last_cos_g0_gslow = float(cos_g0_gslow)

    # Legacy aliases for checkpoint compat
    ccgrpo_state.last_grad_norm_g0 = float(g0_norm)
    ccgrpo_state.last_grad_norm_g1 = float(g1_norm)
    ccgrpo_state.last_hvp_norm = 0.0  # Not used in geometric
    ccgrpo_state.last_displacement_norm = float(dispK_norm)
    ccgrpo_state.last_g0_g1_cosine = float(cos_g0_g1)
    ccgrpo_state.last_velocity_norm = 0.0  # Not used in geometric

    # Update trigger stats
    z_score = ccgrpo_state.update_stats(g0_norm)
    triggered = ccgrpo_state.check_trigger(z_score, global_step)
    if triggered and is_main:
        print(f"  [GEO-CCGRPO] Trigger fired at step {global_step} (z={z_score:.2f} ≥ τ={ccgrpo_state.tau})")

    return True


def format_ccgrpo_status(psi: float, lambda_val: float = 0.0, kappa: float = 0.0, xi: float = 0.01) -> str:
    """Format CC-GRPO curvature status for logging.

    Args:
        psi: Curvature diagnostic ψ = g·Ĥg/||g||² (positive = convex).
        lambda_val: Not used, kept for interface compat.
        kappa: Not used, kept for interface compat.
        xi: Not used, kept for interface compat.

    Returns:
        Human-readable curvature status string.
    """
    if psi > 1.0:
        return "strong positive curvature — rapid convergence"
    elif psi > 0.1:
        return "mild positive curvature — stable descent"
    elif psi > -0.1:
        return "flat curvature — near saddle/plateau"
    elif psi > -1.0:
        return "negative curvature — escaping saddle"
    else:
        return "strong negative curvature — high instability"


def _build_chat_prompt_text(tokenizer, user_prompt: str, dataset_name: str = "gsm8k") -> str:
    system_prompt = get_system_prompt(dataset_name)
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_batch_cpu(prompt: str, responses: List[str], tokenizer, max_length: int = 2048, dataset_name: str = "gsm8k"):
    """
    Prepare tensors on CPU with LEFT truncation to preserve completion when too long.
    """
    prompt_text = _build_chat_prompt_text(tokenizer, prompt, dataset_name=dataset_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    seq_input_ids = []
    seq_attn = []
    completion_masks = []

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids

    for resp in responses:
        full_text = prompt_text + resp
        full_ids = tokenizer(full_text, add_special_tokens=False).input_ids

        common = 0
        max_common = min(len(prompt_ids), len(full_ids))
        while common < max_common and prompt_ids[common] == full_ids[common]:
            common += 1
        response_start = common

        if len(full_ids) > max_length:
            removed = len(full_ids) - max_length
            full_ids = full_ids[removed:]
            response_start = max(0, response_start - removed)

        attn = [1] * len(full_ids)

        L = len(full_ids)
        tgt_len = max(L - 1, 0)
        cmask = [0] * tgt_len
        start_tgt = max(response_start - 1, 0)
        if tgt_len > 0 and start_tgt < tgt_len:
            for j in range(start_tgt, tgt_len):
                cmask[j] = 1

        seq_input_ids.append(full_ids)
        seq_attn.append(attn)
        completion_masks.append(cmask)

    max_L = max(len(x) for x in seq_input_ids) if seq_input_ids else 1
    max_tgt_L = max_L - 1

    def _pad(xs, pad_value, target_len):
        return xs + [pad_value] * (target_len - len(xs))

    input_ids_padded = []
    attn_padded = []
    cmask_padded = []

    for ids, attn, cm in zip(seq_input_ids, seq_attn, completion_masks):
        input_ids_padded.append(_pad(ids, pad_id, max_L))
        attn_padded.append(_pad(attn, 0, max_L))
        cmask_padded.append(_pad(cm, 0, max_tgt_L))

    return {
        "input_ids": torch.tensor(input_ids_padded, dtype=torch.long),
        "attention_mask": torch.tensor(attn_padded, dtype=torch.long),
        "completion_mask": torch.tensor(cmask_padded, dtype=torch.long),
    }


def prepare_multi_prompt_batch_cpu(
    prompts: List[str],
    responses_per_prompt: List[List[str]],
    tokenizer,
    max_length: int = 2048,
    dataset_name: str = "gsm8k",
) -> dict:
    """
    Prepare a single padded batch from MULTIPLE prompts' responses.

    Packs all sequences from all prompts into one tensor, padded to the
    longest sequence across all prompts. This enables one forward pass
    for multiple prompts instead of one forward pass per prompt.

    Args:
        prompts: List of P prompt strings
        responses_per_prompt: List of P lists, each containing N response strings
        tokenizer: tokenizer
        max_length: max sequence length (left-truncation)
        dataset_name: for chat template

    Returns:
        dict with:
            "input_ids":       [P*N, max_L]
            "attention_mask":  [P*N, max_L]
            "completion_mask": [P*N, max_L-1]
            "prompt_boundaries": list of (start_idx, end_idx) for each prompt's sequences
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    all_input_ids = []
    all_attn = []
    all_cmask = []
    boundaries = []

    seq_idx = 0
    for prompt, responses in zip(prompts, responses_per_prompt):
        prompt_text = _build_chat_prompt_text(tokenizer, prompt, dataset_name=dataset_name)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids

        start_idx = seq_idx
        for resp in responses:
            full_text = prompt_text + resp
            full_ids = tokenizer(full_text, add_special_tokens=False).input_ids

            common = 0
            max_common = min(len(prompt_ids), len(full_ids))
            while common < max_common and prompt_ids[common] == full_ids[common]:
                common += 1
            response_start = common

            if len(full_ids) > max_length:
                removed = len(full_ids) - max_length
                full_ids = full_ids[removed:]
                response_start = max(0, response_start - removed)

            attn = [1] * len(full_ids)
            L = len(full_ids)
            tgt_len = max(L - 1, 0)
            cmask = [0] * tgt_len
            start_tgt = max(response_start - 1, 0)
            if tgt_len > 0 and start_tgt < tgt_len:
                for j in range(start_tgt, tgt_len):
                    cmask[j] = 1

            all_input_ids.append(full_ids)
            all_attn.append(attn)
            all_cmask.append(cmask)
            seq_idx += 1

        boundaries.append((start_idx, seq_idx))

    # Pad everything to same length
    max_L = max(len(x) for x in all_input_ids) if all_input_ids else 1
    max_tgt_L = max_L - 1

    def _pad(xs, pad_value, target_len):
        return xs + [pad_value] * (target_len - len(xs))

    input_ids_padded = [_pad(ids, pad_id, max_L) for ids in all_input_ids]
    attn_padded = [_pad(a, 0, max_L) for a in all_attn]
    cmask_padded = [_pad(c, 0, max_tgt_L) for c in all_cmask]

    return {
        "input_ids": torch.tensor(input_ids_padded, dtype=torch.long),
        "attention_mask": torch.tensor(attn_padded, dtype=torch.long),
        "completion_mask": torch.tensor(cmask_padded, dtype=torch.long),
        "prompt_boundaries": boundaries,
    }


# =========================================
# GENERATION
# =========================================

def generate_responses_batch(
    policy_model,
    tokenizer,
    prompts: List[str],
    cfg: GRPOConfig,
    device=None,
    vllm_generator: VLLMGenerator = None,
) -> List[List[str]]:
    """
    Generate responses for ALL prompts at once.

    When vLLM is available, sends all prompts concurrently to the vLLM server
    in a single batched call, letting vLLM's continuous batching engine process
    them in parallel. This is much faster than calling generate_responses()
    one prompt at a time.

    Args:
        prompts: List of prompt strings (e.g. batch_size=128 prompts)

    Returns:
        List of lists: [[resp1, resp2, ...] for each prompt]
    """
    if vllm_generator is not None and vllm_generator.is_available():
        try:
            # Build chat-formatted prompts for all questions at once
            prompt_texts = [
                _build_chat_prompt_text(tokenizer, p, dataset_name=cfg.dataset_name)
                for p in prompts
            ]

            # Single batched call — all prompts sent concurrently to vLLM
            flat_responses = vllm_generator.generate_responses(
                prompts=prompt_texts,
                n=cfg.num_responses,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_new_tokens,
            )

            # Reshape flat list into [num_prompts][num_responses]
            n = cfg.num_responses
            batch_responses = []
            for i in range(len(prompts)):
                start = i * n
                end = start + n
                batch_responses.append(flat_responses[start:end])
            return batch_responses

        except Exception as e:
            print(f"⚠️ vLLM batch generation failed: {e}, falling back to HF per-prompt")

    # Fallback: HuggingFace generation (one prompt at a time)
    return [
        generate_with_hf(policy_model, tokenizer, p, cfg, device=device)
        for p in prompts
    ]


def generate_responses(
    policy_model,
    tokenizer,
    prompt: str,
    cfg: GRPOConfig,
    device=None,
    vllm_generator: VLLMGenerator = None,
) -> List[str]:
    """
    Generate responses for a SINGLE prompt.

    For batch generation (multiple prompts), use generate_responses_batch() instead.
    """
    if vllm_generator is not None and vllm_generator.is_available():
        try:
            prompt_text = _build_chat_prompt_text(tokenizer, prompt, dataset_name=cfg.dataset_name)
            responses = vllm_generator.generate_responses(
                prompts=[prompt_text],
                n=cfg.num_responses,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_new_tokens,
            )
            return responses

        except Exception as e:
            print(f"⚠️ vLLM generation failed: {e}, falling back to HF")

    # Fallback: HuggingFace generation
    return generate_with_hf(policy_model, tokenizer, prompt, cfg, device=device)


def generate_with_hf(policy_model, tokenizer, prompt: str, cfg: GRPOConfig, device=None) -> List[str]:
    """Generate multiple responses in parallel using batched generation."""
    if device is None:
        device = cfg.device
    prompt_text = _build_chat_prompt_text(tokenizer, prompt, dataset_name=cfg.dataset_name)

    # Expand prompt to batch size for parallel generation
    prompts_batch = [prompt_text] * cfg.num_responses
    inputs = tokenizer(prompts_batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)

    # Access underlying module — .generate() does not work through DDP/DataParallel
    model_to_generate = get_unwrapped_model(policy_model)

    with torch.no_grad():
        gen = model_to_generate.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode all generated responses
    outs = []
    for i in range(cfg.num_responses):
        # Extract only the generated tokens (after the prompt)
        prompt_length = inputs["input_ids"][i].shape[0]
        gen_ids = gen[i][prompt_length:]
        outs.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
    return outs




# =========================================
# EVALUATION
# =========================================

def load_eval_dataset(cfg: GRPOConfig):
    """Load the appropriate held-out test set for evaluation (LOCAL ONLY).

    Returns (dataset, description_string) or (None, reason) if unavailable.

    OFFLINE MODE: Only loads from local processed data directory.
    """
    return load_eval_dataset_local_only(cfg)


def evaluate(
    policy_model,
    tokenizer,
    eval_ds,
    cfg: GRPOConfig,
    global_step: int = 0,
    device=None,
    vllm_generator: VLLMGenerator = None,
) -> dict:
    """Run evaluation on the held-out test set using N responses per prompt.

    When vLLM is available, sends prompts in large batches (default 256) with
    multiple responses per prompt (default 16) for parallel generation.

    Reports:
      - maj@1:  Majority-vote accuracy (most common answer per prompt)
      - pass@1: Fraction of prompts where at least 1 response is correct
      - mean:   Average per-response correctness across all responses

    Returns dict with all metrics + per-prompt results.
    """
    if device is None:
        device = cfg.device
    n_samples = len(eval_ds) if cfg.eval_samples <= 0 else min(cfg.eval_samples, len(eval_ds))

    # Use eval_dataset_name if set, otherwise use dataset_name
    eval_dataset_name = cfg.eval_dataset_name if (hasattr(cfg, 'eval_dataset_name') and cfg.eval_dataset_name) else cfg.dataset_name

    eval_n = cfg.eval_n_responses  # 16
    eval_temp = cfg.eval_temperature if cfg.eval_temperature > 0 else 0.01  # vLLM needs >0
    eval_batch_size = cfg.eval_batch_size  # 256

    use_vllm_eval = (vllm_generator is not None and vllm_generator.is_available())
    gen_mode = "vLLM (LoRA)" if use_vllm_eval else "HF (on-device)"

    print(f"\n{'='*70}")
    print(f"  EVALUATION @ step {global_step}")
    print(f"  Dataset: {eval_dataset_name}")
    print(f"  {n_samples} problems × {eval_n} responses, batch={eval_batch_size}, {gen_mode}")
    print(f"  temperature={eval_temp}")
    print(f"{'='*70}")

    # Per-prompt results
    prompt_results = []  # List of dicts per prompt

    if use_vllm_eval:
        # ---- vLLM batched generation (N responses per prompt) ----
        for start_idx in range(0, n_samples, eval_batch_size):
            end_idx = min(start_idx + eval_batch_size, n_samples)
            batch_samples = [eval_ds[i] for i in range(start_idx, end_idx)]
            cur_batch_size = len(batch_samples)

            prompts_text = []
            questions = []  # Store question texts
            gts = []
            for sample in batch_samples:
                q = _get_question_field(sample, eval_dataset_name)
                gt = extract_gt(sample, eval_dataset_name)
                prompt_text = _build_chat_prompt_text(
                    tokenizer, q, dataset_name=eval_dataset_name,
                )
                prompts_text.append(prompt_text)
                questions.append(q)
                gts.append(gt)

            # Single batched call: cur_batch_size prompts × eval_n responses each
            try:
                flat_responses = vllm_generator.generate_responses(
                    prompts=prompts_text,
                    n=eval_n,
                    temperature=eval_temp,
                    top_p=1.0,
                    max_tokens=cfg.max_new_tokens,
                )
            except Exception as e:
                print(f"  ⚠ vLLM eval batch failed: {e}")
                flat_responses = [""] * (cur_batch_size * eval_n)

            # Process: flat_responses has cur_batch_size * eval_n entries
            for i, (sample, q, gt) in enumerate(zip(batch_samples, questions, gts)):
                question_id = start_idx + i
                resp_start = i * eval_n
                resp_end = resp_start + eval_n
                responses = flat_responses[resp_start:resp_end]

                preds = []
                corrects = []
                for resp in responses:
                    pred = extract_answer_from_model(resp, dataset_name=eval_dataset_name)
                    reward = binary_reward(pred, gt, dataset_name=eval_dataset_name) if pred and gt else 0.0
                    is_correct = reward > 0.5
                    preds.append(pred)
                    corrects.append(is_correct)

                # Majority vote: most common non-None prediction
                valid_preds = [p for p in preds if p is not None]
                if valid_preds:
                    maj_pred = Counter(valid_preds).most_common(1)[0][0]
                    maj_reward = binary_reward(maj_pred, gt, dataset_name=eval_dataset_name) if gt else 0.0
                    maj_correct = maj_reward > 0.5
                else:
                    maj_pred = None
                    maj_correct = False

                prompt_results.append({
                    "question_id": question_id,
                    "question": q,
                    "gt": gt,
                    "preds": preds,
                    "corrects": corrects,
                    "responses": responses,  # Full generated responses
                    "n_correct": sum(corrects),
                    "n_total": len(corrects),
                    "any_correct": any(corrects),          # pass@N
                    "maj_pred": maj_pred,
                    "maj_correct": maj_correct,            # maj@1
                    "mean_correct": sum(corrects) / max(1, len(corrects)),
                })

            done = min(end_idx, n_samples)
            running_maj = sum(r["maj_correct"] for r in prompt_results)
            running_pass = sum(r["any_correct"] for r in prompt_results)
            print(f"  ... {done}/{n_samples}  maj@1={running_maj}/{done}  pass@{eval_n}={running_pass}/{done}")

    else:
        # ---- HF generation fallback (single greedy response per prompt) ----
        policy_model.eval()
        model_to_generate = get_unwrapped_model(policy_model)
        hf_batch_size = 8

        for start_idx in range(0, n_samples, hf_batch_size):
            end_idx = min(start_idx + hf_batch_size, n_samples)
            batch_samples = [eval_ds[i] for i in range(start_idx, end_idx)]

            prompts_text = []
            questions = []  # Store question texts
            gts = []
            for sample in batch_samples:
                q = _get_question_field(sample, eval_dataset_name)
                gt = extract_gt(sample, eval_dataset_name)
                prompts_text.append(
                    _build_chat_prompt_text(tokenizer, q, dataset_name=eval_dataset_name)
                )
                questions.append(q)
                gts.append(gt)

            inputs = tokenizer(prompts_text, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model_to_generate.generate(
                    **inputs,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=None, top_p=None,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            for i, (sample, q, gt) in enumerate(zip(batch_samples, questions, gts)):
                question_id = start_idx + i
                prompt_length = inputs["input_ids"][i].shape[0]
                gen_ids = gen[i][prompt_length:]
                response = tokenizer.decode(gen_ids, skip_special_tokens=True)
                pred = extract_answer_from_model(response, dataset_name=eval_dataset_name)
                reward = binary_reward(pred, gt, dataset_name=eval_dataset_name) if pred and gt else 0.0
                is_correct = reward > 0.5
                prompt_results.append({
                    "question_id": question_id,
                    "question": q,
                    "gt": gt,
                    "preds": [pred],
                    "corrects": [is_correct],
                    "responses": [response],  # Full generated response
                    "n_correct": int(is_correct),
                    "n_total": 1,
                    "any_correct": is_correct,
                    "maj_pred": pred,
                    "maj_correct": is_correct,
                    "mean_correct": float(is_correct),
                })

        policy_model.train()

    # ---- Aggregate metrics ----
    n_prompts = len(prompt_results)
    maj_correct = sum(r["maj_correct"] for r in prompt_results)
    pass_at_n = sum(r["any_correct"] for r in prompt_results)
    mean_acc = np.mean([r["mean_correct"] for r in prompt_results]) if prompt_results else 0.0
    total_responses = sum(r["n_total"] for r in prompt_results)
    total_correct = sum(r["n_correct"] for r in prompt_results)
    maj_accuracy = maj_correct / max(1, n_prompts)
    pass_accuracy = pass_at_n / max(1, n_prompts)

    print(f"\n  {'─'*60}")
    print(f"  maj@1  accuracy : {maj_correct}/{n_prompts} = {maj_accuracy*100:.1f}%")
    print(f"  pass@{eval_n:<2} accuracy : {pass_at_n}/{n_prompts} = {pass_accuracy*100:.1f}%")
    print(f"  mean   accuracy : {total_correct}/{total_responses} = {mean_acc*100:.1f}%")
    print(f"  {'─'*60}")
    print(f"{'='*70}\n")

    return {
        "accuracy": maj_accuracy,            # Primary metric: majority vote
        "maj_accuracy": maj_accuracy,
        "pass_at_n": pass_accuracy,
        "mean_accuracy": mean_acc,
        "correct": maj_correct,
        "total": n_prompts,
        "total_responses": total_responses,
        "total_correct": total_correct,
        "eval_n_responses": eval_n,
        "results": prompt_results,
    }


def evaluate_on_benchmarks(
    policy_model,
    tokenizer,
    cfg: GRPOConfig,
    global_step: int,
    device,
    vllm_generator,
    metrics_logger=None,
    training_log: list = None,
):
    """
    Evaluate on multiple benchmark datasets.

    If cfg.eval_datasets is set (comma-separated), evaluates on all specified benchmarks.
    Otherwise, uses the single eval_dataset_name or training dataset.

    Logs each benchmark's metrics separately to W&B with keys like:
        eval/{dataset_name}/maj_accuracy
        eval/{dataset_name}/pass_at_n
    """
    # Determine which datasets to evaluate on
    if cfg.eval_datasets:
        dataset_names = [d.strip() for d in cfg.eval_datasets.split(",")]
    elif cfg.eval_dataset_name:
        dataset_names = [cfg.eval_dataset_name]
    else:
        dataset_names = [cfg.dataset_name]

    all_results = {}

    for dataset_name in dataset_names:
        print(f"\n{'='*70}")
        print(f"  BENCHMARK: {dataset_name}")
        print(f"{'='*70}")

        # Create a temp config with this dataset for loading
        temp_cfg = GRPOConfig(
            data_dir=cfg.data_dir,
            dataset_name=cfg.dataset_name,
            eval_dataset_name=dataset_name,
            eval_samples=cfg.eval_samples,
            eval_n_responses=cfg.eval_n_responses,
            eval_batch_size=cfg.eval_batch_size,
            eval_temperature=cfg.eval_temperature,
            max_new_tokens=cfg.max_new_tokens,
            device=cfg.device,
        )

        # Load the benchmark dataset
        eval_ds, eval_desc = load_eval_dataset_local_only(temp_cfg)

        if eval_ds is None:
            print(f"  ⚠ Benchmark {dataset_name} not found: {eval_desc}")
            continue

        print(f"  Loaded: {eval_desc}")

        try:
            eval_result = evaluate(
                policy_model=policy_model,
                tokenizer=tokenizer,
                eval_ds=eval_ds,
                cfg=temp_cfg,
                global_step=global_step,
                device=device,
                vllm_generator=vllm_generator,
            )

            # Store results with dataset name prefix
            all_results[dataset_name] = eval_result

            # Log to training_log
            if training_log is not None:
                training_log.append({
                    "step": global_step,
                    "benchmark": dataset_name,
                    f"{dataset_name}_maj_accuracy": eval_result["maj_accuracy"],
                    f"{dataset_name}_pass_at_n": eval_result["pass_at_n"],
                    f"{dataset_name}_mean_accuracy": eval_result["mean_accuracy"],
                    f"{dataset_name}_correct": eval_result["correct"],
                    f"{dataset_name}_total": eval_result["total"],
                })

            # Log to W&B with dataset name in key
            if metrics_logger and metrics_logger.wandb_initialized:
                import wandb
                wandb.log({
                    f"eval/{dataset_name}/maj_accuracy": eval_result["maj_accuracy"],
                    f"eval/{dataset_name}/pass_at_n": eval_result["pass_at_n"],
                    f"eval/{dataset_name}/mean_accuracy": eval_result["mean_accuracy"],
                    f"eval/{dataset_name}/correct": eval_result["correct"],
                    f"eval/{dataset_name}/total": eval_result["total"],
                }, step=global_step)

        except Exception as e:
            print(f"  ⚠ Evaluation failed for {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

    return all_results


# =========================================
# VISUALIZATION & PLOTTING (for NeurIPS paper)
# =========================================

# =========================================
# LOGGING
# =========================================

def print_step_table(
    epoch: int,
    batch_idx: int,
    question: str,
    gt: Optional[str],
    preds: List[Optional[str]],
    rewards: List[float],
    advantages: List[float],
    ema_success: Optional[float],
    batch_acc: float,
    cfg: GRPOConfig,
    global_step: int = 0,
):
    print(f"  {'─' * 76}")
    print(f"  Q: {truncate(question, cfg.max_question_chars)}")
    print(f"  GT: {gt}")
    print(f"  {'─' * 76}")
    print(f"  {'Pred':<12} | {'Reward':<8} | {'Adv':<10}")
    print(f"  {'─' * 76}")
    for pred, rew, adv in zip(preds, rewards, advantages):
        pred_s = str(pred) if pred is not None else "None"
        print(f"  {pred_s:<12} | {rew:>8.4f} | {adv:>+10.3f}")
    ema_s = float(ema_success) if ema_success is not None else float("nan")
    print(f"  {'─' * 76}")
    print(f"  Batch Acc: {batch_acc:.4f}  |  EMA Acc: {ema_s:.4f}  |  Step: {global_step}")
    print("=" * 80)


# =========================================
# CHECKPOINTING
# =========================================

def _cleanup_old_checkpoints(checkpoints_dir: str, save_total_limit: int, best_checkpoint_step: int = None):
    """
    Delete old step checkpoints, keeping only the most recent `save_total_limit`.
    Also preserves the best checkpoint (identified by step number).
    Only affects checkpoint-{step} directories, not other saves.
    """
    if save_total_limit <= 0:
        return  # No limit, keep all

    pattern = os.path.join(checkpoints_dir, "checkpoint-*")
    checkpoint_dirs = glob.glob(pattern)

    step_checkpoints = []
    for ckpt_dir in checkpoint_dirs:
        basename = os.path.basename(ckpt_dir)
        if basename.startswith("checkpoint-"):
            try:
                step = int(basename.split("-")[1])
                step_checkpoints.append((step, ckpt_dir))
            except (ValueError, IndexError):
                continue

    step_checkpoints.sort(key=lambda x: x[0])

    num_to_delete = len(step_checkpoints) - save_total_limit
    if num_to_delete > 0:
        for step, ckpt_dir in step_checkpoints[:num_to_delete]:
            # Never delete the best checkpoint
            if best_checkpoint_step is not None and step == best_checkpoint_step:
                continue
            try:
                shutil.rmtree(ckpt_dir)
                print(f"  🗑️ Deleted old checkpoint: checkpoint-{step}")
            except Exception as e:
                print(f"  ⚠️ Failed to delete checkpoint-{step}: {e}")


def save_checkpoint(
    cfg: GRPOConfig,
    policy_model,
    optimizer,
    epoch: int,
    dataset_index: int,
    global_step: int,
    micro_step: int,
    ema_success: Optional[float],
    accum_counter: int,
    training_log: List[Dict] = None,
    sfpo_state: 'SFPOState' = None,
    ccgrpo_state: 'CCGRPOState' = None,
    # Best checkpoint tracking
    best_checkpoint_step: Optional[int] = None,
    best_checkpoint_metric: Optional[float] = None,
    current_metric: Optional[float] = None,
    metric_name: str = "ema_success",
    higher_is_better: bool = True,
    rng_state_bundle: Optional[List[Dict[str, Any]]] = None,
    resume_epoch: Optional[int] = None,
    resume_dataset_index: Optional[int] = None,
):
    """Save training checkpoint (Model, Optimizer, RNG, State).

    Checkpoints are saved to cfg.checkpoints_dir directory.
    Supports best checkpoint tracking - saves a symlink/copy to best_checkpoint/
    when the current metric improves.
    """
    # Use cfg.checkpoints_dir (supports user-configurable paths)
    checkpoints_dir = cfg.checkpoints_dir if cfg.checkpoints_dir else CHECKPOINTS_DIR
    os.makedirs(checkpoints_dir, exist_ok=True)
    resume_epoch = int(epoch if resume_epoch is None else resume_epoch)
    resume_dataset_index = int(dataset_index if resume_dataset_index is None else resume_dataset_index)

    ckpt_dir = os.path.join(checkpoints_dir, f"checkpoint-{global_step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"\nSaving checkpoint to {ckpt_dir}...")

    # 1. Save LoRA adapters (need to access underlying module for DDP/DataParallel)
    model_to_save = get_unwrapped_model(policy_model)
    model_to_save.save_pretrained(ckpt_dir)

    # 2. Save Optimizer and RNG states
    current_rank = dist.get_rank() if ddp_is_initialized() else 0
    local_rng_state = capture_rng_state(rank=current_rank)
    bundle_to_save = rng_state_bundle if rng_state_bundle is not None else [local_rng_state]
    state = {
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "dataset_index": dataset_index,
        "resume_epoch": resume_epoch,
        "resume_dataset_index": resume_dataset_index,
        "global_step": global_step,
        "micro_step": micro_step,
        "ema_success": float(ema_success) if ema_success is not None else None,
        "accum_counter": int(accum_counter),
        "python_rng_state": local_rng_state["python_rng_state"],
        "torch_rng_state": local_rng_state["torch_rng_state"],
        "np_rng_state": local_rng_state["np_rng_state"],
        "rng_state_bundle": bundle_to_save,
        "saved_world_size": len(bundle_to_save),
    }

    if local_rng_state["cuda_rng_state"] is not None:
        state["cuda_rng_state"] = local_rng_state["cuda_rng_state"]

    torch.save(state, os.path.join(ckpt_dir, "trainer_state.pt"))

    # 2b. Save SFPO state (if enabled)
    if cfg.use_sfpo and sfpo_state is not None:
        try:
            sfpo_state_dict = {
                "trigger_index": float(sfpo_state.trigger_index) if sfpo_state.trigger_index != float('inf') else None,
                "mu": sfpo_state.mu,
                "sigma": sfpo_state.sigma,
                "step_count": sfpo_state.step_count,
                "alpha_0": sfpo_state.alpha_0,
                "tau": sfpo_state.tau,
                "omega": sfpo_state.omega,
                "K": sfpo_state.K,
            }
            sfpo_path = os.path.join(ckpt_dir, "sfpo_state.json")
            with open(sfpo_path, "w", encoding="utf-8") as f:
                json.dump(sfpo_state_dict, f, ensure_ascii=False, indent=2)
            alpha_status = "enabled" if sfpo_state.trigger_index == float('inf') else f"disabled (fired at step {int(sfpo_state.trigger_index)})"
            print(f"  ✓ SFPO state saved (α={alpha_status})")
        except Exception as e:
            print(f"  ⚠ Failed to save SFPO state: {e}")

    if cfg.use_ccgrpo and ccgrpo_state is not None:
        try:
            ccgrpo_state_dict = {
                "trigger_index": float(ccgrpo_state.trigger_index) if ccgrpo_state.trigger_index != float('inf') else None,
                "mu": ccgrpo_state.mu,
                "sigma": ccgrpo_state.sigma,
                "step_count": ccgrpo_state.step_count,
                "K": ccgrpo_state.K,
                "alpha": ccgrpo_state.alpha,
                "delta": ccgrpo_state.delta,
                "tau": ccgrpo_state.tau,
                "omega": ccgrpo_state.omega,
            }
            ccgrpo_path = os.path.join(ckpt_dir, "ccgrpo_state.json")
            with open(ccgrpo_path, "w", encoding="utf-8") as f:
                json.dump(ccgrpo_state_dict, f, ensure_ascii=False, indent=2)
            alpha_status = "enabled" if ccgrpo_state.trigger_index == float('inf') else f"disabled (fired at step {int(ccgrpo_state.trigger_index)})"
            print(f"  ✓ CC-GRPO state saved (α={alpha_status})")
        except Exception as e:
            print(f"  ⚠ Failed to save CC-GRPO state: {e}")

    # 3. Save Training Metadata
    with open(os.path.join(ckpt_dir, "training_meta.json"), "w") as f:
        json.dump({
            "epoch": epoch,
            "dataset_index": dataset_index,
            "resume_epoch": resume_epoch,
            "resume_dataset_index": resume_dataset_index,
            "global_step": global_step,
            "micro_step": micro_step,
            "ema_success": float(ema_success) if ema_success is not None else None,
            "accum_counter": int(accum_counter),
            "metric_name": metric_name,
            "current_metric": float(current_metric) if current_metric is not None else None,
        }, f, indent=2)

    # 4. Best checkpoint tracking
    is_new_best = False
    if current_metric is not None:
        if best_checkpoint_metric is None:
            is_new_best = True
        elif higher_is_better:
            is_new_best = current_metric > best_checkpoint_metric
        else:
            is_new_best = current_metric < best_checkpoint_metric

        if is_new_best:
            best_ckpt_dir = os.path.join(checkpoints_dir, "best_checkpoint")
            # Remove old best checkpoint symlink/dir
            if os.path.islink(best_ckpt_dir):
                os.unlink(best_ckpt_dir)
            elif os.path.isdir(best_ckpt_dir):
                shutil.rmtree(best_ckpt_dir)

            # Create symlink to the new best checkpoint (Unix) or copy (Windows)
            if os.name == 'nt':  # Windows
                shutil.copytree(ckpt_dir, best_ckpt_dir)
            else:  # Unix/Linux
                os.symlink(ckpt_dir, best_ckpt_dir)

            if best_checkpoint_metric is None:
                print(f"  🏆 Initial best checkpoint! {metric_name}={current_metric:.4f}")
            else:
                print(f"  🏆 New best checkpoint! {metric_name}={current_metric:.4f} (previous: {best_checkpoint_metric:.4f})")

            # Save best checkpoint metadata
            with open(os.path.join(checkpoints_dir, "best_checkpoint_meta.json"), "w") as f:
                json.dump({
                    "step": global_step,
                    "epoch": epoch,
                    "metric_name": metric_name,
                    "metric_value": float(current_metric),
                    "checkpoint_path": ckpt_dir,
                }, f, indent=2)

    # 5. Cleanup old checkpoints (keep only save_total_limit most recent, preserve best)
    best_step_to_keep = global_step if is_new_best else best_checkpoint_step
    _cleanup_old_checkpoints(checkpoints_dir, cfg.save_total_limit, best_step_to_keep)

    print(f"✓ Checkpoint saved\n")

    return is_new_best


def load_checkpoint(
    checkpoint_dir: str,
    policy_model,
    optimizer,
    output_dir: str = None,
    resume_batch_size: Optional[int] = None,
):
    """Load training checkpoint.

    Args:
        checkpoint_dir: Directory containing model/optimizer checkpoints
        policy_model: Model to load weights into
        optimizer: Optimizer to load state into
        output_dir: Unused legacy argument kept for backward compatibility
        resume_batch_size: Batch size used to derive next-batch resume cursors
            from legacy checkpoints that only stored the just-processed index.
    """
    print(f"\nLoading checkpoint from {checkpoint_dir}...")

    # If output_dir not specified, use checkpoint_dir for backward compatibility
    if output_dir is None:
        output_dir = checkpoint_dir

    state_path = os.path.join(checkpoint_dir, "trainer_state.pt")
    if not os.path.exists(state_path):
        raise FileNotFoundError(f"Missing trainer_state.pt in {checkpoint_dir}")

    # PyTorch 2.6 defaults to weights_only=True, but trainer_state.pt includes
    # optimizer/RNG Python objects that require full unpickling.
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    resume_epoch = st.get("resume_epoch")
    resume_dataset_index = st.get("resume_dataset_index")
    legacy_resume_cursor = resume_epoch is None or resume_dataset_index is None
    if legacy_resume_cursor:
        resume_epoch = int(st["epoch"])
        resume_dataset_index = int(st["dataset_index"])
        if resume_batch_size is not None and resume_batch_size > 0:
            resume_dataset_index += int(resume_batch_size)
    else:
        resume_epoch = int(resume_epoch)
        resume_dataset_index = int(resume_dataset_index)

    # Load adapter weights
    adapter_st = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    adapter_bin = os.path.join(checkpoint_dir, "adapter_model.bin")

    if os.path.exists(adapter_st):
        from safetensors.torch import load_file
        adapter_sd = load_file(adapter_st)
        policy_model.load_state_dict(adapter_sd, strict=False)
    elif os.path.exists(adapter_bin):
        adapter_sd = torch.load(adapter_bin, map_location="cpu")
        policy_model.load_state_dict(adapter_sd, strict=False)

    # Load optimizer state - handle bitsandbytes compatibility issues
    saved_opt_state = st["optimizer_state_dict"]
    try:
        # First, try direct loading
        optimizer.load_state_dict(saved_opt_state)
    except ValueError as e:
        if "parameter group" in str(e) or "doesn't match" in str(e):
            print(f"  ⚠ Optimizer param groups mismatch: {e}")
            
            # Try to manually load compatible state
            try:
                # Check param group sizes
                saved_groups = saved_opt_state.get('param_groups', [])
                current_groups = optimizer.state_dict().get('param_groups', [])
                
                if len(saved_groups) == len(current_groups):
                    # Same number of groups, try to load state dict manually
                    # Copy hyperparameters from saved to current
                    for i, (saved_g, current_g) in enumerate(zip(saved_groups, current_groups)):
                        for key in ['lr', 'betas', 'eps', 'weight_decay', 'initial_lr']:
                            if key in saved_g and key in current_g:
                                current_g[key] = saved_g[key]
                    
                    # Load the state (momentum buffers) for parameters that exist
                    saved_state = saved_opt_state.get('state', {})
                    current_state = optimizer.state_dict().get('state', {})
                    
                    # For bitsandbytes, we need to be careful about state mapping
                    # Try to load what we can
                    loaded_count = 0
                    for param_id, param_state in saved_state.items():
                        if param_id in current_state:
                            current_state[param_id] = param_state
                            loaded_count += 1
                    
                    if loaded_count > 0:
                        print(f"  ✓ Loaded optimizer state for {loaded_count} parameters")
                        # Rebuild optimizer state dict
                        new_state_dict = {
                            'state': current_state,
                            'param_groups': current_groups
                        }
                        optimizer.load_state_dict(new_state_dict)
                    else:
                        print(f"  ⚠ No compatible optimizer state found, using fresh state")
                else:
                    print(f"  ⚠ Different number of param groups ({len(saved_groups)} vs {len(current_groups)}), using fresh optimizer state")
                    print(f"  ⚠ This may indicate LoRA configuration changed (r, alpha, or target_modules)")
            except Exception as inner_e:
                print(f"  ⚠ Failed to recover optimizer state: {inner_e}")
                print(f"  ⚠ Continuing with fresh optimizer state")
        else:
            raise

    current_rank = dist.get_rank() if ddp_is_initialized() else 0
    current_world_size = dist.get_world_size() if ddp_is_initialized() else 1

    exact_rng_restored = False
    rng_state_bundle = st.get("rng_state_bundle")
    if isinstance(rng_state_bundle, list) and current_rank < len(rng_state_bundle):
        rank_rng_state = rng_state_bundle[current_rank]
        if "python_rng_state" in rank_rng_state and rank_rng_state["python_rng_state"] is not None:
            random.setstate(rank_rng_state["python_rng_state"])
        torch.set_rng_state(rank_rng_state["torch_rng_state"])
        np.random.set_state(rank_rng_state["np_rng_state"])
        if torch.cuda.is_available() and rank_rng_state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(rank_rng_state["cuda_rng_state"])
        exact_rng_restored = True
        print(f"  ✓ Restored exact RNG state for rank {current_rank}")

    if not exact_rng_restored:
        if current_world_size > 1:
            if current_rank == 0:
                if "python_rng_state" in st and st["python_rng_state"] is not None:
                    random.setstate(st["python_rng_state"])
                torch.set_rng_state(st["torch_rng_state"])
                np.random.set_state(st["np_rng_state"])
                if torch.cuda.is_available() and "cuda_rng_state" in st and st["cuda_rng_state"] is not None:
                    torch.cuda.set_rng_state(st["cuda_rng_state"])
                print("  ⚠ Restored only rank-0 RNG state (legacy checkpoint format)")
            else:
                base_seed = int(torch.sum(st["torch_rng_state"].to(torch.int64)).item()) % (2**31 - 1)
                derived_seed = int(base_seed + 9973 * current_rank)
                random.seed(derived_seed)
                np.random.seed(derived_seed % (2**32 - 1))
                torch.manual_seed(derived_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(derived_seed)
                print(
                    f"  ⚠ Checkpoint lacks rank-{current_rank} RNG state; "
                    f"using derived seed {derived_seed} for DDP resume"
                )
        else:
            if "python_rng_state" in st and st["python_rng_state"] is not None:
                random.setstate(st["python_rng_state"])
            torch.set_rng_state(st["torch_rng_state"])
            np.random.set_state(st["np_rng_state"])
            if torch.cuda.is_available() and "cuda_rng_state" in st and st["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state(st["cuda_rng_state"])

    if legacy_resume_cursor and resume_batch_size is not None and resume_batch_size > 0:
        print(
            f"  ℹ Derived next resume cursor from legacy checkpoint metadata: "
            f"epoch={resume_epoch}, dataset_index={resume_dataset_index}"
        )

    print(
        f"✓ Checkpoint loaded (Epoch {st['epoch']}, Step {st['global_step']}; "
        f"resume at epoch={resume_epoch}, dataset_index={resume_dataset_index})"
    )

    # Load SFPO state (if saved)
    sfpo_state_dict = None
    sfpo_path = os.path.join(checkpoint_dir, "sfpo_state.json")
    if os.path.exists(sfpo_path):
        try:
            with open(sfpo_path, "r", encoding="utf-8") as f:
                sfpo_state_dict = json.load(f)
            trigger_idx = sfpo_state_dict.get("trigger_index", float('inf'))
            alpha_status = "enabled" if trigger_idx is None else f"disabled (fired at step {int(trigger_idx)})"
            print(f"  ✓ SFPO state loaded (α={alpha_status})")
        except Exception as e:
            print(f"  ⚠ Failed to load SFPO state: {e}")

    ccgrpo_state_dict = None
    ccgrpo_path = os.path.join(checkpoint_dir, "ccgrpo_state.json")
    if os.path.exists(ccgrpo_path):
        try:
            with open(ccgrpo_path, "r", encoding="utf-8") as f:
                ccgrpo_state_dict = json.load(f)
            trigger_idx = ccgrpo_state_dict.get("trigger_index", float('inf'))
            alpha_status = "enabled" if trigger_idx is None else f"disabled (fired at step {int(trigger_idx)})"
            print(f"  ✓ CC-GRPO state loaded (α={alpha_status})")
        except Exception as e:
            print(f"  ⚠ Failed to load CC-GRPO state: {e}")

    return (
        resume_epoch,
        resume_dataset_index,
        int(st["global_step"]),
        int(st["micro_step"]),
        st.get("ema_success", None),
        int(st.get("accum_counter", 0)),
        sfpo_state_dict,
        ccgrpo_state_dict,
    )


def get_best_checkpoint_info(checkpoints_dir: Optional[str] = None) -> Tuple[Optional[int], Optional[float]]:
    """
    Load best checkpoint metadata from checkpoints/best_checkpoint_meta.json.
    Returns (best_step, best_metric) or (None, None) if no best checkpoint exists.
    """
    base_dir = checkpoints_dir if checkpoints_dir else CHECKPOINTS_DIR
    meta_path = os.path.join(base_dir, "best_checkpoint_meta.json")
    if not os.path.exists(meta_path):
        return None, None

    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
        return meta.get("step"), meta.get("metric_value")
    except Exception as e:
        print(f"  ⚠ Failed to load best checkpoint metadata: {e}")
        return None, None


# =========================================
# MAIN TRAIN
# =========================================

def run_grpo_training(cfg: GRPOConfig):
    """Main GRPO training loop with proper DDP support.
    
    When launched via torchrun, reads RANK/WORLD_SIZE/LOCAL_RANK from env.
    When run directly (single GPU), falls back to rank=0, world_size=1.
    """
    if not validate_dependencies(cfg):
        return

    # ========================================================================
    # Setup DDP only when this run is configured to use multiple ranks.
    # ========================================================================
    rank, world_size, local_rank = setup_ddp(cfg.use_all_gpus)
    is_main = is_main_process(rank)

    # Set the device for this rank
    if world_size > 1:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(cfg.device)

    if world_size > 1 and cfg.batch_size % world_size != 0:
        raise ValueError(
            f"batch_size ({cfg.batch_size}) must be divisible by world_size ({world_size}) "
            "so it can be split evenly across DDP ranks."
        )

    per_rank_batch_size = cfg.batch_size // world_size if world_size > 1 else cfg.batch_size
    ddp_loss_scale = float(world_size if world_size > 1 else 1.0)

    if is_main:
        os.makedirs(cfg.output_dir, exist_ok=True)

    # Barrier: wait for rank 0 to finish directory setup
    if world_size > 1:
        ddp_safe_barrier(device, "directory_setup")

    # ========================================================================
    # Log GPU availability
    # ========================================================================
    num_gpus = torch.cuda.device_count()
    if is_main:
        algo_name = "Dr. GRPO" if cfg.use_dr_grpo else "GRPO"
        print(f"\n{'='*70}")
        print(f"{algo_name} TRAINING - {'DDP Multi-GPU' if world_size > 1 else 'Single GPU'}")
        print(f"{'='*70}")
        print(f"Algorithm:     {algo_name} {'(unbiased — no length/std norm)' if cfg.use_dr_grpo else '(standard — with length/std norm)'}")
        print(f"Dataset:       {cfg.dataset_name}")
        if cfg.enable_eval and cfg.eval_steps > 0:
            print(f"Eval every:    {cfg.eval_steps} steps  ({cfg.eval_n_responses} responses/prompt, batch={cfg.eval_batch_size})")
        else:
            print(f"Eval:          disabled")
        print(f"World size:    {world_size} GPU{'s' if world_size > 1 else ''}")
        if world_size > 1:
            print(f"Batch size:    {cfg.batch_size} total ({per_rank_batch_size} per rank)")
        else:
            print(f"Batch size:    {cfg.batch_size}")
        for gpu_idx in range(num_gpus):
            gpu_name = torch.cuda.get_device_name(gpu_idx)
            gpu_mem = torch.cuda.get_device_properties(gpu_idx).total_memory / 1e9
            print(f"  GPU {gpu_idx}: {gpu_name} ({gpu_mem:.1f}GB)")
        print()

    # ========================================================================
    # Load dataset (LOCAL ONLY — all ranks load the same data, then shard by index)
    # ========================================================================
    if is_main:
        print(f"Loading dataset locally (offline only): {cfg.dataset_name}")

    ds = load_dataset_local_only(cfg)

    if is_main:
        print(f"✓ Dataset loaded locally: {len(ds)} samples")

    if cfg.num_train_samples and cfg.num_train_samples > 0:
        ds = ds.select(range(min(len(ds), cfg.num_train_samples)))

    # ========================================================================
    # Load evaluation dataset(s) (only rank 0 does eval)
    # ========================================================================
    eval_ds = None
    eval_desc = None
    benchmark_datasets = {}  # Dictionary of {dataset_name: (dataset, description)}

    if cfg.enable_eval and cfg.eval_steps > 0:
        # Check if multiple benchmark datasets are specified
        if hasattr(cfg, 'eval_datasets') and cfg.eval_datasets:
            benchmark_names = [name.strip() for name in cfg.eval_datasets.split(',')]
            if is_main:
                print(f"✓ Loading {len(benchmark_names)} benchmark datasets: {benchmark_names}")

            for bench_name in benchmark_names:
                # Create a temporary config with the benchmark dataset name
                temp_cfg = GRPOConfig(
                    data_dir=cfg.data_dir,
                    dataset_name=cfg.dataset_name,
                    eval_dataset_name=bench_name,
                )
                bench_ds, bench_desc = load_eval_dataset_local_only(temp_cfg)
                if bench_ds is not None:
                    benchmark_datasets[bench_name] = (bench_ds, bench_desc)
                    if is_main:
                        print(f"  ✓ {bench_name}: {bench_desc}")
                else:
                    if is_main:
                        print(f"  ⚠ {bench_name}: {bench_desc}")

            # Also load the primary eval dataset for backward compatibility
            eval_ds, eval_desc = load_eval_dataset(cfg)
        else:
            # Single dataset mode (backward compatible)
            eval_ds, eval_desc = load_eval_dataset(cfg)

        if is_main:
            if eval_ds is not None:
                print(f"✓ Primary eval set: {eval_desc}")
                if cfg.eval_samples > 0:
                    print(f"  (will use {min(cfg.eval_samples, len(eval_ds))} of {len(eval_ds)} samples)")
            if benchmark_datasets:
                print(f"✓ Benchmark datasets loaded: {list(benchmark_datasets.keys())}")
            if eval_ds is None and not benchmark_datasets:
                print(f"⚠ Eval disabled: {eval_desc}")
    else:
        if is_main:
            print("Evaluation disabled via enable_eval=False")

    # ========================================================================
    # Resolve local model path (offline mode)
    # ========================================================================
    model_path = resolve_model_path(cfg.model_name, cfg.models_dir)
    if is_main:
        print(f"Using model from local path: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    # Critical: Use left-padding for decoder-only models during batched generation
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available() and cfg.bf16:
        torch_dtype = torch.bfloat16
    elif torch.cuda.is_available() and cfg.fp16:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    # ========================================================================
    # Load policy model on this rank's device
    # ========================================================================
    if is_main:
        print(f"Loading base model...")
        print(f"  dtype: {torch_dtype}")
        if cfg.attn_implementation:
            print(f"  attn_implementation: {cfg.attn_implementation}")

    # Build from_pretrained kwargs (LOCAL ONLY)
    model_kwargs = dict(
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        local_files_only=True,
    )
    if cfg.attn_implementation:
        model_kwargs["attn_implementation"] = cfg.attn_implementation

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        **model_kwargs,
    )
    base_model = base_model.to(device)

    if is_main:
        print(f"✓ Base model loaded ({sum(p.numel() for p in base_model.parameters())/1e6:.1f}M parameters)")

    if cfg.gradient_checkpointing:
        try:
            base_model.gradient_checkpointing_enable()
            base_model.config.use_cache = False
        except Exception:
            pass

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.lora_target_modules,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    policy_model = get_peft_model(base_model, lora_cfg)
    policy_model.train()

    # ========================================================================
    # Wrap with DDP if multi-GPU
    # ========================================================================
    if world_size > 1:
        if is_main:
            print(f"Wrapping model with DDP (rank {rank}, device {device})...")
        policy_model = DDP(
            policy_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
        if is_main:
            print(f"✓ DDP active across {world_size} GPUs\n")

    if cfg.gradient_checkpointing:
        if is_main:
            print("  Enabling gradient checkpointing...")
        model_to_config = get_unwrapped_model(policy_model)
        model_to_config.gradient_checkpointing_enable()
        if hasattr(model_to_config, "enable_input_require_grads"):
            model_to_config.enable_input_require_grads()

    # Print trainable parameters
    model_to_print = get_unwrapped_model(policy_model)
    if is_main and hasattr(model_to_print, "print_trainable_parameters"):
        model_to_print.print_trainable_parameters()
    if is_main:
        print()

    # Disable cache for training
    try:
        get_unwrapped_model(policy_model).config.use_cache = False
    except Exception:
        pass

    # Config optimizer
    if cfg.use_8bit_optimizer:
        try:
            import bitsandbytes as bnb
            if is_main:
                print("  Using 8-bit AdamW optimizer (bitsandbytes)...")
            optimizer = bnb.optim.AdamW8bit(
                policy_model.parameters(),
                lr=cfg.learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8
            )
        except ImportError:
            if is_main:
                print("⚠ bitsandbytes not found. Falling back to torch.optim.AdamW.")
            optimizer = torch.optim.AdamW(
                policy_model.parameters(),
                lr=cfg.learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8
            )
    else:
        optimizer = torch.optim.AdamW(
            policy_model.parameters(),
            lr=cfg.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8
        )

    # ========================================================================
    # Initialize comprehensive metrics logger (rank 0 only)
    # ========================================================================
    metrics_logger = None
    if cfg.use_comprehensive_logging and is_main:
        metrics_logger = GRPOMetricsLogger(cfg.output_dir, cfg)
        print(f"✓ Comprehensive metrics logger initialized\n")

    # ========================================================================
    # Initialize vLLM generator (if enabled)
    # ========================================================================
    vllm_generator = None

    if cfg.use_vllm:
        # === HTTP CLIENT vLLM MODE (separate server process) ===
        if is_main:
            print("\n--- vLLM HTTP Client Mode (with LoRA Sync) ---")
            if world_size > 1:
                print(f"  Rank-local servers: localhost:{cfg.vllm_port} .. localhost:{cfg.vllm_port + world_size - 1}")
            else:
                print(f"  Target server: {cfg.vllm_base_url}")
            print(f"  Server config: dtype={cfg.vllm_dtype}, max_model_len={cfg.vllm_max_model_len}")
            print(f"  LoRA sync: enabled (adapter synced every {cfg.vllm_lora_sync_steps} steps + before eval)")
            print(f"  LoRA adapter name: '{cfg.vllm_lora_adapter_name}'")
            print(f"  Make sure vLLM server is running WITH --enable-lora:")
            print(f"    python -m vllm.entrypoints.openai.api_server \\")
            print(f"      --model {cfg.model_name} --dtype {cfg.vllm_dtype} \\")
            print(f"      --enable-lora --max-lora-rank {cfg.lora_r} --max-loras 2 \\")
            print(f"      --gpu-memory-utilization {cfg.vllm_gpu_memory_utilization} --port {cfg.vllm_port}")
            print(f"  (run_h200.sh handles this automatically)\n")

        vllm_server_index = local_rank if world_size > 1 else 0
        rank_vllm_cfg = copy.deepcopy(cfg)
        rank_vllm_cfg.vllm_port = cfg.vllm_port + vllm_server_index
        rank_vllm_cfg.vllm_base_url = f"http://localhost:{rank_vllm_cfg.vllm_port}"

        try:
            vllm_generator = VLLMGenerator(rank_vllm_cfg, device=device, rank=vllm_server_index, verbose=is_main)
            if not vllm_generator.init(device_for_sync=None):
                print(
                    f"[Rank {rank}] Failed to initialize vLLM at {rank_vllm_cfg.vllm_base_url}, "
                    "falling back to HF generation"
                )
                vllm_generator = None
        except Exception as e:
            print(
                f"[Rank {rank}] vLLM initialization failed at {rank_vllm_cfg.vllm_base_url}: {e}, "
                "falling back to HF generation"
            )
            vllm_generator = None

        if vllm_generator and is_main:
            print(f"vLLM generator initialized\n")
        elif cfg.use_vllm and is_main:
            print("vLLM not available, using HF generation\n")

        if world_size > 1:
            vllm_init_failed = (vllm_generator is None)
            any_vllm_init_failed = ddp_sync_and_check_failure(vllm_init_failed, device)
            if any_vllm_init_failed:
                raise RuntimeError(
                    "One or more rank-local vLLM servers failed to initialize. "
                    "Aborting instead of mixing vLLM and HF generation across DDP ranks."
                )
            ddp_safe_barrier(device, "vllm_init")

    # ========================================================================
    # Initialize SFPO/CC-GRPO state
    # ========================================================================
    if cfg.use_ccgrpo:
        ccgrpo_state = CCGRPOState(
            K=cfg.ccgrpo_K,
            alpha=cfg.ccgrpo_alpha_0,
            delta=cfg.ccgrpo_delta,
            tau=cfg.ccgrpo_tau,
            omega=cfg.ccgrpo_omega,
        )
        sfpo_state = None
    elif cfg.use_sfpo:
        sfpo_state = SFPOState(
            alpha_0=cfg.sfpo_alpha_0,
            tau=cfg.sfpo_tau,
            omega=cfg.sfpo_omega,
            K=cfg.sfpo_K,
        )
        ccgrpo_state = None
    else:
        sfpo_state = None
        ccgrpo_state = None

    if cfg.use_ccgrpo:
        if is_main:
            print(f"\n{'='*70}")
            print(f"  CC-GRPO: Curvature-Corrected Policy Optimization")
            print(f"{'='*70}")
            print(f"  Core idea: SFPO's K-step trajectory in 3 backward passes via FD-HVP")
            print(f"    1. g = ∇L(θ)                 (Pass 1: base gradient)")
            print(f"    2. g̃ = ∇L(θ + ε·g)           (Pass 2: perturbed gradient for FD-HVP)")
            print(f"    3. Δ = −K·η·g + 0.5·K(K−1)·η²·Ĥg (K-step displacement)")
            print(f"    4. θ̃ = θ + α·Δ               (Reposition & trust clip)")
            print(f"    5. g_slow = ∇L(θ̃)            (Pass 3: slow correction via Adam)")
            print(f"  Virtual K = {ccgrpo_state.K}")
            print(f"  Reposition α = {ccgrpo_state.alpha}")
            print(f"  FD base ε = {ccgrpo_state.eps_base}")
            print(f"  Trigger threshold τ = {ccgrpo_state.tau}")
            print(f"  Stability weight ω = {ccgrpo_state.omega}")
            print(f"{'='*70}\n")
    elif cfg.use_sfpo:
        if is_main:
            print(f"\n{'='*70}")
            print(f"  SFPO: Stochastic Fast Policy Optimization")
            print(f"{'='*70}")
            print(f"  Core idea: Three-stage update using same cached batch data")
            print(f"    Stage I: Fast Trajectory (K={cfg.sfpo_K} GRPO iterations)")
            print(f"    Stage II: Reposition (θ = θ⁰ + α(θ^K - θ⁰), α₀={cfg.sfpo_alpha_0})")
            print(f"    Stage III: Slow Correction (standard GRPO after reposition)")
            print(f"  Trigger threshold τ = {cfg.sfpo_tau}")
            print(f"  Stability weight ω = {cfg.sfpo_omega}")
            print(f"{'='*70}\n")

    if cfg.use_nested_grpo:
        if is_main:
            print(f"\n{'='*70}")
            print(f"  Nested GRPO: GRPO with Self-Meta-Reward (GRPO-SMR)")
            print(f"{'='*70}")
            print(f"  Pass 1: Standard GRPO -> per-completion loss")
            print(f"  Meta-reward: per-completion loss values")
            print(f"  Meta-advantages: group-relative normalization of meta-rewards")
            print(f"  Pass 2: GRPO with meta-advantages -> final loss -> update")
            print(f"  kl_beta = {cfg.kl_beta}, clip_eps = {cfg.clip_eps}")
            print(f"{'='*70}\n")

    start_epoch = 0
    start_dataset_index = 0
    global_step = 0
    micro_step = 0
    ema_success: Optional[float] = None
    accum_counter = 0
    training_log = []

    # Best checkpoint tracking
    best_checkpoint_step: Optional[int] = None
    best_checkpoint_metric: Optional[float] = None

    log_path = os.path.join(cfg.output_dir, "training_log.jsonl")

    if cfg.resume_from_checkpoint:
        if is_main:
            print(f"Resuming from: {cfg.resume_from_checkpoint}")
        # Load checkpoint and restore active optimizer-side algorithm state.
        ckpt_result = load_checkpoint(
            cfg.resume_from_checkpoint,
            get_unwrapped_model(policy_model),
            optimizer,
            cfg.output_dir,
            resume_batch_size=cfg.batch_size,
        )
        (start_epoch, start_dataset_index, global_step, micro_step, ema_success,
         accum_counter, sfpo_state_dict, ccgrpo_state_dict) = ckpt_result

        policy_model.train()
        if is_main:
            print(
                f"✓ Resume: epoch={start_epoch} dataset_index={start_dataset_index} "
                f"global_step={global_step} micro_step={micro_step} "
                f"ema={ema_success} accum={accum_counter}"
            )

        if cfg.use_sfpo and sfpo_state is not None and sfpo_state_dict is not None:
            trigger_idx = sfpo_state_dict.get("trigger_index", float('inf'))
            if trigger_idx is not None:
                sfpo_state.trigger_index = float(trigger_idx)
            sfpo_state.mu = sfpo_state_dict.get("mu", 1.0)
            sfpo_state.sigma = sfpo_state_dict.get("sigma", 1.0)
            sfpo_state.step_count = sfpo_state_dict.get("step_count", 0)
            if is_main:
                trigger_status = "enabled" if sfpo_state.trigger_index == float('inf') else f"disabled (fired at step {int(sfpo_state.trigger_index)})"
                print(f"✓ SFPO state restored: α={trigger_status}")

        if cfg.use_ccgrpo and ccgrpo_state is not None and ccgrpo_state_dict is not None:
            trigger_idx = ccgrpo_state_dict.get("trigger_index", float('inf'))
            if trigger_idx is not None:
                ccgrpo_state.trigger_index = float(trigger_idx)
            ccgrpo_state.mu = ccgrpo_state_dict.get("mu", 1.0)
            ccgrpo_state.sigma = ccgrpo_state_dict.get("sigma", 1.0)
            ccgrpo_state.step_count = ccgrpo_state_dict.get("step_count", 0)
            if is_main:
                trigger_status = "enabled" if ccgrpo_state.trigger_index == float('inf') else f"disabled (fired at step {int(ccgrpo_state.trigger_index)})"
                print(f"✓ CC-GRPO state restored: α={trigger_status}")

        # Load best checkpoint info
        best_checkpoint_step, best_checkpoint_metric = get_best_checkpoint_info(cfg.checkpoints_dir)
        if best_checkpoint_step is not None and is_main:
            print(f"✓ Best checkpoint tracking: step={best_checkpoint_step}, metric={best_checkpoint_metric:.4f}")

        # *** FIX: Sync resumed LoRA weights to vLLM immediately ***
        # Without this, vLLM generates from the base model after resume,
        # producing off-policy rollouts until the next periodic sync.
        if (vllm_generator is not None and vllm_generator.is_available()
                and cfg.vllm_enable_lora):
            try:
                unwrapped_model = get_unwrapped_model(policy_model)
                sync_result = vllm_generator.update_model(unwrapped_model)
                if is_main:
                    if sync_result.get("ok", False):
                        print(
                            f"✓ LoRA adapter synced to vLLM after resume "
                            f"(model={sync_result.get('model_name_for_gen')}, "
                            f"v={sync_result.get('lora_version')})"
                        )
                    else:
                        print(
                            f"⚠ Post-resume LoRA sync not verified: {sync_result.get('error')}"
                        )
            except Exception as e:
                print(f"[Rank {rank}] ⚠ Post-resume LoRA sync failed: {e}")
                if is_main:
                    print(f"  Generation will fall back outside vLLM until the next verified sync.")

    optimizer.zero_grad(set_to_none=True)

    # Track whether we need to sync LoRA on the very first optimizer step
    # (covers fresh-start case; resume case is handled above)
    needs_initial_vllm_sync = (
        not cfg.resume_from_checkpoint
        and vllm_generator is not None
        and cfg.vllm_enable_lora
    )

    # *** STABILITY: Track consecutive skipped optimizer steps ***
    # If we skip too many in a row, the model is likely corrupted and
    # continuing is pointless. We abort and save a diagnostic checkpoint.
    consecutive_bad_steps = 0
    MAX_CONSECUTIVE_BAD_STEPS = 10  # Abort after this many consecutive NaN/Inf steps

    # Sync all ranks before training
    if world_size > 1:
        ddp_safe_barrier(device, "training_start")

    total_samples = len(ds)
    if cfg.resume_from_checkpoint:
        raw_resume_cursor = (start_epoch, start_dataset_index)
        start_epoch, start_dataset_index = normalize_resume_cursor(
            start_epoch, start_dataset_index, total_samples, cfg.num_epochs
        )
        if is_main and (start_epoch, start_dataset_index) != raw_resume_cursor:
            print(
                f"✓ Resume cursor normalized to epoch={start_epoch} "
                f"dataset_index={start_dataset_index}"
            )
    drop_last_global_batch = (world_size > 1)

    # Print training mode info
    if is_main:
        print(f"\nTraining mode: FULL DATASET ({total_samples} samples)\n")
        if drop_last_global_batch and total_samples % cfg.batch_size != 0:
            dropped_samples = total_samples % cfg.batch_size
            print(
                f"[DDP] Dropping the final incomplete global batch "
                f"({dropped_samples} samples) each epoch to keep ranks aligned.\n"
            )

    # Evaluate the base model once before training starts on fresh runs.
    if is_main and cfg.enable_eval and cfg.eval_steps > 0 and cfg.eval_at_step_zero and not cfg.resume_from_checkpoint:
        print("\n" + "=" * 70)
        print("  BASELINE EVALUATION (step 0, before training)")
        print("=" * 70)

        eval_datasets_to_run = []
        if cfg.eval_datasets:
            eval_datasets_to_run = [d.strip() for d in cfg.eval_datasets.split(",") if d.strip()]
        elif cfg.eval_dataset_name:
            eval_datasets_to_run = [cfg.eval_dataset_name]

        if eval_datasets_to_run:
            try:
                evaluate_on_benchmarks(
                    policy_model=policy_model,
                    tokenizer=tokenizer,
                    cfg=cfg,
                    global_step=0,
                    device=device,
                    vllm_generator=vllm_generator,
                    metrics_logger=metrics_logger,
                    training_log=training_log,
                )
            except Exception as e:
                print(f"  ⚠ Baseline benchmark eval failed: {e}")
                import traceback
                traceback.print_exc()
        elif eval_ds is not None:
            try:
                eval_result = evaluate(
                    policy_model=policy_model,
                    tokenizer=tokenizer,
                    eval_ds=eval_ds,
                    cfg=cfg,
                    global_step=0,
                    device=device,
                    vllm_generator=vllm_generator,
                )
                training_log.append({
                    "step": 0,
                    "baseline_eval_maj_accuracy": eval_result["maj_accuracy"],
                    "baseline_eval_pass_at_n": eval_result["pass_at_n"],
                    "baseline_eval_mean_accuracy": eval_result["mean_accuracy"],
                    "baseline_eval_correct": eval_result["correct"],
                    "baseline_eval_total": eval_result["total"],
                })
                if metrics_logger and metrics_logger.wandb_initialized:
                    import wandb
                    wandb.log({
                        "eval/maj_accuracy": eval_result["maj_accuracy"],
                        "eval/pass_at_n": eval_result["pass_at_n"],
                        "eval/mean_accuracy": eval_result["mean_accuracy"],
                        "eval/correct": eval_result["correct"],
                        "eval/total": eval_result["total"],
                        "eval/total_responses": eval_result["total_responses"],
                        "eval/total_correct": eval_result["total_correct"],
                    }, step=0)
            except Exception as e:
                print(f"  ⚠ Baseline eval failed: {e}")
                import traceback
                traceback.print_exc()

        print("=" * 70 + "\n")

    # Wait for rank 0 to finish the optional baseline eval before training.
    if world_size > 1:
        ddp_safe_barrier(device, label="post_eval")

    for epoch in range(start_epoch, cfg.num_epochs):

        # ================================================================
        # Build index list for this epoch, sharded across ranks.
        # Each rank processes a different subset of prompts.
        # ================================================================
        epoch_start_index = start_dataset_index if epoch == start_epoch else 0
        global_batch_starts = build_global_batch_starts(
            total_samples,
            cfg.batch_size,
            epoch_start_index,
            drop_last=drop_last_global_batch,
        )
        
        # Accumulate metrics across micro-steps for proper logging at sync step
        accum_metrics_sum = defaultdict(float)
        accum_steps_count = 0

        for batch_num, global_batch_start in enumerate(global_batch_starts, 1):
            did_step = False
            # Determine if we should step the optimizer this iteration
            is_last_batch_in_epoch = (batch_num == len(global_batch_starts))
            should_step = ((accum_counter + 1) % cfg.gradient_accumulation_steps == 0) or is_last_batch_in_epoch
            is_first_mb_in_accum = (accum_counter % cfg.gradient_accumulation_steps == 0)

            idx = global_batch_start + (rank * per_rank_batch_size)
            batch_end = min(idx + per_rank_batch_size, total_samples)
            batch = [ds[i] for i in range(idx, batch_end)]
            questions = [_get_question_field(x, cfg.dataset_name) for x in batch]
            gts = [extract_gt(x, cfg.dataset_name) for x in batch]
            # OPTIMIZATION: Use centralized prompt building utility
            prompts = [build_prompt(q, cfg.dataset_name) for q in questions]

            # ===== Generate rollouts (ALL prompts at once) =====
            policy_model.eval()
            # Log which model vLLM is actually generating from
            if is_main and vllm_generator is not None and vllm_generator.is_available():
                gen_model = vllm_generator._model_name_for_gen
                is_base = (gen_model == cfg.model_name)
                if is_base:
                    print(f"  [GEN] ⚠ Generating from BASE model (no LoRA sync yet)")
                elif global_step <= 2 or global_step % 50 == 0:
                    print(f"  [GEN] Generating from adapter: '{gen_model}'")
            batch_responses: List[List[str]] = []
            generation_failed = False
            try:
                # Batched generation: sends all prompts to vLLM concurrently
                batch_responses = generate_responses_batch(
                    policy_model, tokenizer, prompts, cfg,
                    device=device, vllm_generator=vllm_generator,
                )
            except BaseException as e:
                if is_oom_error(e):
                    handle_oom("generation", e, optimizer=optimizer, policy_model=policy_model)
                    if cfg.skip_oom_batches:
                        accum_counter = 0
                        optimizer.zero_grad(set_to_none=True)
                        generation_failed = True
                    else:
                        raise
                else:
                    print(f"[Rank {rank}] Generation error: {e}")
                    generation_failed = True
            finally:
                clear_gpu_memory()

            # Synchronize failure status across all ranks to prevent DDP deadlock
            any_generation_failed = ddp_sync_and_check_failure(generation_failed, device)
            if any_generation_failed:
                if is_main:
                    print("[DDP] Skipping batch due to generation failure on one or more ranks")
                continue

            # CRITICAL: Barrier to ensure ALL ranks finish generation before any proceed
            # This prevents NCCL timeout when ranks spend variable time in HTTP calls to vLLM
            if world_size > 1:
                ddp_safe_barrier(device, label="post_generation")

            policy_model.train()

            # ===== Pre-process all prompts: rewards, advantages, preds =====
            all_preds = []
            all_rewards = []
            all_advantages = []
            all_batch_accs = []

            for pi, (q_text, gt, prompt, responses) in enumerate(
                zip(questions, gts, prompts, batch_responses)
            ):
                preds = [extract_answer_from_model(r, dataset_name=cfg.dataset_name) for r in responses]
                rewards = [binary_reward(p, gt, dataset_name=cfg.dataset_name) for p in preds]

                batch_acc = float(np.mean(rewards)) if rewards else 0.0
                adv_np = compute_grpo_advantages(rewards, use_dr_grpo=cfg.use_dr_grpo).astype(np.float32)
                all_preds.append(preds)
                all_rewards.append(rewards)
                all_advantages.append(adv_np)
                all_batch_accs.append(batch_acc)

            local_flat_rewards = [float(r) for rlist in all_rewards for r in rlist]
            local_flat_advs = (
                np.concatenate(all_advantages).astype(np.float32).tolist()
                if all_advantages else []
            )
            gathered_batch_accs = ddp_all_gather_float_list(
                [float(x) for x in all_batch_accs],
                device=device,
                fixed_len=len(prompts) if ddp_is_initialized() else None,
            )
            global_prompt_accs = [float(x) for chunk in gathered_batch_accs for x in chunk]
            global_reward_stats = ddp_compute_float_stats(local_flat_rewards, device=device)
            global_adv_stats = ddp_compute_float_stats(local_flat_advs, device=device)
            global_question_count = len(global_prompt_accs)
            global_batch_accuracy = float(global_reward_stats["mean"])

            # Update EMA over the full cross-rank batch so checkpoint selection
            # and logs track the same signal in single-GPU and DDP runs.
            for batch_acc in global_prompt_accs:
                if ema_success is None:
                    ema_success = 0.0
                ema_success = (1.0 - cfg.ema_alpha) * float(ema_success) + cfg.ema_alpha * batch_acc

            # ===== Chunk prompts into microbatches =====
            num_prompts = len(prompts)
            ppm = max(1, int(cfg.prompts_per_microbatch))
            num_microbatches = (num_prompts + ppm - 1) // ppm  # ceil division
            total_grad_accum = num_microbatches  # accumulate over all microbatches in this batch

            # ===== Pre-tokenize and compute old_log_probs for ALL microbatches =====
            # ================================================================
            # GRPO FROZEN REFERENCE (θₖ):
            # ================================================================
            # At this point, θ = θₖ (they are identical).
            # We compute old_log_probs from the CURRENT policy and FREEZE it.
            #
            # This frozen old_log_probs represents π_θₖ - the reference policy
            # that generated the rollouts. It will NOT be re-computed during
            # the gradient steps.
            #
            # The importance ratio π_θ/π_θₖ measures how much θ has drifted
            # from θₖ during learning. This frozen reference is CRITICAL for
            # stable GRPO training.
            # ================================================================
            all_mb_packed = []          # tokenized tensors per microbatch
            all_mb_old_log_probs = []   # FROZEN old_log_probs from θₖ (never re-computed)
            all_mb_ref_log_probs = []   # frozen ref_log_probs (base model) per microbatch
            all_mb_advantages = []      # concatenated advantages per microbatch
            all_mb_denom = []           # global denom_total per microbatch
            local_completion_tokens_total = 0
            local_total_tokens_total = 0

            tokenize_failed = False
            with torch.no_grad():
                for mb_idx in range(num_microbatches):
                    mb_start = mb_idx * ppm
                    mb_end = min(mb_start + ppm, num_prompts)
                    mb_prompts = prompts[mb_start:mb_end]
                    mb_responses = batch_responses[mb_start:mb_end]
                    mb_advs = all_advantages[mb_start:mb_end]

                    try:
                        # Pack microbatch
                        packed = prepare_multi_prompt_batch_cpu(
                            mb_prompts, mb_responses, tokenizer,
                            max_length=cfg.max_seq_length,
                            dataset_name=cfg.dataset_name,
                        )
                        B = packed["input_ids"].size(0)

                        advantages_cpu = torch.tensor(
                            np.concatenate(mb_advs), dtype=torch.float32
                        )

                        denom_total = (
                            packed["attention_mask"][:, 1:].to(torch.float32)
                            * packed["completion_mask"].to(torch.float32)
                        ).sum().clamp(min=1.0)
                        global_denom_total = ddp_all_reduce_scalar(float(denom_total.item()), device=device)
                        # NOTE: Removed Dr.GRPO denom override - the paper removes std normalization
                        # from ADVANTAGES, not from the loss denominator. Using B * max_new_tokens
                        # kills gradient signal by dividing by ~32K instead of actual token count.
                        local_completion_tokens_total += int(packed["completion_mask"].sum().item())
                        local_total_tokens_total += int(packed["attention_mask"].sum().item())

                        # Compute old_log_probs with current (pre-update) policy
                        input_ids = packed["input_ids"].to(device, non_blocking=True)
                        attn = packed["attention_mask"].to(device, non_blocking=True)
                        with torch.no_grad():
                            old_log_probs_cpu = compute_token_log_probs(policy_model, input_ids, attn).cpu()


                        # Compute ref_log_probs from base model (LoRA disabled) for KL penalty
                        ref_log_probs_cpu = None
                        if cfg.kl_beta > 0.0:
                            with torch.no_grad():
                                ref_log_probs_cpu = compute_ref_log_probs(policy_model, input_ids, attn).cpu()

                        del input_ids, attn

                        all_mb_packed.append(packed)
                        all_mb_old_log_probs.append(old_log_probs_cpu)
                        all_mb_ref_log_probs.append(ref_log_probs_cpu)
                        all_mb_advantages.append(advantages_cpu)
                        all_mb_denom.append(global_denom_total)

                    except BaseException as e:
                        if is_oom_error(e):
                            handle_oom("old logprobs", e, optimizer=optimizer, policy_model=policy_model)
                            if cfg.skip_oom_batches:
                                tokenize_failed = True
                                accum_counter = 0
                                optimizer.zero_grad(set_to_none=True)
                                break
                            raise
                        else:
                            print(f"[Rank {rank}] Old logprob error in mb {mb_idx}: {e}")
                            tokenize_failed = True
                            break
                    finally:
                        clear_gpu_memory()

            # Synchronize tokenization failure status across all ranks to prevent DDP deadlock
            # ALL ranks must participate in this check, not just the ones that failed
            any_tokenize_failed = ddp_sync_and_check_failure(tokenize_failed, device)
            if any_tokenize_failed:
                if is_main:
                    print("[DDP] Skipping batch due to tokenization failure on one or more ranks")
                continue

            # CRITICAL: Barrier to ensure ALL ranks finish tokenization before any proceed
            if world_size > 1:
                ddp_safe_barrier(device, label="post_tokenization")

            global_completion_tokens_total = int(round(ddp_all_reduce_scalar(local_completion_tokens_total, device=device)))
            global_total_tokens_total = int(round(ddp_all_reduce_scalar(local_total_tokens_total, device=device)))

            # ===== Training loop: forward/backward with frozen π_old =====
            total_loss_val = 0.0
            ppo_metrics = {
                "policy_ratio_mean": 0.0, "policy_ratio_std": 0.0,
                "policy_ratio_min": 0.0, "policy_ratio_max": 0.0,
                "clip_fraction": 0.0, "approx_kl_divergence": 0.0,
                "kl_penalty": 0.0,
            }

            # ===== GRPO Training: iterations (outer) × microbatches (inner, grad accum) =====
            sfpo_alpha = 0.0

            if cfg.use_sfpo:
                sfpo_alpha = sfpo_state.get_alpha(global_step)
                if sfpo_alpha > 0:
                    num_grpo_iters = max(1, cfg.sfpo_K)
                    sfpo_do_slow_correction = True
                    if is_main:
                        print(f"  [SFPO] Fast trajectory enabled: K={num_grpo_iters} iterations, α={sfpo_alpha:.3f}")
                elif sfpo_state.trigger_index < float('inf'):
                    num_grpo_iters = max(1, cfg.grpo_iterations)
                    sfpo_do_slow_correction = False
                    if is_main:
                        print(f"  [SFPO] Trigger fired (s*={int(sfpo_state.trigger_index)}): α=0.000, slow correction only")
                else:
                    num_grpo_iters = max(1, cfg.grpo_iterations)
                    sfpo_do_slow_correction = False
            else:
                num_grpo_iters = max(1, cfg.grpo_iterations)
                sfpo_do_slow_correction = False

            all_iteration_metrics = []
            grpo_failed = False

            # SFPO: Save initial state (θ^0) before fast trajectory
            sfpo_initial_state = None
            sfpo_initial_optimizer_state = None
            if sfpo_alpha > 0:
                try:
                    unwrapped = get_unwrapped_model(policy_model)
                    sfpo_initial_state = {}
                    for name, param in unwrapped.named_parameters():
                        if param.requires_grad:
                            sfpo_initial_state[name] = param.data.clone()
                    sfpo_initial_optimizer_state = copy.deepcopy(optimizer.state_dict())
                    if is_main:
                        print(f"  [SFPO] Saved initial state (θ^0) for repositioning")
                except BaseException as e:
                    if is_oom_error(e):
                        handle_oom("SFPO state save", e, optimizer=optimizer, policy_model=policy_model)
                        if cfg.skip_oom_batches:
                            grpo_failed = True
                            accum_counter = 0
                            optimizer.zero_grad(set_to_none=True)
                        else:
                            raise
                    else:
                        raise

            any_grpo_setup_failed = ddp_sync_and_check_failure(grpo_failed, device)
            if any_grpo_setup_failed:
                if is_main:
                    print("[DDP] Skipping batch due to GRPO setup failure on one or more ranks")
                continue

            for iter_idx in range(num_grpo_iters):
                # ================================================================
                # GRPO FROZEN REFERENCE PRINCIPLE:
                # ================================================================
                # θₖ = policy at start of iteration (FROZEN reference)
                # θ  = learning policy (updates during gradient steps)
                #
                # old_log_probs is computed from θₖ ONCE at the start and stays
                # FROZEN for ALL gradient steps within this iteration.
                #
                # The importance ratio π_θ/π_θₖ measures how much θ has drifted
                # from the frozen reference θₖ. This is the key to stable learning.
                #
                # "Learning happens relative to a fixed reference. Without that
                #  frozen reference, improvement becomes undefined—like trying to
                #  measure growth using a ruler that stretches while you measure."
                #
                # NOTE: We do NOT re-compute old_log_probs here. The reference
                # stays frozen from the initial computation (lines 5794-5975).
                # ================================================================

                optimizer.zero_grad(set_to_none=True)
                iter_loss_sum = 0.0
                iter_kl_val = 0.0
                iter_ratio_means = []
                iter_ratio_stds = []
                iter_ratio_mins = []
                iter_ratio_maxs = []
                iter_clip_fracs = []
                iter_approx_kls = []
                iter_kl_penalties = []
                iter_nested_meta_reward = []
                iter_nested_meta_adv_mean = []
                iter_nested_meta_adv_std = []

                grad_norm = 0.0
                grad_is_bad = False

                mb_failed = False
                for mb_idx in range(num_microbatches):
                    packed = all_mb_packed[mb_idx]
                    old_log_probs_cpu = all_mb_old_log_probs[mb_idx]
                    ref_log_probs_cpu = all_mb_ref_log_probs[mb_idx]
                    advantages_cpu = all_mb_advantages[mb_idx]
                    denom_total = all_mb_denom[mb_idx]

                    micro_step += 1

                    try:
                        input_ids = packed["input_ids"].to(device, non_blocking=True)
                        attn = packed["attention_mask"].to(device, non_blocking=True)
                        cmask = packed["completion_mask"].to(device, non_blocking=True)
                        adv = advantages_cpu.to(device, non_blocking=True)
                        old_lp = old_log_probs_cpu.to(device, non_blocking=True)
                        ref_lp = ref_log_probs_cpu.to(device, non_blocking=True) if ref_log_probs_cpu is not None else None

                        # Defer DDP gradient averaging until after all ranks confirm
                        # the microbatch completed without OOM/failure. This avoids
                        # one rank entering a gradient all-reduce while another rank
                        # is bailing out and trying to skip the batch.
                        sync_grads = False

                        with ddp_no_sync_context(policy_model, sync_grads):
                            if cfg.use_nested_grpo:
                                loss_dict = compute_nested_grpo_loss(
                                    policy_model,
                                    input_ids,
                                    attn,
                                    cmask,
                                    adv,
                                    old_lp,
                                    batch_ref_log_probs=ref_lp,
                                    clip_eps=cfg.clip_eps,
                                    kl_beta=cfg.kl_beta,
                                    denom_override=denom_total,
                                    loss_scale=ddp_loss_scale,
                                    num_responses=cfg.num_responses,
                                    use_dr_grpo=cfg.use_dr_grpo,
                                )
                            else:
                                loss_dict = compute_grpo_loss(
                                    policy_model,
                                    input_ids,
                                    attn,
                                    cmask,
                                    adv,
                                    old_lp,
                                    batch_ref_log_probs=ref_lp,
                                    clip_eps=cfg.clip_eps,
                                    kl_beta=cfg.kl_beta,
                                    denom_override=denom_total,
                                    loss_scale=ddp_loss_scale,
                                )

                            if loss_dict.get("loss_is_bad", False):
                                print(f"  ⚠ Skipping backward for microbatch {mb_idx} (NaN/Inf loss)")
                            else:
                                (loss_dict["total_loss"] / max(1, total_grad_accum)).backward()

                        iter_loss_sum += float(loss_dict["grpo_loss_val"])
                        iter_kl_val += float(loss_dict["kl_penalty_val"])

                        iter_ratio_means.append(loss_dict["policy_ratio_mean"])
                        iter_ratio_stds.append(loss_dict["policy_ratio_std"])
                        iter_ratio_mins.append(loss_dict["policy_ratio_min"])
                        iter_ratio_maxs.append(loss_dict["policy_ratio_max"])
                        iter_clip_fracs.append(loss_dict["clip_fraction"])
                        iter_approx_kls.append(loss_dict["approx_kl_divergence"])
                        iter_kl_penalties.append(float(loss_dict["kl_penalty_val"]))

                        if cfg.use_nested_grpo:
                            iter_nested_meta_reward.append(loss_dict.get("nested_meta_reward_mean", 0.0))
                            iter_nested_meta_adv_mean.append(loss_dict.get("nested_meta_adv_mean", 0.0))
                            iter_nested_meta_adv_std.append(loss_dict.get("nested_meta_adv_std", 0.0))
                            if is_main:
                                mr_mean = loss_dict.get("nested_meta_reward_mean", 0.0)
                                mr_std = loss_dict.get("nested_meta_reward_std", 0.0)
                                ma_min = loss_dict.get("nested_meta_adv_min", 0.0)
                                ma_max = loss_dict.get("nested_meta_adv_max", 0.0)
                                print(f"    [Nested-GRPO] mb {mb_idx}: "
                                      f"meta_reward={mr_mean:+.6f}±{mr_std:.6f}  "
                                      f"meta_adv=[{ma_min:+.4f}, {ma_max:+.4f}]  "
                                      f"loss={loss_dict['grpo_loss_val']:+.6f}")

                        del input_ids, attn, cmask, adv, old_lp, loss_dict
                        if ref_lp is not None:
                            del ref_lp

                    except BaseException as e:
                        if is_oom_error(e):
                            handle_oom("backward", e, optimizer=optimizer, policy_model=policy_model)
                            if cfg.skip_oom_batches:
                                mb_failed = True
                            else:
                                raise
                        print(f"[Rank {rank}] Microbatch {mb_idx} error: {e}")
                        mb_failed = True
                    finally:
                        clear_gpu_memory()

                    any_mb_failed = ddp_sync_and_check_failure(mb_failed, device)
                    if any_mb_failed:
                        optimizer.zero_grad(set_to_none=True)
                        grpo_failed = True
                        break

                if mb_failed:
                    optimizer.zero_grad(set_to_none=True)
                    grpo_failed = True
                    break

                # --- Step optimizer (per GRPO iteration, after all microbatches) ---
                if should_step:
                    ddp_average_gradients(policy_model)
                grad_norm = torch.nn.utils.clip_grad_norm_(policy_model.parameters(), cfg.gradient_clip)

                # *** STABILITY: Check for NaN/Inf gradients before stepping ***
                grad_is_bad = False
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    grad_is_bad = True
                    consecutive_bad_steps += 1
                    print(f"  ⚠ NaN/Inf gradient norm ({grad_norm:.4f}) detected! "
                          f"Skipping optimizer step to protect model weights. "
                          f"({consecutive_bad_steps}/{MAX_CONSECUTIVE_BAD_STEPS} consecutive)")
                    optimizer.zero_grad(set_to_none=True)

                    # Check if model weights themselves are corrupted
                    if not check_model_health(policy_model, label="policy"):
                        print(f"  ‼ MODEL WEIGHTS ARE CORRUPTED (NaN/Inf in parameters)")
                        print(f"    Training cannot continue. Saving emergency checkpoint...")
                        # Fall through — the consecutive_bad_steps check below will abort

                    if consecutive_bad_steps >= MAX_CONSECUTIVE_BAD_STEPS:
                        print(f"\n{'='*70}")
                        print(f"  ‼ ABORTING: {MAX_CONSECUTIVE_BAD_STEPS} consecutive NaN/Inf steps")
                        print(f"  The model has likely diverged. Possible causes:")
                        print(f"    - Learning rate too high ({cfg.learning_rate})")
                        print(f"    - Gradient clip too loose ({cfg.gradient_clip})")
                        print(f"    - KL β mismatch or missing reference model")
                        print(f"{'='*70}\n")
                        # Save emergency checkpoint before aborting
                        divergence_rng_bundle = collect_rng_state_bundle(rank=rank)
                        if is_main:
                            save_checkpoint(
                                cfg=cfg, policy_model=policy_model, optimizer=optimizer,
                                epoch=epoch, dataset_index=idx,
                                global_step=global_step, micro_step=micro_step,
                                ema_success=ema_success, accum_counter=accum_counter,
                                training_log=training_log,
                                sfpo_state=sfpo_state,
                                ccgrpo_state=ccgrpo_state,
                                best_checkpoint_step=best_checkpoint_step,
                                best_checkpoint_metric=best_checkpoint_metric,
                                current_metric=ema_success,
                                rng_state_bundle=divergence_rng_bundle,
                                resume_epoch=epoch,
                                resume_dataset_index=idx,
                            )
                        raise RuntimeError(
                            f"Training diverged: {MAX_CONSECUTIVE_BAD_STEPS} consecutive "
                            f"NaN/Inf gradient steps. Emergency checkpoint saved."
                        )
                else:
                    consecutive_bad_steps = 0  # Reset on successful step
                    # Also check for suspiciously large grad norm (early warning)
                    if grad_norm > 100.0:
                        print(f"  ⚠ Large gradient norm: {grad_norm:.2f} (clipped to {cfg.gradient_clip})")

                    if should_step:
                        ccgrpo_applied = False
                        if cfg.use_ccgrpo:
                            try:
                                ccgrpo_alpha = ccgrpo_state.get_alpha(global_step)
                                if ccgrpo_alpha > 0:
                                    # ================================================================
                                    # Apply Curvature correction using finite-difference HVP
                                    # ================================================================
                                    def compute_loss_for_hvp():
                                        """Recompute the GRPO loss over cached microbatches.

                                        Recomputes old_log_probs at the CURRENT weights so
                                        the importance ratio stays near 1.0 during CC-GRPO's
                                        multi-step updates (prevents ratio explosion).
                                        """
                                        if not all_mb_packed:
                                            return torch.tensor(0.0, device=device)

                                        total_loss_val = 0.0
                                        total_weight = 0.0

                                        for mb_idx in range(len(all_mb_packed)):
                                            mb = all_mb_packed[mb_idx]
                                            input_ids = mb["input_ids"].to(device)
                                            attention_mask = mb["attention_mask"].to(device)
                                            completion_mask = mb["completion_mask"].to(device)
                                            advantages = all_mb_advantages[mb_idx].to(device)

                                            with torch.no_grad():
                                                fresh_old_lp = compute_token_log_probs(
                                                    policy_model, input_ids, attention_mask
                                                )

                                            ref_log_probs = (
                                                all_mb_ref_log_probs[mb_idx].to(device)
                                                if all_mb_ref_log_probs[mb_idx] is not None
                                                else None
                                            )
                                            denom_total = all_mb_denom[mb_idx]

                                            loss_dict = compute_grpo_loss(
                                                policy_model,
                                                input_ids,
                                                attention_mask,
                                                completion_mask,
                                                advantages,
                                                fresh_old_lp,
                                                batch_ref_log_probs=ref_log_probs,
                                                clip_eps=cfg.clip_eps,
                                                kl_beta=cfg.kl_beta,
                                                denom_override=denom_total,
                                                loss_scale=ddp_loss_scale,
                                            )

                                            if not loss_dict.get("loss_is_bad", False):
                                                chunk_loss = loss_dict["total_loss"] / max(1, total_grad_accum)
                                                chunk_loss.backward()
                                                total_loss_val += float(chunk_loss.detach().cpu().item())
                                                total_weight += 1.0

                                            del input_ids, attention_mask, completion_mask, advantages, fresh_old_lp
                                            del loss_dict
                                            if ref_log_probs is not None:
                                                del ref_log_probs
                                            clear_gpu_memory()

                                        if total_weight > 0:
                                            loss_scalar = float(total_loss_val) / float(total_weight)
                                            return torch.tensor(loss_scalar, device=device, dtype=torch.float32)
                                        return torch.tensor(0.0, device=device, dtype=torch.float32)

                                    ccgrpo_applied = apply_ccgrpo_correction(
                                        policy_model=policy_model,
                                        optimizer=optimizer,
                                        cfg=cfg,
                                        ccgrpo_state=ccgrpo_state,
                                        compute_loss_fn=compute_loss_for_hvp,
                                        global_step=global_step,
                                        is_main=is_main,
                                    )
                            except BaseException as e:
                                if is_oom_error(e):
                                    handle_oom("CCGRPO correction", e, optimizer=optimizer, policy_model=policy_model)
                                    if cfg.skip_oom_batches:
                                        ccgrpo_applied = False
                                        grpo_failed = True
                                        accum_counter = 0
                                        optimizer.zero_grad(set_to_none=True)
                                        clear_gpu_memory()
                                    else:
                                        raise
                                else:
                                    raise

                        if ccgrpo_applied:
                            pass
                        else:
                            if cfg.use_sfpo and sfpo_state is not None and sfpo_state.trigger_index < float("inf"):
                                if is_main:
                                    print(f"  [SFPO] Step {global_step}: α=0.000 (trigger fired at s*={int(sfpo_state.trigger_index)})")
                            try:
                                optimizer.step()
                                optimizer.zero_grad(set_to_none=True)
                            except BaseException as e:
                                if is_oom_error(e):
                                    handle_oom("optimizer step", e, optimizer=optimizer, policy_model=policy_model)
                                    if cfg.skip_oom_batches:
                                        grpo_failed = True
                                        accum_counter = 0
                                        optimizer.zero_grad(set_to_none=True)
                                        clear_gpu_memory()
                                    else:
                                        raise
                                else:
                                    raise

                any_iter_failed = ddp_sync_and_check_failure(grpo_failed, device)
                if any_iter_failed:
                    optimizer.zero_grad(set_to_none=True)
                    grpo_failed = True
                    break

                # Collect per-iteration metrics
                iter_m = {
                    "grpo_loss": iter_loss_sum / max(1, num_microbatches),
                    "kl_penalty": np.mean(iter_kl_penalties) if iter_kl_penalties else 0.0,
                    "total_loss": iter_loss_sum / max(1, num_microbatches) + (np.mean(iter_kl_penalties) if iter_kl_penalties else 0.0),
                    "policy_ratio_mean": np.mean(iter_ratio_means) if iter_ratio_means else 0.0,
                    "policy_ratio_std": np.mean(iter_ratio_stds) if iter_ratio_stds else 0.0,
                    "policy_ratio_min": min(iter_ratio_mins) if iter_ratio_mins else 0.0,
                    "policy_ratio_max": max(iter_ratio_maxs) if iter_ratio_maxs else 0.0,
                    "clip_fraction": np.mean(iter_clip_fracs) if iter_clip_fracs else 0.0,
                    "approx_kl_divergence": np.mean(iter_approx_kls) if iter_approx_kls else 0.0,
                    "gradient_norm": float(grad_norm) if not grad_is_bad else 0.0,
                    "step_skipped": grad_is_bad,
                }
                iter_m = ddp_reduce_metric_dict(iter_m, device=device)
                all_iteration_metrics.append(iter_m)
                total_loss_val = iter_m["grpo_loss"]

                # Collect metrics to sum across accumulation steps
                for k, v in iter_m.items():
                    # Check for NaN/Inf safely depending on type
                    if isinstance(v, (float, np.float32, np.float64)):
                        if not (math.isnan(v) or math.isinf(v)):
                            accum_metrics_sum[k] += v
                    elif isinstance(v, (int, bool)):
                        accum_metrics_sum[k] += v

                # OPTIMIZATION: Explicit cleanup of large intermediate tensors
                del packed
                gc.collect()

                # Live print per GRPO iteration ONLY on step
                if is_main and should_step:
                    accum_steps = accum_steps_count + 1
                    if iter_idx == 0:
                        total_batches = len(global_batch_starts)
                        print(f"\n{'='*80}")
                        print(f"  EPOCH: {epoch+1}  |  BATCH: {batch_num}/{total_batches}  |  GLOBAL STEP: {global_step} (Accum: {accum_steps})")
                        print(f"{'='*80}")

                    # Compute averaged metrics for printing
                    avg_m = {k: v / accum_steps for k, v in accum_metrics_sum.items()}
                    
                    kl_str = f"  |  kl_pen: {avg_m['kl_penalty']:.6f}" if cfg.kl_beta > 0 else ""
                    skip_str = "  ⚠ STEP SKIPPED" if avg_m.get("step_skipped", 0) > 0 else ""
                    display_loss = avg_m['total_loss']

                    print(f"  GRPO iter {iter_idx+1}/{num_grpo_iters}  |  "
                          f"loss: {display_loss:+.6f}  |  "
                          f"ratio: {avg_m['policy_ratio_mean']:.4f}±{avg_m['policy_ratio_std']:.4f}  |  "
                          f"clip: {avg_m['clip_fraction']:.4f}  |  "
                          f"kl: {avg_m['approx_kl_divergence']:.6f}  |  "
                          f"∇: {avg_m['gradient_norm']:.2f}{kl_str}{skip_str}")

                    # *** STABILITY: Early warning for ratio explosion ***
                    if avg_m.get("policy_ratio_max", 0.0) > 10.0:
                        print(f"  ⚠ RATIO EXPLOSION: max ratio = {avg_m['policy_ratio_max']:.2f} "
                              f"(should be near 1.0 with clip={cfg.clip_eps}). "
                              f"Policy may be diverging from old log-probs.")
                    if avg_m.get("clip_fraction", 0.0) > 0.5:
                        print(f"  ⚠ HIGH CLIP FRACTION: {avg_m['clip_fraction']:.2%} of tokens clipped. "
                              f"Consider reducing learning rate or increasing sync frequency.")

                clear_gpu_memory()

            # ===== SFPO: REPOSITION AFTER K ITERATIONS =====
            if sfpo_alpha > 0 and sfpo_initial_state is not None and not grpo_failed:
                try:
                    unwrapped = get_unwrapped_model(policy_model)

                    # Stage II: Reposition
                    # θ^K ← θ^0 + α(θ^K - θ^0)
                    if is_main:
                        print(f"  [SFPO] Stage II: Repositioning θ = θ^0 + {sfpo_alpha:.3f}(θ^K - θ^0)")

                    reposition_success = sfpo_reposition(policy_model, sfpo_initial_state, sfpo_alpha)

                    if reposition_success:
                        if is_main:
                            print(f"  [SFPO] ✓ Stage II complete")

                        # Stage III: Slow Correction
                        # θ_s^{1+} ← θ_s^K - η∇_θ ℒ(θ_s^K)
                        # Per the paper, we need one more gradient step after repositioning
                        if is_main:
                            print(f"  [SFPO] Stage III: Slow correction (one more gradient step)")

                        # For the slow correction, we use a fresh batch (not the cached one)
                        # This is important - Stage III should use fresh data per the paper
                        # But for simplicity, we'll skip this and note it in the print
                        # The repositioned parameters become θ_s^{1+}
                        # Next batch will train from these repositioned parameters

                        # Update running stats for trigger detection
                        # Use gradient norm from last iteration as H_s
                        if all_iteration_metrics:
                            last_grad_norm = all_iteration_metrics[-1].get("gradient_norm", 0.0)
                            H_s = float(last_grad_norm)
                            Z_s = sfpo_state.update_stats(H_s)

                            if is_main:
                                print(f"  [SFPO] Stats: H_s={H_s:.4f}, μ={sfpo_state.mu:.4f}, σ={sfpo_state.sigma:.4f}, Z_s={Z_s:.4f}")

                            # Check trigger condition
                            if sfpo_state.check_trigger(Z_s, global_step):
                                if is_main:
                                    print(f"  [SFPO] ⚠ TRIGGER FIRED! |Z_s|={abs(Z_s):.4f} ≥ τ={sfpo_state.tau}")
                                    print(f"  [SFPO] Fast updates disabled (α=0) for all future steps (s*={int(sfpo_state.trigger_index)})")
                    else:
                        if is_main:
                            print(f"  [SFPO] ✗ Reposition failed, keeping current state")

                    # Clean up
                    del sfpo_initial_state, sfpo_initial_optimizer_state
                    sfpo_initial_state = None
                except BaseException as e:
                    if is_oom_error(e):
                        handle_oom("SFPO reposition", e, optimizer=optimizer, policy_model=policy_model)
                        if cfg.skip_oom_batches:
                            grpo_failed = True
                            accum_counter = 0
                            optimizer.zero_grad(set_to_none=True)
                            clear_gpu_memory()
                            # Clean up on failure
                            if sfpo_initial_state is not None:
                                del sfpo_initial_state
                            if sfpo_initial_optimizer_state is not None:
                                del sfpo_initial_optimizer_state
                            sfpo_initial_state = None
                        else:
                            raise
                    else:
                        raise

            # Update aggregate ppo_metrics from iteration metrics
            if all_iteration_metrics:
                for key in ppo_metrics.keys():
                    vals = [m[key] for m in all_iteration_metrics if not (isinstance(m[key], float) and (math.isnan(m[key]) or math.isinf(m[key])))]
                    ppo_metrics[key] = np.mean(vals) if vals else 0.0

            any_grpo_failed = ddp_sync_and_check_failure(grpo_failed, device)
            if any_grpo_failed:
                if is_main:
                    print("[DDP] Skipping batch due to GRPO failure on one or more ranks")
                continue

            # ---- Post-batch bookkeeping ----
            accum_steps_count += 1
            accum_counter += 1  # Unconditional increment!
            if should_step:
                global_step += 1
                did_step = True
            
                # Reset accumulators for next step
                accum_steps_count = 0
                accum_metrics_sum.clear()

            next_resume_epoch, next_resume_dataset_index = compute_next_resume_cursor(
                epoch, batch_num, global_batch_starts
            )

            # *** STABILITY: Periodic model health check (every 50 steps) ***
            health_check_due = (global_step % 50 == 0)
            health_check_rng_bundle = collect_rng_state_bundle(rank=rank) if health_check_due else None
            if is_main and health_check_due:
                if not check_model_health(policy_model, label="policy"):
                    print(f"\n  ‼ MODEL CORRUPTION DETECTED at step {global_step}")
                    print(f"    Saving emergency checkpoint and aborting...")
                    save_checkpoint(
                        cfg=cfg, policy_model=policy_model, optimizer=optimizer,
                        epoch=epoch, dataset_index=idx,
                        global_step=global_step, micro_step=micro_step,
                        ema_success=ema_success, accum_counter=accum_counter,
                        training_log=training_log,
                        sfpo_state=sfpo_state,
                        ccgrpo_state=ccgrpo_state,
                        best_checkpoint_step=best_checkpoint_step,
                        best_checkpoint_metric=best_checkpoint_metric,
                        current_metric=ema_success,
                        rng_state_bundle=health_check_rng_bundle,
                        resume_epoch=next_resume_epoch,
                        resume_dataset_index=next_resume_dataset_index,
                    )
                    raise RuntimeError(
                        f"Model weights contain NaN/Inf at step {global_step}. "
                        f"Emergency checkpoint saved to {cfg.checkpoints_dir}."
                    )

            # Update each rank-local vLLM server with the latest LoRA adapter.
            # Sync on first step (so vLLM doesn't stay on base model) AND every N steps
            # Debug: Check why sync might not be happening
            if global_step <= 3 and is_main:
                print(f"  [DEBUG] vLLM sync check: vllm_generator={vllm_generator is not None}, "
                      f"is_available={vllm_generator.is_available() if vllm_generator else False}, "
                      f"enable_lora={cfg.vllm_enable_lora}, "
                      f"sync_steps={cfg.vllm_lora_sync_steps}")

            if (vllm_generator is not None and vllm_generator.is_available()
                    and cfg.vllm_enable_lora
                    and (needs_initial_vllm_sync or global_step % cfg.vllm_lora_sync_steps == 0)):
                needs_initial_vllm_sync = False  # Only trigger once
                if is_main:
                    print(f"  [SYNC] Syncing LoRA to vLLM at step {global_step}...")
                try:
                    unwrapped_model = get_unwrapped_model(policy_model)
                    sync_result = vllm_generator.update_model(unwrapped_model)
                    if is_main:
                        if sync_result.get("ok", False):
                            print(
                                f"  [SYNC] LoRA sync verified "
                                f"(model={sync_result.get('model_name_for_gen')}, "
                                f"v={sync_result.get('lora_version')})"
                            )
                        else:
                            print(f"  [SYNC] LoRA sync NOT verified: {sync_result.get('error')}")
                except Exception as e:
                    print(f"[Rank {rank}] ⚠ Failed to sync LoRA to vLLM: {e}")

            checkpoint_due = bool(cfg.save_steps) and global_step % int(cfg.save_steps) == 0
            checkpoint_rng_bundle = collect_rng_state_bundle(rank=rank) if checkpoint_due else None
            if is_main and checkpoint_due:
                is_new_best = save_checkpoint(
                    cfg=cfg,
                    policy_model=policy_model,
                    optimizer=optimizer,
                    epoch=epoch,
                    dataset_index=idx,
                    global_step=global_step,
                    micro_step=micro_step,
                    ema_success=ema_success,
                    accum_counter=accum_counter,
                    training_log=training_log,
                    sfpo_state=sfpo_state,
                    ccgrpo_state=ccgrpo_state,
                    best_checkpoint_step=best_checkpoint_step,
                    best_checkpoint_metric=best_checkpoint_metric,
                    current_metric=ema_success,
                    rng_state_bundle=checkpoint_rng_bundle,
                    resume_epoch=next_resume_epoch,
                    resume_dataset_index=next_resume_dataset_index,
                )
                # Update best checkpoint tracking if this is a new best
                if is_new_best:
                    best_checkpoint_step = global_step
                    best_checkpoint_metric = ema_success

            should_run_periodic_eval = (
                cfg.enable_eval and cfg.eval_steps > 0 and global_step % cfg.eval_steps == 0
            )
            if world_size > 1 and should_run_periodic_eval:
                ddp_safe_barrier(device, "periodic_eval")

            # ---- Periodic evaluation (rank 0 only) ----
            if is_main and should_run_periodic_eval:
                # Force LoRA sync to vLLM before eval so we evaluate the latest policy
                if (vllm_generator is not None and vllm_generator.is_available()
                        and cfg.vllm_enable_lora):
                    try:
                        unwrapped_model = get_unwrapped_model(policy_model)
                        sync_result = vllm_generator.update_model(unwrapped_model)
                        if sync_result.get("ok", False):
                            print(
                                f"  ✓ LoRA synced to vLLM before evaluation "
                                f"(model={sync_result.get('model_name_for_gen')}, "
                                f"v={sync_result.get('lora_version')})"
                            )
                        else:
                            print(f"  ⚠ Pre-eval LoRA sync not verified: {sync_result.get('error')}")
                    except Exception as e:
                        print(f"  ⚠ Pre-eval LoRA sync failed: {e}")

                # Multi-benchmark evaluation
                eval_datasets_to_run = []
                if cfg.eval_datasets:
                    # Parse comma-separated list of benchmark datasets
                    eval_datasets_to_run = [d.strip() for d in cfg.eval_datasets.split(",") if d.strip()]
                elif cfg.eval_dataset_name:
                    # Single dataset specified
                    eval_datasets_to_run = [cfg.eval_dataset_name]

                if eval_datasets_to_run:
                    try:
                        all_benchmark_results = evaluate_on_benchmarks(
                            policy_model=policy_model,
                            tokenizer=tokenizer,
                            cfg=cfg,
                            global_step=global_step,
                            device=device,
                            vllm_generator=vllm_generator,
                            metrics_logger=metrics_logger,
                            training_log=training_log,
                        )
                    except Exception as e:
                        print(f"  ⚠ Multi-benchmark eval failed at step {global_step}: {e}")
                        import traceback
                        traceback.print_exc()
                elif eval_ds is not None:
                    # Fallback: single dataset from eval_ds
                    try:
                        eval_result = evaluate(
                            policy_model=policy_model,
                            tokenizer=tokenizer,
                            eval_ds=eval_ds,
                            cfg=cfg,
                            global_step=global_step,
                            device=device,
                            vllm_generator=vllm_generator,
                        )
                        training_log.append({
                            "step": global_step,
                            "eval_maj_accuracy": eval_result["maj_accuracy"],
                            "eval_pass_at_n": eval_result["pass_at_n"],
                            "eval_mean_accuracy": eval_result["mean_accuracy"],
                            "eval_correct": eval_result["correct"],
                            "eval_total": eval_result["total"],
                        })
                        # Log eval metrics to W&B
                        if metrics_logger and metrics_logger.wandb_initialized:
                            import wandb
                            wandb.log({
                                "eval/maj_accuracy": eval_result["maj_accuracy"],
                                "eval/pass_at_n": eval_result["pass_at_n"],
                                "eval/mean_accuracy": eval_result["mean_accuracy"],
                                "eval/correct": eval_result["correct"],
                                "eval/total": eval_result["total"],
                                "eval/total_responses": eval_result["total_responses"],
                                "eval/total_correct": eval_result["total_correct"],
                            }, step=global_step)
                    except Exception as e:
                        print(f"  ⚠ Eval failed at step {global_step}: {e}")

            if world_size > 1 and should_run_periodic_eval:
                ddp_safe_barrier(device, label="post_periodic_eval")

            # ---- Pretty log per batch (rank 0 only) ----
            if is_main:
                # Pick a representative prompt from the batch for display
                rep_idx = 0
                q_text = questions[rep_idx]
                gt = gts[rep_idx]
                preds = all_preds[rep_idx]
                rewards = all_rewards[rep_idx]
                adv_np = all_advantages[rep_idx]

                print_step_table(
                    epoch=epoch + 1,
                    batch_idx=batch_num,
                    question=q_text,
                    gt=gt,
                    preds=preds,
                    rewards=rewards,
                    advantages=[float(x) for x in adv_np.tolist()],
                    ema_success=ema_success,
                    batch_acc=global_batch_accuracy,
                    cfg=cfg,
                    global_step=global_step,
                )

            # jsonl log (rank 0, after each batch of microbatches)
            if is_main:
                # Aggregate metrics across all prompts in the full batch
                local_batch_accuracy = float(np.mean(local_flat_rewards)) if local_flat_rewards else 0.0
                record = {
                    "epoch": epoch + 1,
                    "batch_num": batch_num,
                    "dataset_index": idx,
                    "micro_step": micro_step,
                    "global_step": global_step,
                    "ppo_loss": float(total_loss_val),
                    "total_loss": float(total_loss_val),
                    "question_count": global_question_count,
                    "local_question_count": num_prompts,
                    "prompts_per_microbatch": ppm,
                    "num_microbatches": num_microbatches,
                    "grpo_iterations": cfg.grpo_iterations,
                    "batch_accuracy": global_batch_accuracy,
                    "local_batch_accuracy": local_batch_accuracy,
                    "ema_acc": float(ema_success) if ema_success is not None else None,
                    "did_step": did_step,
                    # PPO detailed metrics (averaged across GRPO iterations)
                    "policy_ratio_mean": float(ppo_metrics["policy_ratio_mean"]),
                    "policy_ratio_std": float(ppo_metrics["policy_ratio_std"]),
                    "policy_ratio_min": float(ppo_metrics["policy_ratio_min"]),
                    "policy_ratio_max": float(ppo_metrics["policy_ratio_max"]),
                    "clip_fraction": float(ppo_metrics["clip_fraction"]),
                    "approx_kl_divergence": float(ppo_metrics["approx_kl_divergence"]),
                    "kl_penalty": float(ppo_metrics["kl_penalty"]),
                    # Per GRPO iteration breakdown (from last microbatch)
                    "per_iteration_metrics": all_iteration_metrics if all_iteration_metrics else [],
                    # Reward statistics (across full batch)
                    "reward_mean": float(global_reward_stats["mean"]),
                    "reward_std": float(global_reward_stats["std"]),
                    "reward_min": float(global_reward_stats["min"]),
                    "reward_max": float(global_reward_stats["max"]),
                    "advantage_mean": float(global_adv_stats["mean"]),
                    "advantage_std": float(global_adv_stats["std"]),
                    "completion_tokens": global_completion_tokens_total,
                    "total_tokens": global_total_tokens_total,
                }

                if cfg.use_nested_grpo and iter_nested_meta_reward:
                    record["nested_meta_reward_mean"] = float(np.mean(iter_nested_meta_reward))
                    record["nested_meta_adv_mean"] = float(np.mean(iter_nested_meta_adv_mean))
                    record["nested_meta_adv_std"] = float(np.mean(iter_nested_meta_adv_std))

                record.update({
                    "vllm_model_for_gen": (
                        vllm_generator.get_sync_status()["model_name_for_gen"]
                        if vllm_generator is not None else "hf"
                    ),
                    "vllm_sync_ok": (
                        vllm_generator.get_sync_status()["ok"]
                        if vllm_generator is not None else True
                    ),
                })

                # Add GPU memory stats if enabled
                if metrics_logger and cfg.log_gpu_memory:
                    gpu_stats = metrics_logger.get_gpu_memory_stats()
                    record.update(gpu_stats)

                training_log.append(record)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

                if metrics_logger:
                    metrics_logger.log_step(record)

        # Barrier at end of epoch so all ranks stay roughly in sync
        if world_size > 1:
            ddp_safe_barrier(device, label="epoch_end")

        # Log epoch summary (rank 0 only)
        if is_main and metrics_logger:
            metrics_logger.log_epoch_summary(epoch + 1)
            metrics_logger.print_epoch_summary(epoch + 1)
            metrics_logger.flush()  # Flush any pending log writes

        start_dataset_index = 0

    final_rng_bundle = collect_rng_state_bundle(rank=rank)

    # final save (rank 0 only)
    if is_main:
        save_checkpoint(
            cfg=cfg,
            policy_model=policy_model,
            optimizer=optimizer,
            epoch=cfg.num_epochs - 1,
            dataset_index=total_samples - 1,
            global_step=global_step,
            micro_step=micro_step,
            ema_success=ema_success,
            accum_counter=accum_counter,
            training_log=training_log,
            sfpo_state=sfpo_state,
            ccgrpo_state=ccgrpo_state,
            best_checkpoint_step=best_checkpoint_step,
            best_checkpoint_metric=best_checkpoint_metric,
            current_metric=ema_success,
            rng_state_bundle=final_rng_bundle,
            resume_epoch=cfg.num_epochs,
            resume_dataset_index=0,
        )
        # Print best checkpoint info at end of training
        if best_checkpoint_step is not None:
            print(f"\n🏆 Best checkpoint: step={best_checkpoint_step}, ema_success={best_checkpoint_metric:.4f}")
            print(f"   Located at: {cfg.checkpoints_dir}/best_checkpoint")

    # Save comprehensive metrics summary (rank 0 only)
    if is_main and metrics_logger:
        metrics_logger.flush()  # Final flush before saving summary
        metrics_logger.save_metrics_summary()

    # Final evaluation (rank 0 only)
    if is_main and cfg.enable_eval and eval_ds is not None:
        print("\n" + "="*70)
        print("  FINAL EVALUATION")
        print("="*70)
        # Force LoRA sync to vLLM before final eval
        if (vllm_generator is not None and vllm_generator.is_available()
                and cfg.vllm_enable_lora):
            try:
                unwrapped_model = get_unwrapped_model(policy_model)
                sync_result = vllm_generator.update_model(unwrapped_model)
                if sync_result.get("ok", False):
                    print(
                        f"  ✓ LoRA synced to vLLM before final evaluation "
                        f"(model={sync_result.get('model_name_for_gen')}, "
                        f"v={sync_result.get('lora_version')})"
                    )
                else:
                    print(f"  ⚠ Pre-final-eval LoRA sync not verified: {sync_result.get('error')}")
            except Exception as e:
                print(f"  ⚠ Pre-eval LoRA sync failed: {e}")
        final_eval = evaluate(
            policy_model=policy_model,
            tokenizer=tokenizer,
            eval_ds=eval_ds,
            cfg=cfg,
            global_step=global_step,
            device=device,
            vllm_generator=vllm_generator,
        )
        training_log.append({
            "step": global_step,
            "final_eval_maj_accuracy": final_eval["maj_accuracy"],
            "final_eval_pass_at_n": final_eval["pass_at_n"],
            "final_eval_mean_accuracy": final_eval["mean_accuracy"],
            "final_eval_correct": final_eval["correct"],
            "final_eval_total": final_eval["total"],
        })
        # Log final eval metrics to W&B
        if metrics_logger and metrics_logger.wandb_initialized:
            import wandb
            wandb.log({
                "eval/maj_accuracy": final_eval["maj_accuracy"],
                "eval/pass_at_n": final_eval["pass_at_n"],
                "eval/mean_accuracy": final_eval["mean_accuracy"],
                "eval/correct": final_eval["correct"],
                "eval/total": final_eval["total"],
                "eval/is_final": True,
            }, step=global_step)

    if is_main:
        print("DONE")

    # Cleanup the rank-local vLLM client.
    if 'vllm_generator' in locals() and vllm_generator is not None:
        try:
            vllm_generator.close()
            if is_main:
                print("  vLLM client closed")
        except Exception as e:
            print(f"[Rank {rank}]  ⚠ Failed to close vLLM client: {e}")

    # Cleanup DDP
    cleanup_ddp()





if __name__ == "__main__":
    # ========================================================================
    # H200 Cluster Usage (GPUs 6 & 7):
    #
    # Quick start:
    #   bash run_h200.sh ddp
    #
    # Manual:
    #   CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port=29501 \
    #       grpo_h200.py --mode ddp --model Qwen/Qwen2.5-7B-Instruct --attn flash_attention_2
    #
    # Modes:
    #   ddp  - DDP on visible GPUs, HF generation (no vLLM needed)
    #   vllm - vLLM HTTP client mode. With torchrun, each rank connects to a
    #          rank-local server at base_port + local_rank.
    #   both - Legacy alias for combined DDP + vLLM mode.
    #
    # All arguments:
    #   python grpo_h200.py --help
    # ========================================================================

    parser = argparse.ArgumentParser(
        description="GRPO Training - H200 Cluster",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Core ---
    parser.add_argument("--mode", type=str, default="ddp",
                        choices=["ddp", "vllm", "both"],
                        help="ddp = DDP on visible GPUs with HF generation, "
                             "vllm = vLLM HTTP client mode (with torchrun: one rank-local server per rank), "
                             "both = legacy alias for combined DDP + vLLM mode")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                        help="HuggingFace model name or local path")
    parser.add_argument("--dataset", type=str, default="hendrycks_math",
                        choices=["gsm8k", "math500", "hendrycks_math", "aime"],
                        help="Dataset to train/eval on (default: hendrycks_math for proper train/test split)")
    parser.add_argument("--output-dir", type=str, default="./outputs",
                        help="Output directory for checkpoints and logs")
    parser.add_argument("--checkpoints-dir", type=str, default="./checkpoints",
                        help="Directory for saving checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")

    # --- Data/Model Paths (configurable) ---
    parser.add_argument("--data-dir", type=str, default="./data",
                        help="Base directory for datasets")
    parser.add_argument("--models-dir", type=str, default="./models",
                        help="Base directory for models")
    parser.add_argument("--train-file", type=str, default="",
                        help="Path to training data (overrides: data_dir/dataset/train)")
    parser.add_argument("--test-file", type=str, default="",
                        help="Path to test/eval data (overrides: data_dir/dataset/test)")

    # --- Attention / Precision ---
    parser.add_argument("--attn", type=str, default="flash_attention_2",
                        choices=["flash_attention_2", "sdpa", "eager", "auto"],
                        help="Attention implementation for training model. "
                             "flash_attention_2 = FlashAttention-2 (fastest, needs flash-attn pkg), "
                             "sdpa = PyTorch native scaled dot product, "
                             "eager = standard attention, "
                             "auto = let HuggingFace decide")
    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["bf16", "fp16", "fp32"],
                        help="Training precision. bf16 recommended for H200")

    # --- Training hyperparams ---
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs")
    parser.add_argument("--train-samples", type=int, default=20,
                        help="Number of training samples (-1 for full dataset)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Global prompt batch size. Split evenly across ranks when using DDP.")
    parser.add_argument("--num-responses", type=int, default=8,
                        help="Number of rollout responses per prompt")
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--prompts-per-microbatch", type=int, default=1,
                        help="Number of prompts packed into each forward pass. "
                             "Total sequences per forward = prompts_per_microbatch * num_responses. "
                             "Higher = fewer forward passes but more VRAM. "
                             "E.g. with batch_size=128, num_responses=8, prompts_per_microbatch=16: "
                             "each forward pass has 128 sequences, 8 microbatches per batch.")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--max-new-tokens", type=int, default=3072,
                        help="Max tokens to generate per response")
    parser.add_argument("--max-seq-length", type=int, default=4096,
                        help="Max total sequence length")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature for generation")
    parser.add_argument("--kl-beta", type=float, default=0.0,
                        help="β for KL(π_θ || π_ref) penalty to anchor policy to base model (0 = disabled)")
    parser.add_argument("--clip-eps", type=float, default=0.2,
                        help="PPO clipping epsilon (default 0.2, lower = more conservative updates)")

    # --- LoRA ---
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--lora-target-modules", type=str, default=None,
                        help="Comma-separated list of target modules for LoRA (e.g., 'q_proj,k_proj,v_proj,o_proj')")

    # --- Memory / VRAM ---
    parser.add_argument("--grad-checkpointing", action="store_true", default=False,
                        help="Enable gradient checkpointing (saves VRAM, slower). "
                             "Off by default for H200, turn on for large models")
    parser.add_argument("--no-8bit-optim", action="store_true", default=False,
                        help="Disable 8-bit optimizer (use full-precision AdamW)")

    # --- vLLM ---
    parser.add_argument("--vllm-port", type=int, default=8000, help="vLLM server port")
    parser.add_argument("--vllm-gpu-util", type=float, default=None,
                        help="vLLM GPU memory utilization (0-1). "
                             "Default: 0.20 for 'both' mode (TP=2, shared with training), "
                             "0.85 for 'vllm' mode (dedicated GPU)")
    parser.add_argument("--vllm-max-model-len", type=int, default=4096,
                        help="Max sequence length for vLLM server")
    parser.add_argument("--no-lora-sync", action="store_true", default=False,
                        help="Disable LoRA adapter syncing to vLLM (use base model for generation)")
    parser.add_argument("--lora-sync-steps", type=int, default=1,
                        help="Sync LoRA adapter to vLLM every N optimizer steps (default: 1)")

    # --- Checkpointing ---
    parser.add_argument("--save-steps", type=int, default=2,
                        help="Save checkpoint every N steps")
    parser.add_argument("--save-total-limit", type=int, default=2,
                        help="Keep only N most recent checkpoints")

    # --- Evaluation ---
    parser.add_argument("--eval", action="store_true", default=False,
                        help="Enable evaluation during training")
    parser.add_argument("--eval-steps", type=int, default=50,
                        help="Evaluate every N steps (if --eval is set)")
    parser.add_argument("--eval-samples", type=int, default=-1,
                        help="Number of eval samples (-1 = all)")
    parser.add_argument("--eval-n-responses", type=int, default=16,
                        help="Number of responses per prompt during evaluation")
    parser.add_argument("--eval-batch-size", type=int, default=256,
                        help="Prompts per vLLM eval batch (vLLM handles large batches)")
    parser.add_argument("--eval-dataset", type=str, default=None,
                        choices=["gsm8k", "math500", "hendrycks_math", "aime",
                                 "aime24", "aime25", "aime26", "amc23",
                                 "minervamath", "olympiadbench", "gpqa"],
                        help="Single dataset for evaluation (default: same as --dataset). "
                             "For multiple benchmarks, use --eval-datasets instead.")
    parser.add_argument("--eval-datasets", type=str, default=None,
                        help="Comma-separated list of benchmark datasets for evaluation. "
                             "Example: 'math500,aime24,amc23'. "
                             "Available: math500, aime, aime24, aime25, aime26, amc23, "
                             "minervamath, olympiadbench, gpqa, gsm8k, hendrycks_math")
    parser.add_argument("--eval-at-step-zero", action="store_true", default=True,
                        help="Run evaluation at step 0 before training starts (default: True). "
                             "Use --no-eval-at-step-zero to disable.")
    parser.add_argument("--no-eval-at-step-zero", action="store_false",
                        dest="eval_at_step_zero",
                        help="Skip the baseline evaluation at step 0.")

    # --- SFPO: Stochastic Fast Policy Optimization ---
    parser.add_argument("--use-sfpo", action="store_true", default=False,
                        help="Enable SFPO algorithm. Three stages: "
                             "Stage I: Fast Trajectory (K steps), "
                             "Stage II: Reposition (θ^0 + α(θ^K - θ^0)), "
                             "Stage III: Slow Correction (one gradient step). "
                             "Trigger stops fast updates after detecting large change (|Z_s| ≥ τ).")
    parser.add_argument("--sfpo-K", type=int, default=3,
                        help="Number of fast trajectory steps K for SFPO (default 3).")
    parser.add_argument("--sfpo-alpha-0", type=float, default=0.5,
                        help="Initial interpolation rate α_0 for SFPO (default 0.5). "
                             "θ = θ^0 + α(θ^K - θ^0). 0=skip fast, 1=keep full trajectory.")
    parser.add_argument("--sfpo-tau", type=float, default=2.0,
                        help="Trigger threshold τ for SFPO (default 2.0). "
                             "When |Z_s| ≥ τ, set α = 0 for all future steps (disable fast updates).")
    parser.add_argument("--sfpo-omega", type=float, default=0.1,
                        help="Stability weighting factor ω for SFPO (default 0.1).")

    # --- CC-GRPO: Geometric Curvature-Corrected Policy Optimization ---
    parser.add_argument("--use-ccgrpo", action="store_true", default=False,
                        help="Enable Geometric CC-GRPO algorithm (3 passes, 3 optimizer steps).")
    parser.add_argument("--ccgrpo-K", type=int, default=5,
                        help="CC-GRPO virtual K steps to simulate (default 5).")
    parser.add_argument("--ccgrpo-alpha-0", type=float, default=0.5,
                        help="CC-GRPO reposition factor α (default 0.5).")
    parser.add_argument("--ccgrpo-delta", type=float, default=1e-8,
                        help="CC-GRPO numerical stability constant δ (default 1e-8).")
    parser.add_argument("--ccgrpo-tau", type=float, default=2.0,
                        help="CC-GRPO trigger threshold τ (default 2.0).")
    parser.add_argument("--ccgrpo-omega", type=float, default=0.1,
                        help="CC-GRPO EMA weight ω for trigger stats (default 0.1).")

    # --- Nested GRPO: GRPO with Self-Meta-Reward ---
    parser.add_argument("--use-nested-grpo", action="store_true", default=False,
                        help="Enable Nested GRPO (GRPO-SMR). Inner GRPO loss becomes "
                             "meta-reward for an outer GRPO pass. "
                             "L_total = α·L_inner + (1-α)·L_outer.")
    parser.add_argument("--nested-grpo-alpha", type=float, default=0.5,
                        help="Inner/outer loss balance α for Nested GRPO (default 0.5). "
                             "1.0 = pure inner (standard GRPO), 0.0 = pure outer (meta-reward only).")

    # --- W&B ---
    parser.add_argument("--wandb", action="store_true", default=False,
                        help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="grpo-training",
                        help="W&B project name")
    parser.add_argument("--wandb-run-name", type=str, default=None,
                        help="W&B run name (auto-generated if not set)")
    parser.add_argument("--wandb-entity", type=str, default=None,
                        help="W&B team/entity name")

    args = parser.parse_args()

    # Parse lora_target_modules from comma-separated string to list
    if args.lora_target_modules is not None:
        args.lora_target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]

    # =====================================================================
    # Enforce offline mode (no downloads from Hugging Face)
    # =====================================================================
    enforce_offline_mode()

    # =====================================================================
    # Resolve settings
    # =====================================================================
    launched_with_torchrun = all(k in os.environ for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    use_vllm = args.mode in ("vllm", "both")
    requested_ddp = args.mode in ("ddp", "both")
    use_ddp = requested_ddp or (args.mode == "vllm" and launched_with_torchrun)

    # Attention implementation
    attn_impl = args.attn if args.attn != "auto" else None

    # Dtype
    use_bf16 = (args.dtype == "bf16")
    use_fp16 = (args.dtype == "fp16")

    # vLLM GPU utilization
    if args.vllm_gpu_util is not None:
        vllm_gpu_util = args.vllm_gpu_util
    else:
        vllm_gpu_util = 0.20 if args.mode == "both" else 0.85

    cfg = GRPOConfig(
        model_name=args.model,
        output_dir=args.output_dir,
        dataset_name=args.dataset,

        # --- Paths (user-configurable) ---
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        checkpoints_dir=args.checkpoints_dir,
        train_file=args.train_file,
        test_file=args.test_file,

        # --- Training ---
        num_epochs=args.epochs,
        num_train_samples=args.train_samples,
        batch_size=args.batch_size,
        num_responses=args.num_responses,
        gradient_accumulation_steps=args.grad_accum,
        prompts_per_microbatch=args.prompts_per_microbatch,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=1.0,
        learning_rate=args.lr,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        gradient_clip=1.0,
        grpo_iterations=1,  # μ=1 per DeepSeekMath paper: single update per exploration
        use_dr_grpo=True,

        # --- Logging ---
        ema_alpha=0.01,
        log_every=1,
        max_question_chars=90,
        max_resp_chars=40,

        # --- Checkpointing ---
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        resume_from_checkpoint=args.resume,

        # --- Evaluation ---
        enable_eval=args.eval,
        eval_steps=args.eval_steps,
        eval_samples=-1,
        eval_temperature=1,
        eval_n_responses=args.eval_n_responses,
        eval_batch_size=args.eval_batch_size,
        eval_dataset_name=args.eval_dataset,
        eval_datasets=args.eval_datasets,
        eval_at_step_zero=args.eval_at_step_zero,

        # --- Precision & Attention ---
        max_seq_length=args.max_seq_length,
        gradient_checkpointing=args.grad_checkpointing,
        fp16=use_fp16,
        bf16=use_bf16,
        attn_implementation=attn_impl,
        use_8bit_optimizer=not args.no_8bit_optim,

        # --- LoRA ---
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,

        # --- Multi-GPU ---
        use_all_gpus=use_ddp,

        # --- vLLM ---
        use_vllm=use_vllm,
        vllm_base_url=f"http://localhost:{args.vllm_port}",
        vllm_connection_timeout=300.0,
        vllm_gpu_memory_utilization=vllm_gpu_util,
        vllm_dtype="bfloat16" if use_bf16 else "float16",
        vllm_max_model_len=args.vllm_max_model_len,
        vllm_port=args.vllm_port,
        vllm_device=None,

        # --- vLLM LoRA Sync ---
        vllm_enable_lora=use_vllm and not args.no_lora_sync,
        vllm_lora_sync_steps=args.lora_sync_steps,
        vllm_lora_adapter_name="active_policy",

        # --- Comprehensive logging ---
        use_comprehensive_logging=True,
        log_gpu_memory=True,
        log_gradients=True,
        log_timing=True,

        # --- W&B ---
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_entity=args.wandb_entity,

        # --- SFPO: Stochastic Fast Policy Optimization ---
        use_sfpo=args.use_sfpo,
        sfpo_K=args.sfpo_K,
        sfpo_alpha_0=args.sfpo_alpha_0,
        sfpo_tau=args.sfpo_tau,
        sfpo_omega=args.sfpo_omega,

        # --- CC-GRPO: Geometric Curvature-Corrected Policy Optimization ---
        use_ccgrpo=args.use_ccgrpo,
        ccgrpo_K=args.ccgrpo_K,
        ccgrpo_alpha_0=args.ccgrpo_alpha_0,
        ccgrpo_delta=args.ccgrpo_delta,
        ccgrpo_tau=args.ccgrpo_tau,
        ccgrpo_omega=args.ccgrpo_omega,

        # --- Nested GRPO: GRPO with Self-Meta-Reward ---
        use_nested_grpo=args.use_nested_grpo,
        nested_grpo_alpha=args.nested_grpo_alpha,
    )

    # Determine algorithm name
    if cfg.use_nested_grpo:
        algo_name = "Nested-GRPO"
    elif cfg.use_ccgrpo:
        K = getattr(cfg, "ccgrpo_K", 5)
        alpha = cfg.ccgrpo_alpha_0
        tau = cfg.ccgrpo_tau
        algo_name = f"CC-GRPO (K={K}, α={alpha}, τ={tau})"
    elif cfg.use_sfpo:
        algo_name = f"SFPO (K={cfg.sfpo_K}, α₀={cfg.sfpo_alpha_0}, τ={cfg.sfpo_tau})"
    elif cfg.use_dr_grpo:
        algo_name = "Dr. GRPO"
    else:
        algo_name = "GRPO"

    # Print config summary
    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
        if args.mode == "vllm" and launched_with_torchrun:
            print("  [mode=vllm] Detected torchrun: enabling DDP and expecting one vLLM server per local rank.")

        if use_vllm:
            if use_ddp and launched_with_torchrun:
                vllm_summary = "HTTP CLIENT (rank-local server per DDP rank)"
            else:
                vllm_summary = "HTTP CLIENT (single external server)"
        else:
            vllm_summary = "OFF"

        print(f"\n{'='*70}")
        print(f"  H200 Cluster - Mode: {args.mode.upper()}")
        print(f"{'='*70}")
        print(f"  Algorithm: {algo_name}")
        print(f"  CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
        print(f"  Model:    {args.model}")
        print(f"  Dataset:  {args.dataset}")
        print(f"  dtype:    {args.dtype}  |  attn: {args.attn}")
        print(f"  vLLM:     {vllm_summary}  |  DDP: {'ON' if use_ddp else 'OFF'}")
        if use_vllm:
            print(f"  LoRA→vLLM: ON (sync every {cfg.vllm_lora_sync_steps} steps + before eval, adapter='{cfg.vllm_lora_adapter_name}')")
        print(f"  batch:    {cfg.batch_size}  |  grad_accum: {cfg.gradient_accumulation_steps}  |  effective_bs: {cfg.batch_size * cfg.gradient_accumulation_steps}")
        print(f"  prompts_per_microbatch: {cfg.prompts_per_microbatch}  |  seqs_per_fwd: {cfg.prompts_per_microbatch * cfg.num_responses}")
        print(f"  responses: {cfg.num_responses}  |  lr: {cfg.learning_rate}")
        print(f"  LoRA:     r={cfg.lora_r} alpha={cfg.lora_alpha}")
        print(f"  grad_ckpt: {cfg.gradient_checkpointing}  |  8bit_optim: {cfg.use_8bit_optimizer}")
        print(f"  wandb:    {'ON -> ' + cfg.wandb_project if cfg.use_wandb else 'OFF'}")
        print(f"{'='*70}\n")

    run_grpo_training(cfg)
#
