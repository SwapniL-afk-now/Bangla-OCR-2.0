#!/usr/bin/env bash
# ===================================================================
# run_egas.sh — Launch EGAS (Execution-Guided Adaptive Search)
#
# Starts a vLLM 0.16.0 HTTP server (OpenAI-compatible) on GPU 7,
# then runs egas_agent.py which connects via HTTP client.
# All LLM calls go through the HTTP API — same pattern as lrpo.py.
#
# Paths and conventions match gxpo_qwen1.5B_math.sh.
#
# Usage:
#   bash run_egas.sh                     # default: 30 problems, GPU 7
#   bash run_egas.sh --n_problems 5      # quick test
#   bash run_egas.sh --gpu 4             # different GPU
#   bash run_egas.sh --batch_size 3      # fewer concurrent problems
#   bash run_egas.sh --k_values 1,5,10   # consolidated PASS@K / MAJ@K plot range
#
# Plotting dependency:
#   - matplotlib (required for consolidated evaluation figures)
# ===================================================================

set -euo pipefail

# ===================================================================
# PATHS (matching gxpo_qwen1.5B_math.sh)
# ===================================================================
MODELS_DIR="$HOME/lookahead/lookahead_codes/models/local"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EGAS_PY="${SCRIPT_DIR}/egas_agent.py"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

# ===================================================================
# DEFAULTS (H200 143GB, single GPU)
# ===================================================================
GPU_ID=7
VLLM_PORT=8009
MODEL_FOLDER="Qwen2.5-Math-1.5B"
MODEL_HF="Qwen/Qwen2.5-Math-1.5B"
MAX_MODEL_LEN=4096
GPU_MEM_UTIL=0.35          # 1.5B model ~3GB; rest for KV cache batching
N_PROBLEMS=30
PROBLEM_BATCH_SIZE=5       # concurrent problems (5 × ~12 paths = ~60 vLLM reqs)
VLLM_MAX_MODEL_LEN=4096    # vLLM server context window
K_VALUES="1,2,4,8,12,16"   # plotted/evaluated K values for PASS@K / MAJ@K / REWARD@K
SELECTION_MODE="${EGAS_SELECTION_MODE:-ecp}"
ECP_REWARD_PRIOR="${EGAS_ECP_REWARD_PRIOR:-0.15}"

# LoRA (matching gxpo_qwen1.5B_math.sh)
LORA_R=512
LORA_ALPHA=1024
LORA_MODEL_NAME="active_policy"  # vLLM serves LoRA under this name

# TTT (Test-Time Training) — set TTT_EPOCHS > 0 to enable
# Generate paths ONCE, then train for 80 epochs.
# Each epoch = 30 problems / 5 batch = 6 GRPO updates, 6 LoRA syncs.
# 80 epochs = 480 GRPO updates, 480 LoRA syncs.
TTT_EPOCHS="${TTT_EPOCHS:-80}"      # 0 = inference only, 80 = full training
TTT_MICRO_BS=4                     # turns per microbatch (gradient accumulation)
TTT_LR="1e-6"
TTT_KL_BETA="0.001"
TTT_CLIP_EPS="0.15"
TTT_SAVE_EVERY=1                    # checkpoint every N epochs
TTT_EVAL_EVERY=1                   # re-generate + full eval every N epochs
TTT_REFRESH_EVERY=1                 # recompute old_log_probs every N epochs
TTT_RESUME_EPOCH="${TTT_RESUME_EPOCH:-0}"

# ===================================================================
# PARSE CLI ARGS
# ===================================================================
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)         GPU_ID="$2";             shift 2 ;;
        --port)        VLLM_PORT="$2";          shift 2 ;;
        --model)       MODEL_FOLDER="$2";       shift 2 ;;
        --max_len)     MAX_MODEL_LEN="$2";      shift 2 ;;
        --n_problems)  N_PROBLEMS="$2";         shift 2 ;;
        --batch_size)  PROBLEM_BATCH_SIZE="$2"; shift 2 ;;
        --gpu_mem)     GPU_MEM_UTIL="$2";       shift 2 ;;
        --k_values)    K_VALUES="$2";           shift 2 ;;
        --ttt_epochs)  TTT_EPOCHS="$2";         shift 2 ;;
        *)             echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ===================================================================
# RESOLVE MODEL PATH (same convention as gxpo_qwen1.5B_math.sh)
# ===================================================================
MODEL_PATH="${MODELS_DIR}/${MODEL_FOLDER}"

if [ ! -d "$MODEL_PATH" ]; then
    echo "Local model not found at $MODEL_PATH"
    echo "Will use HuggingFace: $MODEL_HF"
    MODEL_PATH="$MODEL_HF"
fi

# ===================================================================
# OUTPUT DIRECTORY
# ===================================================================
OUTPUT_DIR="${SCRIPT_DIR}/outputs/egas_${MODEL_FOLDER}_${RUN_STAMP}"
mkdir -p "$OUTPUT_DIR"
VLLM_LOG="${OUTPUT_DIR}/vllm_server.log"
MPLCONFIGDIR="${OUTPUT_DIR}/.matplotlib"
mkdir -p "${MPLCONFIGDIR}"

# ===================================================================
# CLEANUP ON EXIT
# ===================================================================
VLLM_PID=""
cleanup() {
    echo ""
    echo "Cleaning up ..."
    if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "Stopping vLLM server (PID ${VLLM_PID}) ..."
        kill "${VLLM_PID}" 2>/dev/null || true
        wait "${VLLM_PID}" 2>/dev/null || true
        echo "vLLM server stopped."
    fi
}
trap cleanup EXIT INT TERM

# ===================================================================
# WANDB LOGGING
# ===================================================================
WANDB_PROJECT="egas_math"
WANDB_RUN_NAME="EGAS_${MODEL_FOLDER}_${RUN_STAMP}"
export WANDB_API_KEY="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"

# ===================================================================
# ENVIRONMENT
# ===================================================================
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export MASTER_PORT="${MASTER_PORT:-29509}"  # avoid conflicts with gxpo (29505)
export NCCL_P2P_DISABLE=1
export MPLCONFIGDIR="${MPLCONFIGDIR}"

echo ""
echo "====================================================================="
echo "  EGAS — Execution-Guided Adaptive Search"
echo "====================================================================="
echo "  GPU:            ${GPU_ID} (H200)"
echo "  vLLM port:      ${VLLM_PORT} (HTTP OpenAI-compatible)"
echo "  Model:          ${MODEL_FOLDER}"
echo "  Model path:     ${MODEL_PATH}"
echo "  Max context:    ${MAX_MODEL_LEN}"
echo "  Problems:       ${N_PROBLEMS}"
echo "  Batch size:     ${PROBLEM_BATCH_SIZE} problems concurrent"
echo "  Eval K values:  ${K_VALUES}"
echo "  Selector:       ${SELECTION_MODE} (ECP prior=${ECP_REWARD_PRIOR})"
echo "  Output:         ${OUTPUT_DIR}"
if [ "${TTT_EPOCHS}" -gt 0 ] 2>/dev/null; then
    echo ""
    echo "  TTT (Test-Time Training):"
    echo "    Epochs:       ${TTT_EPOCHS}"
    echo "    Batch size:   ${PROBLEM_BATCH_SIZE} problems"
    echo "    Microbatch:   ${TTT_MICRO_BS} turns"
    echo "    Updates/epoch: $((N_PROBLEMS / PROBLEM_BATCH_SIZE))"
    echo "    Total updates: $(( TTT_EPOCHS * N_PROBLEMS / PROBLEM_BATCH_SIZE ))"
    echo "    LR:           ${TTT_LR}"
    echo "    KL beta:      ${TTT_KL_BETA}"
    echo "    Clip eps:     ${TTT_CLIP_EPS}"
    echo "    Checkpoint:   every ${TTT_SAVE_EVERY} epochs"
    echo "    Full eval:    every ${TTT_EVAL_EVERY} epochs"
    echo "    Refresh ref:  every ${TTT_REFRESH_EVERY} epochs"
    if [ "${TTT_RESUME_EPOCH}" -gt 0 ] 2>/dev/null; then
        echo "    Resume from:  epoch ${TTT_RESUME_EPOCH}"
    fi
fi
echo "====================================================================="
echo ""

# ===================================================================
# VERIFY PYTHON / PLOTTING DEPS
# ===================================================================
echo "[0/4] Checking Python dependencies ..."
if ! python3 -c "import matplotlib" >/dev/null 2>&1; then
    echo "ERROR: matplotlib is required for consolidated EGAS plots."
    echo "Install with: pip install matplotlib"
    exit 1
fi
echo "  matplotlib: OK"

# ===================================================================
# VERIFY VLLM VERSION
# ===================================================================
echo "[1/4] Checking vLLM installation ..."
VLLM_VERSION=$(python3 -c "import vllm; print(vllm.__version__)" 2>/dev/null || echo "NOT_FOUND")
echo "  vLLM version: ${VLLM_VERSION}"
if [[ "${VLLM_VERSION}" == "NOT_FOUND" ]]; then
    echo "ERROR: vLLM not installed. Install with: pip install vllm==0.16.0"
    exit 1
fi
if [[ "${VLLM_VERSION}" != 0.16.* ]]; then
    echo "WARNING: Expected vllm==0.16.x, got ${VLLM_VERSION}"
    echo "  Install correct version: pip install vllm==0.16.0"
fi

# ===================================================================
# CREATE IDENTITY LORA ADAPTER
# ===================================================================
# Same pattern as gxpo_qwen1.5B_math.sh: create an identity LoRA
# (zero-initialized, so base model behavior is preserved).
# vLLM serves it under LORA_MODEL_NAME ("active_policy").
# After GRPO updates, the adapter weights are saved here and
# hot-reloaded by vLLM via HTTP API — no server restart needed.
# ===================================================================
LORA_ADAPTER_DIR="${OUTPUT_DIR}/_live_lora_adapter"
mkdir -p "${LORA_ADAPTER_DIR}"

echo "[2/4] Creating identity LoRA adapter ..."
echo "  r=${LORA_R}, alpha=${LORA_ALPHA}, targets=q/k/v/o_proj"
echo "  Path: ${LORA_ADAPTER_DIR}"

python3 - <<PYEOF
import torch
from transformers import AutoModelForCausalLM, AutoConfig
from peft import LoraConfig, get_peft_model, TaskType

config = AutoConfig.from_pretrained("${MODEL_PATH}")
model = AutoModelForCausalLM.from_pretrained(
    "${MODEL_PATH}",
    config=config,
    torch_dtype=torch.float16,
    device_map="cpu",
    trust_remote_code=True,
)
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=${LORA_R},
    lora_alpha=${LORA_ALPHA},
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
model = get_peft_model(model, lora_config)
model.save_pretrained("${LORA_ADAPTER_DIR}")
print("  Identity LoRA adapter created.")
PYEOF

# ===================================================================
# LAUNCH VLLM HTTP SERVER WITH LORA
# ===================================================================
# vLLM serves an OpenAI-compatible HTTP API at http://127.0.0.1:PORT/v1
# egas_agent.py connects via: OpenAI(base_url="http://127.0.0.1:PORT/v1")
# All LLM calls use model="active_policy" to route through the LoRA adapter.
# vLLM handles continuous batching of concurrent requests on GPU.
#
# For TTT: after GRPO updates LoRA weights, save to LORA_ADAPTER_DIR
# and call PUT /v1/lora/update to hot-reload — no server restart.
# ===================================================================
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1

echo ""
echo "[3/4] Starting vLLM HTTP server with LoRA ..."
echo "  Base model:  ${MODEL_PATH}"
echo "  LoRA name:   ${LORA_MODEL_NAME}"
echo "  LoRA path:   ${LORA_ADAPTER_DIR}"
echo "  Endpoint:    http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"

python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN}" \
    --dtype float16 \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --disable-log-requests \
    --enable-lora \
    --max-lora-rank "${LORA_R}" \
    --max-loras 2 \
    --lora-modules "${LORA_MODEL_NAME}=${LORA_ADAPTER_DIR}" \
    > "${VLLM_LOG}" 2>&1 &

VLLM_PID=$!
echo "  PID: ${VLLM_PID} | Log: ${VLLM_LOG}"

# Wait for HTTP health endpoint
echo "  Waiting for HTTP server ..."
MAX_WAIT=300
for i in $(seq 1 ${MAX_WAIT}); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "ERROR: vLLM process died. Last 30 lines:"
        tail -30 "${VLLM_LOG}"
        exit 1
    fi
    if curl -s -o /dev/null -w "%{http_code}" \
        "http://127.0.0.1:${VLLM_PORT}/health" 2>/dev/null | grep -q "200"; then
        echo "  HTTP server ready! (${i}s)"
        break
    fi
    if [[ $i -eq ${MAX_WAIT} ]]; then
        echo "ERROR: vLLM HTTP server failed to start within ${MAX_WAIT}s"
        tail -30 "${VLLM_LOG}"
        exit 1
    fi
    sleep 1
done

# Verify LoRA adapter is served
echo "  Available models:"
curl -s "http://127.0.0.1:${VLLM_PORT}/v1/models" | python3 -c "
import sys, json
data = json.load(sys.stdin)
for m in data.get('data', []):
    print(f\"    - {m['id']}\")
" 2>/dev/null || echo "    (could not query models endpoint)"

# ===================================================================
# RUN EGAS
# ===================================================================
echo ""
echo "[4/4] Running EGAS agent ..."
echo "  HTTP client -> http://127.0.0.1:${VLLM_PORT}/v1"
echo "  Model name in API calls: ${LORA_MODEL_NAME}"
echo "  ${PROBLEM_BATCH_SIZE} problems × ~12 paths = ~60 concurrent HTTP requests"
echo "  vLLM continuous batching on GPU ${GPU_ID}"
echo ""

# Pass config to egas_agent.py via environment variables
# egas_agent.py uses: OpenAI(base_url=f"http://127.0.0.1:{VLLM_PORT}/v1")
# model="active_policy" routes through the LoRA adapter
export EGAS_VLLM_PORT="${VLLM_PORT}"
export EGAS_GPU_ID="${GPU_ID}"
export EGAS_N_PROBLEMS="${N_PROBLEMS}"
export EGAS_MODEL="${LORA_MODEL_NAME}"
export EGAS_MAX_MODEL_LEN="${MAX_MODEL_LEN}"
export EGAS_SKIP_VLLM_LAUNCH="1"
export EGAS_LORA_ADAPTER_DIR="${LORA_ADAPTER_DIR}"
export EGAS_PROBLEM_BATCH_SIZE="${PROBLEM_BATCH_SIZE}"
export EGAS_WANDB_PROJECT="${WANDB_PROJECT}"
export EGAS_WANDB_RUN_NAME="${WANDB_RUN_NAME}"
export EGAS_TTT_EPOCHS="${TTT_EPOCHS}"
export EGAS_TTT_MICRO_BS="${TTT_MICRO_BS}"
export EGAS_TTT_LR="${TTT_LR}"
export EGAS_TTT_KL_BETA="${TTT_KL_BETA}"
export EGAS_TTT_CLIP_EPS="${TTT_CLIP_EPS}"
export EGAS_TTT_GRAD_CLIP="0.5"
export EGAS_TTT_SAVE_EVERY="${TTT_SAVE_EVERY}"
export EGAS_TTT_EVAL_EVERY="${TTT_EVAL_EVERY}"
export EGAS_TTT_REFRESH_EVERY="${TTT_REFRESH_EVERY}"
export EGAS_TTT_RESUME_EPOCH="${TTT_RESUME_EPOCH}"
export EGAS_TTT_LORA_R="${LORA_R}"
export EGAS_TTT_LORA_ALPHA="${LORA_ALPHA}"
export EGAS_BASE_MODEL_PATH="${MODEL_PATH}"
export EGAS_EVAL_K_VALUES="${K_VALUES}"
export EGAS_SELECTION_MODE="${SELECTION_MODE}"
export EGAS_ECP_REWARD_PRIOR="${ECP_REWARD_PRIOR}"

cd "${SCRIPT_DIR}"
python3 "${EGAS_PY}" 2>&1 | tee "${OUTPUT_DIR}/run.log"

# Copy results to output dir
for f in egas_analysis.json egas_results.csv egas_grpo_data.json; do
    if [ -f "${SCRIPT_DIR}/${f}" ]; then
        cp -f "${SCRIPT_DIR}/${f}" "${OUTPUT_DIR}/"
        echo "  Copied: ${f}"
    fi
done

PLOT_FILES=(
    egas_pass_at_k.png
    egas_maj_at_k.png
    egas_reward_at_k.png
    egas_all_metrics.png
    egas_metrics_comparison.png
    egas_eval_metrics.png
    egas_difficulty_breakdown.png
    egas_domain_breakdown.png
    egas_selection_methods.png
)

for f in "${PLOT_FILES[@]}"; do
    if [ -f "${SCRIPT_DIR}/${f}" ]; then
        cp -f "${SCRIPT_DIR}/${f}" "${OUTPUT_DIR}/"
        echo "  Copied: ${f}"
    fi
done

echo ""
echo "====================================================================="
echo "  Done!"
echo "  Results:    ${OUTPUT_DIR}/egas_results.csv"
echo "  Analysis:   ${OUTPUT_DIR}/egas_analysis.json"
echo "  GRPO data:  ${OUTPUT_DIR}/egas_grpo_data.json"
echo "  Plots:      ${OUTPUT_DIR}/*.png"
echo "  vLLM log:   ${VLLM_LOG}"
echo "====================================================================="
