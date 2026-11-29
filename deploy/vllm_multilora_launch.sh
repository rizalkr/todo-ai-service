#!/usr/bin/env bash
# ==============================================================================
# Workloop Multi-LoRA — Persistent GPU vLLM OpenAI-Compatible Launcher
#
# Serves a single `Qwen/Qwen2.5-7B-Instruct` base model with isolated LoRA
# adapters (`workloop`, `kosera`, `portfolio`) and Hermes tool-call parsing.
#
# Usage:
#   chmod +x deploy/vllm_multilora_launch.sh
#   LLM_API_KEY=your-secret ./deploy/vllm_multilora_launch.sh
#
# Custom adapter paths:
#   WORKLOOP_LORA_PATH=/models/workloop-lora \
#   KOSERA_LORA_PATH=/models/kosera-lora \
#   PORTFOLIO_LORA_PATH=/models/portfolio-lora \
#   LLM_API_KEY=your-secret ./deploy/vllm_multilora_launch.sh
#
# Corresponding Workloop Gateway (.env):
#   LLM_PROVIDER=openai-compatible
#   LLM_SERVICE_URL=http://<gpu-host>:8001
#   LLM_MODEL_NAME=workloop
#   LLM_API_KEY=your-secret
#
# Corresponding Kosera / Portfolio Gateway (.env):
#   LLM_MODEL_NAME=kosera     # or "portfolio"
# ==============================================================================

set -euo pipefail

BASE_MODEL_ID="${BASE_MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_LORAS="${MAX_LORAS:-4}"
MAX_LORA_RANK="${MAX_LORA_RANK:-16}"

WORKLOOP_LORA_PATH="${WORKLOOP_LORA_PATH:-./outputs-phase-4/lora_adapter}"
KOSERA_LORA_PATH="${KOSERA_LORA_PATH:-../kosera-ai-service/outputs-phase-4/lora_adapter}"
PORTFOLIO_LORA_PATH="${PORTFOLIO_LORA_PATH:-../portfolio-ai-service/outputs-phase-4/lora_adapter}"

LORA_MODULES=()

if [[ -n "${LORA_MODULES_OVERRIDE:-}" ]]; then
  read -r -a LORA_MODULES <<< "${LORA_MODULES_OVERRIDE}"
else
  for spec in \
    "workloop=${WORKLOOP_LORA_PATH}" \
    "kosera=${KOSERA_LORA_PATH}" \
    "portfolio=${PORTFOLIO_LORA_PATH}"
  do
    name="${spec%%=*}"
    path="${spec#*=}"
    if [[ -f "${path}/adapter_config.json" ]]; then
      LORA_MODULES+=("${name}=${path}")
    else
      echo "[warn] Skipping adapter '${name}': missing ${path}/adapter_config.json" >&2
    fi
  done
fi

if [[ ${#LORA_MODULES[@]} -eq 0 ]]; then
  echo "[error] No valid LoRA adapters found. Train or mount at least one adapter before launching vLLM." >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "${LLM_API_KEY:-}" ]]; then
  EXTRA_ARGS+=(--api-key "${LLM_API_KEY}")
fi

echo "Launching vLLM Multi-LoRA OpenAI-compatible server..."
echo "  Base model         : ${BASE_MODEL_ID}"
echo "  Bind               : ${HOST}:${PORT}"
echo "  Dtype / Max len    : ${DTYPE} / ${MAX_MODEL_LEN}"
echo "  LoRA modules       : ${LORA_MODULES[*]}"

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "${BASE_MODEL_ID}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-lora \
  --max-loras "${MAX_LORAS}" \
  --max-lora-rank "${MAX_LORA_RANK}" \
  --lora-modules "${LORA_MODULES[@]}" \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  "${EXTRA_ARGS[@]}"
