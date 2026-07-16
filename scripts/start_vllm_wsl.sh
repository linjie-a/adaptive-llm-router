#!/usr/bin/env bash
set -euo pipefail

VENV="${VLLM_VENV:-$HOME/venvs/adaptive-router-vllm}"
CACHE_ROOT="${HF_HOME:-$HOME/.cache/huggingface}"
SERVED_MODEL="${VLLM_SERVED_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
LOG_FILE="${VLLM_LOG_FILE:-$HOME/vllm_qwen05b.log}"
PID_FILE="${VLLM_PID_FILE:-$HOME/vllm_qwen05b.pid}"

MODEL="${VLLM_MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"

export HF_HOME="$CACHE_ROOT"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "vLLM is already running with PID $(cat "$PID_FILE")"
  exit 0
fi

nohup "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$SERVED_MODEL" \
  --dtype half \
  --max-model-len 512 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 16 \
  --enforce-eager \
  --host 0.0.0.0 \
  --port 8000 \
  >"$LOG_FILE" 2>&1 </dev/null &

pid=$!
echo "$pid" >"$PID_FILE"
sleep 2

if kill -0 "$pid" 2>/dev/null; then
  echo "vLLM started with PID $pid"
  echo "Log: $LOG_FILE"
else
  echo "vLLM failed to start. Check $LOG_FILE" >&2
  exit 1
fi
