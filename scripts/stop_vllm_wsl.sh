#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${VLLM_PID_FILE:-$HOME/vllm_qwen05b.pid}"

if [[ ! -f "$PID_FILE" ]]; then
  echo "No vLLM PID file found"
  exit 0
fi

pid="$(cat "$PID_FILE")"
if kill -0 "$pid" 2>/dev/null; then
  kill "$pid"
  echo "Stopped vLLM process $pid"
else
  echo "vLLM process $pid is not running"
fi

rm -f "$PID_FILE"
