#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"

# 读取根目录 .env 覆盖默认配置（如 PORT/BACKEND_PORT/FRONTEND_PORT/VITE_API_BASE_URL 等）
if [ -f "$ROOT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

BACKEND_PORT=${BACKEND_PORT:-${PORT:-8004}}
FRONTEND_PORT=${FRONTEND_PORT:-5174}
FRONTEND_API_BASE="${FRONTEND_API_BASE:-${VITE_API_BASE_URL:-http://localhost:${BACKEND_PORT}/api}}"

# Kill any process that is still holding GPU memory.
clean_gpu() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found; skip GPU cleanup."
    return
  fi

  local PIDS
  # List compute processes; awk filters out empty lines.
  PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF')
  if [[ -z "$PIDS" ]]; then
    echo "GPU is already free."
    return
  fi

  echo "Killing GPU compute processes: $PIDS"
  # shellcheck disable=SC2086
  kill -9 $PIDS 2>/dev/null || true
  sleep 2
  echo "GPU cleanup done."
}

kill_port() {
  local PORT=$1
  if lsof -i :"$PORT" >/dev/null 2>&1; then
    echo "Port $PORT is in use, killing existing process..."
    lsof -ti :"$PORT" | xargs kill -9
    echo "Port $PORT cleared."
  else
    echo "Port $PORT is free."
  fi
}

clean_gpu

kill_port "$BACKEND_PORT"
kill_port "$FRONTEND_PORT"

echo "Starting backend on $BACKEND_PORT..."
(
  cd "$BACKEND_DIR"
  PORT="$BACKEND_PORT" ./run_dev.sh
) &
BACK_PID=$!

echo "Starting frontend on $FRONTEND_PORT (API -> $FRONTEND_API_BASE)..."
(
  cd "$FRONTEND_DIR"
  VITE_API_BASE_URL="$FRONTEND_API_BASE" npm run dev -- --port "$FRONTEND_PORT"
) &
FRONT_PID=$!

trap 'echo "Stopping..."; kill $BACK_PID $FRONT_PID' INT TERM

wait $BACK_PID $FRONT_PID
