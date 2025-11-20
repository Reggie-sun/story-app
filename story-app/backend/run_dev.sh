#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=$(pwd)/app
PORT=8004

# 检查端口是否被占用并杀死对应进程
if lsof -i :"$PORT" >/dev/null 2>&1; then
  echo "Port $PORT is in use, killing process..."
  lsof -ti :"$PORT" | xargs kill -9
  echo "Port $PORT has been cleared."
else
  echo "Port $PORT is free."
fi

# 启动 uvicorn
echo "Starting Uvicorn on port $PORT..."
uvicorn app.main:app --reload --port "$PORT"
