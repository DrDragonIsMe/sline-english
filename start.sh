#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_FILE="/tmp/sline.log"
PID_FILE="/tmp/sline.pid"
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
export PORT HOST

cd "$PROJECT_DIR"

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "服务已在运行 (PID: $(cat "$PID_FILE"))"
    echo "访问 http://127.0.0.1:$PORT"
    exit 0
fi

# Check if port is in use by another process
if lsof -ti:"$PORT" >/dev/null 2>&1; then
    echo "错误：端口 $PORT 已被占用"
    lsof -i:"$PORT"
    exit 1
fi

nohup python "$PROJECT_DIR/app.py" > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

sleep 2
if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "服务已启动 (PID: $(cat "$PID_FILE"))"
    echo "访问 http://127.0.0.1:$PORT"
    echo "日志：tail -f $LOG_FILE"
else
    echo "服务启动失败，请查看日志："
    tail -20 "$LOG_FILE"
    rm -f "$PID_FILE"
    exit 1
fi
