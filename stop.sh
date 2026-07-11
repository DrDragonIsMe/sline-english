#!/bin/bash

PID_FILE="/tmp/sline.pid"

if [ -f "$PID_FILE" ]; then
    PID="$(cat "$PID_FILE")"
    if kill -0 "$PID" 2>/dev/null; then
        kill "$PID"
        sleep 1
        if kill -0 "$PID" 2>/dev/null; then
            kill -9 "$PID"
        fi
        echo "服务已停止 (PID: $PID)"
    else
        echo "服务未运行"
    fi
    rm -f "$PID_FILE"
else
    echo "未找到 PID 文件，尝试查找并停止 python app.py 进程..."
    pkill -f "python app.py" 2>/dev/null && echo "已停止" || echo "没有运行中的服务"
fi
