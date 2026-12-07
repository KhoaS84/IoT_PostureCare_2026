#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$DIR/server.pid"

if [ -f "$PID_FILE" ]; then
    OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        kill "$OLD_PID" 2>/dev/null || true
        sleep 1
    fi
    rm -f "$PID_FILE"
fi

[ -f "$DIR/.env" ] && set -a && source "$DIR/.env" && set +a

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    for cand in "/home/raspi5/IoT_Labs/.venv/bin/python" "$DIR/.venv/bin/python" "$(command -v python3 || true)"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            PYTHON_BIN="$cand"
            break
        fi
    done
fi

cd "$DIR"
nohup "$PYTHON_BIN" -u "$DIR/app.py" \
    --host 0.0.0.0 --port "${PORT:-8000}" \
    --direction "${DIRECTION:-mv_xgboost}" \
    --pose "${POSE:-full}" \
    --fps "${FPS:-12}" \
    --buzzer-pin "${BUZZER_PIN:-17}" \
    > "$DIR/server.log" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
sleep 4
echo "Started PID: $(cat "$PID_FILE")"
cat "$DIR/server.log"
