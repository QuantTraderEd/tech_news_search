#!/usr/bin/env bash
# Start the backend API (:8080, scripts/run_api.sh) and the frontend Vite dev server
# (:5173, scripts/run_web.sh) together. Ctrl+C (SIGINT), SIGTERM, or either process exiting
# stops both and cleans up child processes.
#
# Env: API_HOST / API_PORT / API_RELOAD (backend), WEB_HOST / WEB_PORT (frontend),
#      VITE_API_PROXY_TARGET (defaults to http://127.0.0.1:${API_PORT}).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export API_PORT="${API_PORT:-${PORT:-8080}}"
export WEB_PORT="${WEB_PORT:-5173}"
export VITE_API_PROXY_TARGET="${VITE_API_PROXY_TARGET:-http://127.0.0.1:${API_PORT}}"

PIDS=()
CLEANED_UP=0

terminate_tree() {
    # Signal a process and its descendants (e.g. npm install, uvicorn --reload workers).
    local sig="$1" pid="$2" child
    if command -v pgrep >/dev/null 2>&1; then
        for child in $(pgrep -P "${pid}" 2>/dev/null); do
            terminate_tree "${sig}" "${child}"
        done
    fi
    kill "-${sig}" "${pid}" 2>/dev/null || true
}

cleanup() {
    [ "${CLEANED_UP}" -eq 1 ] && return
    CLEANED_UP=1
    trap - INT TERM EXIT
    echo
    echo "[run_dev] Stopping backend and frontend..."
    local pid alive
    for pid in "${PIDS[@]}"; do
        terminate_tree TERM "${pid}"
    done
    # Give processes up to ~8s to exit gracefully, then force-kill.
    for _ in $(seq 1 80); do
        alive=0
        for pid in "${PIDS[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then alive=1; fi
        done
        [ "${alive}" -eq 0 ] && break
        sleep 0.1
    done
    for pid in "${PIDS[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            echo "[run_dev] Force-killing PID ${pid}"
            terminate_tree KILL "${pid}"
        fi
    done
    wait 2>/dev/null || true
    echo "[run_dev] Stopped."
}

trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap 'cleanup' EXIT

echo "[run_dev] Backend  API → http://${API_HOST:-0.0.0.0}:${API_PORT}  (docs: /docs)"
"${SCRIPT_DIR}/run_api.sh" </dev/null &
PIDS+=("$!")

echo "[run_dev] Frontend Web → http://${WEB_HOST:-0.0.0.0}:${WEB_PORT}  (/api proxy → ${VITE_API_PROXY_TARGET})"
"${SCRIPT_DIR}/run_web.sh" </dev/null &
PIDS+=("$!")

# Block until either process exits (or a trapped signal interrupts the wait).
wait -n
status=$?
echo "[run_dev] A dev server exited (status ${status}); shutting down the other."
exit "${status}"
