#!/usr/bin/env bash
# Stop the development servers started by scripts/run_dev.sh (and any standalone
# scripts/run_api.sh or scripts/run_web.sh processes for this repository).
#
# Env: STOP_TIMEOUT_SEC (graceful shutdown wait before SIGKILL, default 10).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
BACKEND_DIR="${PROJECT_ROOT}/backend"
FRONTEND_DIR="${PROJECT_ROOT}/frontend"
TIMEOUT_SEC="${STOP_TIMEOUT_SEC:-10}"

read_cmdline() {
    local pid="$1"
    [ -r "/proc/${pid}/cmdline" ] || return 1
    tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null
}

read_cwd() {
    local pid="$1"
    readlink -f "/proc/${pid}/cwd" 2>/dev/null
}

is_this_repo_dir() {
    local dir="$1"
    [ -n "${dir}" ] && { [ "${dir}" = "${PROJECT_ROOT}" ] || [[ "${dir}" == "${PROJECT_ROOT}/"* ]]; }
}

terminate_tree() {
    local sig="$1" pid="$2" child
    if command -v pgrep >/dev/null 2>&1; then
        for child in $(pgrep -P "${pid}" 2>/dev/null); do
            terminate_tree "${sig}" "${child}"
        done
    fi
    kill "-${sig}" "${pid}" 2>/dev/null || true
}

wait_for_pids() {
    local timeout_sec="$1"
    shift
    local pids=("$@")
    [ "${#pids[@]}" -eq 0 ] && return 0

    local max_checks=$((timeout_sec * 10))
    local i alive pid
    for ((i = 0; i < max_checks; i++)); do
        alive=0
        for pid in "${pids[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                alive=1
                break
            fi
        done
        [ "${alive}" -eq 0 ] && return 0
        sleep 0.1
    done
    return 1
}

find_dev_wrappers() {
    local target="$1"
    local entry pid cmd cwd
    for entry in /proc/[0-9]*; do
        pid="${entry#/proc/}"
        [ "${pid}" = "$$" ] || [ "${pid}" = "${PPID:-0}" ] && continue
        cmd="$(read_cmdline "${pid}")" || continue
        case " ${cmd} " in
            *"${SCRIPT_DIR}/${target}"* | *"scripts/${target}"* | *"/${target} "*)
                cwd="$(read_cwd "${pid}" || true)"
                if [[ "${cmd}" == *"${PROJECT_ROOT}/"* ]] || is_this_repo_dir "${cwd}"; then
                    echo "${pid}"
                fi
                ;;
        esac
    done
}

find_server_pids() {
    local entry pid cmd cwd
    for entry in /proc/[0-9]*; do
        pid="${entry#/proc/}"
        [ "${pid}" = "$$" ] || [ "${pid}" = "${PPID:-0}" ] && continue
        cmd="$(read_cmdline "${pid}")" || continue
        cwd="$(read_cwd "${pid}" || true)"

        # Backend uvicorn (started via run_api.sh / run_dev.sh)
        if [[ "${cmd}" == *"app.main:app"* ]] && [[ "${cmd}" == *"uvicorn"* ]]; then
            if [ "${cwd}" = "${BACKEND_DIR}" ] || [[ "${cmd}" == *"${PROJECT_ROOT}/"* ]]; then
                echo "${pid}"
                continue
            fi
        fi

        # Frontend vite dev server (started via run_web.sh / run_dev.sh)
        if [[ "${cmd}" == *"node_modules/.bin/vite"* ]] || [[ "${cmd}" == *"vite/bin/vite.js"* ]]; then
            if [ "${cwd}" = "${FRONTEND_DIR}" ] || [[ "${cmd}" == *"${FRONTEND_DIR}/"* ]]; then
                echo "${pid}"
                continue
            fi
        fi
    done
}

stopped_any=0

# 1) Prefer signalling run_dev.sh first so its own trap terminates both servers cleanly.
mapfile -t RUN_DEV_PIDS < <(find_dev_wrappers "run_dev.sh")
if [ "${#RUN_DEV_PIDS[@]}" -gt 0 ]; then
    stopped_any=1
    echo "[stop_dev] Stopping run_dev.sh (PID: ${RUN_DEV_PIDS[*]})..."
    for pid in "${RUN_DEV_PIDS[@]}"; do
        kill -TERM "${pid}" 2>/dev/null || true
    done
    if ! wait_for_pids "${TIMEOUT_SEC}" "${RUN_DEV_PIDS[@]}"; then
        echo "[stop_dev] Timed out after ${TIMEOUT_SEC}s; force-killing run_dev.sh tree..."
        for pid in "${RUN_DEV_PIDS[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                terminate_tree KILL "${pid}"
            fi
        done
    fi
fi

# 2) Clean up any standalone run_api.sh / run_web.sh or leftover uvicorn / vite processes.
mapfile -t LEFTOVER_PIDS < <(
    {
        find_dev_wrappers "run_api.sh"
        find_dev_wrappers "run_web.sh"
        find_server_pids
    } | sort -u
)

if [ "${#LEFTOVER_PIDS[@]}" -gt 0 ]; then
    stopped_any=1
    echo "[stop_dev] Stopping remaining backend/frontend processes (PID: ${LEFTOVER_PIDS[*]})..."
    for pid in "${LEFTOVER_PIDS[@]}"; do
        terminate_tree TERM "${pid}"
    done
    if ! wait_for_pids "${TIMEOUT_SEC}" "${LEFTOVER_PIDS[@]}"; then
        echo "[stop_dev] Force-killing stubborn processes..."
        for pid in "${LEFTOVER_PIDS[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                terminate_tree KILL "${pid}"
            fi
        done
    fi
fi

if [ "${stopped_any}" -eq 0 ]; then
    echo "[stop_dev] No running dev servers found for ${PROJECT_ROOT}."
else
    echo "[stop_dev] Stopped."
fi
