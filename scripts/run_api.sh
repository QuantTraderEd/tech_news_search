#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BACKEND_DIR="${PROJECT_ROOT}/backend"

if [ -x "${PROJECT_ROOT}/.venv/bin/uvicorn" ]; then
    UVICORN_BIN="${PROJECT_ROOT}/.venv/bin/uvicorn"
else
    UVICORN_BIN="$(command -v uvicorn)"
fi

HOST="${API_HOST:-0.0.0.0}"
PORT="${API_PORT:-${PORT:-8080}}"

RELOAD_FLAG=()
if [ "${API_RELOAD:-0}" = "1" ]; then
    RELOAD_FLAG=(--reload)
fi

cd "${BACKEND_DIR}"
exec "${UVICORN_BIN}" app.main:app --host "${HOST}" --port "${PORT}" "${RELOAD_FLAG[@]}" "$@"
