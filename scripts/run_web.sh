#!/usr/bin/env bash
# Frontend Vite dev server (React SPA) — default http://0.0.0.0:5173
#
# Env:
#   WEB_HOST                 bind address (default 0.0.0.0)
#   WEB_PORT                 port (default 5173)
#   VITE_API_PROXY_TARGET    backend origin for the /api dev proxy (default http://127.0.0.1:${API_PORT:-8080})
#   VITE_API_BASE_URL        absolute API origin baked into the client (default: relative /api/v1 via proxy)
# Extra arguments are passed through to `vite`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRONTEND_DIR="${PROJECT_ROOT}/frontend"

# Non-login shells (cron, systemd, IDE tasks) may not have nvm's node on PATH.
if ! command -v npm >/dev/null 2>&1 && [ -s "${NVM_DIR:-${HOME}/.nvm}/nvm.sh" ]; then
    # shellcheck disable=SC1091
    . "${NVM_DIR:-${HOME}/.nvm}/nvm.sh" >/dev/null
fi
if ! command -v npm >/dev/null 2>&1; then
    echo "[run_web] npm not found. Install Node.js >= 22.12 (e.g. via nvm) first." >&2
    exit 1
fi

HOST="${WEB_HOST:-0.0.0.0}"
PORT="${WEB_PORT:-5173}"
export WEB_HOST="${HOST}" WEB_PORT="${PORT}"

cd "${FRONTEND_DIR}"

if [ ! -x node_modules/.bin/vite ]; then
    echo "[run_web] Installing frontend dependencies..."
    if [ -f package-lock.json ]; then
        npm ci --no-audit --no-fund
    else
        npm install --no-audit --no-fund
    fi
fi

echo "[run_web] Vite dev server → http://${HOST}:${PORT}  (/api → ${VITE_API_PROXY_TARGET:-http://127.0.0.1:${API_PORT:-8080}})"
# exec the vite binary directly (not npx) so signals reach the server process itself.
exec ./node_modules/.bin/vite --host "${HOST}" --port "${PORT}" --strictPort "$@"
