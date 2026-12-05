#!/usr/bin/env bash
# 텔레그램 채널 이관 아카이브 일자 보정 도구 (scan / build-overrides / reindex)
# 사용법: scripts/telegram_archive.sh <scan|build-overrides|reindex> --channel <채널> [옵션...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BACKEND_DIR="${PROJECT_ROOT}/backend"

if [ -x "${PROJECT_ROOT}/.venv/bin/python" ]; then
    PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

cd "${BACKEND_DIR}"
exec "${PYTHON_BIN}" -m app.ingestion.telegram_archive_cli "$@"
