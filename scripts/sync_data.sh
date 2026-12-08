#!/usr/bin/env bash
# 로컬/GCS 증분 동기화 CLI (python -m app.ingestion) 래퍼. 모든 인자를 그대로 전달한다.
#   scripts/sync_data.sh --source gcs --scope telegram --date-from 20261201
#   scripts/sync_data.sh --source gcs --date-from 20261201 --dry-run   # 처리 예정 규모만 확인 (DB 변경 없음)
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
exec "${PYTHON_BIN}" -m app.ingestion "$@"
