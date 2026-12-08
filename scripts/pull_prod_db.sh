#!/usr/bin/env bash
# 운영 GCS DB 스냅샷(검색 색인 + 임베딩)을 받아 로컬 SQLite DB(data/news_search.db)를 교체한다.
# 교체 전 기존 DB 는 data/backups/ 에 보관하고, 운영 스냅샷이 바뀌지 않았으면 다운로드를 건너뛴다.
# 사용법: scripts/pull_prod_db.sh [--dry-run] [-y] [--force] [--output PATH] [--no-backup] [--keep-backups N]
# 사전 준비: gcloud auth application-default login (GCS 읽기 권한)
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
exec "${PYTHON_BIN}" -m app.db.pull_snapshot_cli "$@"
