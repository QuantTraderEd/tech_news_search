#!/usr/bin/env bash
# 운영 Cloud Logging 로그(최근 N일)에서 검색어와 AI 질문만 뽑아 정리본(md)을 data/usage_digest/ 에 저장한다.
# 운영은 `gcloud logging read` 로 읽기만 하고, 원본 로그는 파일로 남기지 않는다.
# 사용법: scripts/usage_digest.sh [--days N] [--no-save] [--no-db] [--db PATH] [--output-dir DIR]
# 사전 준비: gcloud auth login (로그 보기 권한). 대상은 GCP_PROJECT, CLOUD_RUN_SERVICE 로 바꿀 수 있다.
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
exec "${PYTHON_BIN}" -m app.cli.usage_digest_cli "$@"
