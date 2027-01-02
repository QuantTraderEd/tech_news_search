#!/usr/bin/env bash
# 일간 트렌드 브리핑을 날짜마다 md · html 파일로 data/briefing/ 에 저장한다. 글에 저장된 요약이 있으면 함께 넣는다.
# 로컬 DB(data/news_search.db)를 읽기만 하고 Gemini 는 호출하지 않는다.
# 사용법: scripts/briefing_export.sh [--date D | --from A --to B] [--format md,html] [--output-dir DIR] [--db PATH]
# 사전 준비: 로컬 DB. 최신 날짜가 필요하면 먼저 scripts/pull_prod_db.sh 를 실행한다.
set -euo pipefail

CALLER_DIR="${PWD}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BACKEND_DIR="${PROJECT_ROOT}/backend"

if [ -x "${PROJECT_ROOT}/.venv/bin/python" ]; then
    PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

# 연계 프로젝트의 Gemini 키를 읽지 않는다 (이 도구는 키가 필요 없다).
export GEMINI_FALLBACK_CONFIG_PATH=
cd "${BACKEND_DIR}"
exec "${PYTHON_BIN}" -m app.cli.briefing_export_cli --base-dir "${CALLER_DIR}" "$@"
