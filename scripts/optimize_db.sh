#!/usr/bin/env bash
# 로컬 SQLite DB(data/news_search.db)를 목표 page_size(기본: SQLITE_PAGE_SIZE)로 재작성해
# content_embeddings 페이지 단편화 슬랙을 해소한다 (I2-2, 스키마 불변).
#   - VACUUM INTO 스테이징본을 만들어 quick_check·양쪽 FTS5 integrity-check·행 수·스키마를 검증한 뒤에만
#     원본에 반영한다(롤백 저널 보호, 실패 시 원본 그대로). <DB>.snapshot.json 의 generation 계보는 보존된다.
#   - 이미 목표 page_size 이고 단편화가 미미하면 건너뛴다(--force 로 강제 재작성).
#   - API 서버·동기화가 DB 를 열고 있으면 종료 코드 3 으로 중단하므로 먼저 중지할 것 (scripts/stop_dev.sh).
# 사용법: scripts/optimize_db.sh [--dry-run] [--force] [--page-size N] [--no-fts-optimize] [--db PATH] [-v]
# 종료 코드: 0 성공/건너뜀/드라이런, 1 오류, 2 잘못된 인자·설정, 3 DB 사용 중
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
exec "${PYTHON_BIN}" -m app.db.optimize_cli "$@"
