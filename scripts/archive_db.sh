#!/usr/bin/env bash
# 검색 DB 의 게시 월 단위 보관 파일(글 + 임베딩 + 청크)을 만들고, GCS 에 새 객체로 올리고, 목록·검증·로컬 복원을 한다.
# 객체: gs://$GCS_BUCKET_NAME/$GCS_ARCHIVE_PREFIX/YYYY-MM/part-<운영 스냅샷 generation>.sqlite.zst (I5-5)
# 사용법: scripts/archive_db.sh {export|upload|list|verify|restore} [옵션...]   (명령별 도움말: <명령> --help)
#   예) scripts/archive_db.sh upload --closed -n        # 미리보기 (GCS 쓰기 없음)
#       scripts/archive_db.sh restore --months 2026-09 --db data/archive_view.db -n
# 사전 준비: gcloud auth application-default login (upload·list·verify·restore --months 는 GCS 권한 필요)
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
exec "${PYTHON_BIN}" -m app.db.archive_cli "$@"
