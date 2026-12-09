#!/usr/bin/env bash
# =====================================================================================================
# sync_local_db.sh — 로컬 SQLite 검색 DB 증분 동기화 (python -m app.ingestion 래퍼)
# =====================================================================================================
#
# 무엇을 하나
#   이 컴퓨터에서 백엔드 동기화 코드를 직접 실행해, 수집 프로젝트가 만든 뉴스·X(트위터)·텔레그램 JSON 파일을
#   로컬 SQLite 검색 DB 에 증분 적재(정제 → Upsert → FTS5 색인)한다. --embed 를 주면 RAG 용 임베딩도 만든다.
#   모든 인자는 그대로 python -m app.ingestion (backend/app/ingestion/sync_service.py 의 CLI)에 전달된다.
#
# 다른 스크립트와의 차이
#   - scripts/sync_local_db.sh (이 파일) : 이 컴퓨터에서 실행, 로컬 DB 를 바꾼다.
#   - scripts/sync_prod.sh               : 운영 Cloud Run 의 POST /api/v1/sync 를 호출, 운영 DB 와 GCS 스냅샷을 바꾼다.
#   - scripts/pull_prod_db.sh            : 운영 GCS 스냅샷을 내려받아 로컬 DB 를 통째로 교체한다
#                                          (임베딩·장문 청크까지 운영과 같은 상태가 되며 API 호출이 없다).
#
# 대상 DB
#   - DB_PATH 환경변수가 있으면 그 파일, 없으면 <프로젝트>/data/news_search.db (STORAGE_MODE=local, 기본).
#   - 프로젝트 루트와 backend/ 의 .env 를 자동으로 읽는다. 셸에서 export 한 값이 .env 보다 우선한다.
#
# 데이터 원천 (--source)
#   - local (기본) : MCP_LOCAL_DATA_DIR      (기본 ~/tech_news_summary_mcp/data, 뉴스·X)
#                    TELEGRAM_LOCAL_DATA_DIR (기본 ~/tech_news_telegram/data, 텔레그램)
#   - gcs          : gs://$GCS_BUCKET_NAME/$GCS_NEWS_DATA_PREFIX/{YYYYMMDD}/*.json
#                    (운영과 같은 원본. gcloud auth application-default login 필요. 쓰는 곳은 여전히 로컬 DB)
#
# 증분 원리
#   파일마다 file_key 와 지문을 계산해 synced_files 테이블과 비교하고, 처음 보는 파일이나 지문이 바뀐 파일만
#   다시 읽는다. 같은 문서는 정규화된 canonical_url 기준으로 병합된다. --force 는 지문이 같아도 다시 적재한다.
#
# 옵션 (전체 목록: scripts/sync_local_db.sh -h)
#   --source local|gcs                 데이터 원천 (기본 local)
#   --scope all|news,twitter,telegram  적재 범위 (기본 all, 쉼표로 조합)
#   --date-from / --date-to YYYYMMDD   대상 일자 범위 (YYYY-MM-DD 도 가능)
#   --force                            지문이 같아도 다시 적재 (정제 규칙을 바꾼 뒤 재처리할 때)
#   -n, --dry-run                      미리보기만: 파일 메타데이터만 스캔해 처리 예정 규모를 출력한다.
#                                      파일 다운로드·DB 쓰기·임베딩·스냅샷 작업이 없고, DB 파일이 없어도 만들지 않는다.
#   --embed                            동기화 뒤 임베딩되지 않았거나 본문이 바뀐 문서의 Gemini 768차원 임베딩 생성 (유료)
#   --max-embed N                      이번 실행에서 임베딩할 최대 문서 수 (남은 건은 다음 --embed 실행에서 이어서 처리)
#   --embed-batch-size N               Gemini API 1회 호출당 문서 수 (기본 50, 배치마다 즉시 커밋)
#   --no-snapshot                      STORAGE_MODE=cloud_run_snapshot 일 때도 GCS 스냅샷 업로드를 하지 않는다
#
# 임베딩과 비용 (--embed 를 줄 때만 Gemini API 를 호출한다)
#   - API 키: GEMINI_API_KEY, 없으면 ~/tech_news_summary_mcp/config.json 의 키를 자동으로 쓴다.
#     실수로 호출하지 않으려면 GEMINI_FALLBACK_CONFIG_PATH= (빈 값)으로 이 자동 사용을 끈다.
#   - 장문 청크(content_chunks, I1-1 2단계): RAG_CHUNK_EMBED_ON_SYNC=true 를 함께 주면 문서 임베딩이 끝난 뒤
#     본문 2,000자 초과 문서의 청크도 임베딩한다 (청크 수 상한도 --max-embed). 기본은 만들지 않는다.
#
# 주의: STORAGE_MODE=cloud_run_snapshot 으로 실행하면 운영 서버처럼 동작한다
#   대상 DB 가 /tmp/news_search.db 로 바뀌고, 시작 전에 더 최신 GCS 스냅샷이 있으면 내려받으며,
#   끝나면 바뀐 DB 를 GCS 운영 스냅샷으로 업로드한다. 로컬 작업에서는 이 모드를 쓰지 않는다
#   (꼭 써야 하면 --no-snapshot 으로 업로드를 막는다).
#
# 출력과 종료 코드
#   결과는 JSON 요약(scanned_files, skipped_files, processed_files, inserted_count, updated_count,
#   embedded_count, 드라이런이면 pending_files·pending_embeds 등)으로 표준 출력에 찍힌다.
#   0 성공 · 1 동기화 오류가 1건 이상 · 2 인자 오류 · 3 GCS 스냅샷 충돌(cloud_run_snapshot 모드, 다시 실행)
#
# 예
#   scripts/sync_local_db.sh                                              # 로컬 수집 폴더 전체 증분 색인
#   scripts/sync_local_db.sh --embed                                      # 색인 + 임베딩 (Gemini API 호출)
#   scripts/sync_local_db.sh --source gcs --scope telegram --date-from 20261201 --dry-run   # 처리 예정 규모만 확인
#   scripts/sync_local_db.sh --source gcs --scope telegram --date-from 20261201 --embed --max-embed 2000
#   GEMINI_FALLBACK_CONFIG_PATH= scripts/sync_local_db.sh --source gcs    # API 호출 가능성을 원천 차단하고 색인만
# =====================================================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BACKEND_DIR="${PROJECT_ROOT}/backend"

# 프로젝트 가상환경(.venv)이 있으면 그 Python 을, 없으면 PATH 의 python3 를 쓴다.
if [ -x "${PROJECT_ROOT}/.venv/bin/python" ]; then
    PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

# app 패키지를 import 할 수 있도록 backend/ 에서 실행한다 (모든 인자를 그대로 전달).
cd "${BACKEND_DIR}"
exec "${PYTHON_BIN}" -m app.ingestion "$@"
