#!/bin/sh
# tech_news_search 백엔드 컨테이너 엔트리포인트.
#
# root 로 시작된 경우 SQLite DB 디렉토리의 소유자 계정으로 권한을 낮춘 뒤 CMD 를 실행한다.
#   - docker-compose 의 ./data 바인드 마운트 : 호스트 사용자 UID/GID 로 실행
#     -> news_search.db / -wal / -shm 파일이 root 소유로 남아 호스트의 run_api.sh 가
#        "readonly database" 오류를 내는 문제를 방지한다.
#   - 이미지 기본 /app/data 또는 Cloud Run /tmp(1777) : 비루트 app 사용자(10001)로 실행
#   - root 소유의 일반 디렉토리(호스트에 없던 ./data 를 Docker 가 생성한 경우 등) : root 유지
# 이미 비루트(docker run --user, compose user:)로 실행 중이면 그대로 CMD 를 실행한다.
set -eu

APP_UID=10001
APP_GID=10001

if [ "$(id -u)" = "0" ]; then
    mode="$(printf '%s' "${STORAGE_MODE:-local}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
    db_path="${DB_PATH:-}"
    if [ -z "${db_path}" ]; then
        if [ "${mode}" = "cloud_run_snapshot" ]; then
            db_path="/tmp/news_search.db"
        else
            db_path="/app/data/news_search.db"
        fi
    fi
    db_dir="$(dirname "${db_path}")"
    mkdir -p "${db_dir}"

    target_uid="$(stat -c '%u' "${db_dir}")"
    target_gid="$(stat -c '%g' "${db_dir}")"
    if [ "${target_uid}" = "0" ] && [ "$(stat -c '%a' "${db_dir}")" = "1777" ]; then
        # 공유 임시 디렉토리(/tmp): 비루트 app 사용자로 실행
        target_uid="${APP_UID}"
        target_gid="${APP_GID}"
    fi

    if [ "${target_uid}" != "0" ]; then
        exec setpriv --reuid="${target_uid}" --regid="${target_gid}" --clear-groups -- "$@"
    fi
fi

exec "$@"
