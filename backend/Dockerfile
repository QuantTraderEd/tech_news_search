# syntax=docker/dockerfile:1
#
# tech_news_search 백엔드 API 컨테이너 이미지 (로컬 Docker Compose · GCP Cloud Run 공용)
#
# - 빌드 컨텍스트: backend/  (예: docker build -t tech-news-search-api backend)
# - PROJECT_ROOT 정합성: app/config.py 의 PROJECT_ROOT = Path(__file__).resolve().parents[2] 이므로
#   /app/backend/app/config.py -> PROJECT_ROOT=/app, 기본 로컬 DB=/app/data/news_search.db 가 된다.
# - STORAGE_MODE=local              : /app/data/news_search.db (docker-compose 의 ./data 볼륨)
#   STORAGE_MODE=cloud_run_snapshot : 기동 시 GCS 압축 스냅샷 -> /tmp/news_search.db 복원
# - Cloud Run 이 주입하는 동적 PORT 환경변수를 수용한다 (미지정 시 8080).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/app

WORKDIR /app/backend

# 의존성 레이어를 소스보다 먼저 설치해 코드 변경 시 재빌드 캐시를 재사용한다.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# 비루트 실행 사용자(app, UID/GID 10001) 및 기본 로컬 DB 디렉토리(/app/data) 사전 생성.
# (COPY --chmod 는 BuildKit 전용이므로 레거시 빌더 호환을 위해 RUN chmod 사용)
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home \
        --shell /usr/sbin/nologin app \
    && mkdir -p /app/data \
    && chown app:app /app/data \
    && chmod 0755 /usr/local/bin/docker-entrypoint.sh

EXPOSE 8080

# 추가 패키지 없이 표준 라이브러리(urllib.request)로 헬스 엔드포인트를 확인한다.
# (Cloud Run 은 Docker HEALTHCHECK 를 사용하지 않으며 로컬 Docker / Compose 에서만 동작)
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/v1/health' % (os.environ.get('PORT') or '8080'), timeout=4).read()" || exit 1

# 엔트리포인트는 root 로 시작해 DB 디렉토리 소유자(바인드 마운트 시 호스트 사용자, 그 외 app)로
# 권한을 낮춘 뒤 CMD 를 exec 한다. SQLite(-wal/-shm) 파일이 root 소유로 남는 문제를 방지한다.
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]

# 단일 워커 고정: SQLite 단일 파일 + 프로세스 내 동기화 락(asyncio.Lock) 구조이므로 다중 워커 금지.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
