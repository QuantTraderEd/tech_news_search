# Tech News · X · Telegram 통합 검색 & 하이브리드 RAG

국내 테크 뉴스, 글로벌 반도체·AI 인플루언서의 X(트위터) 게시글, 텔레그램 리서치 채널 분석 글을 **하나의 SQLite 검색 DB로 통합 색인**하고, 키워드 검색과 **근거 기반 AI 분석 질의(하이브리드 RAG)** 를 제공하는 개인용 웹 애플리케이션입니다.

- 백엔드: `backend/` — Python 3.14 · FastAPI REST/SSE API (`:8080`)
- 프론트엔드: `frontend/` — React 18 · TypeScript · Vite · Tailwind CSS SPA (`:5173`)
- 배포: Firebase Hosting(정적 SPA) + Cloud Run 서울 리전(`min=0, max=1`) + GCS 압축 DB 스냅샷 — GitHub `main` push 시 Cloud Build 트리거가 백엔드·프론트엔드를 각각 자동 배포

> 상세 설계는 [`doc/plans/DEV_PLAN_NEWS_SEARCH_WEB_20261204.md`](doc/plans/DEV_PLAN_NEWS_SEARCH_WEB_20261204.md)를 참고하세요.

---

## 목차

1. [프로젝트 개요 및 핵심 특징](#1-프로젝트-개요-및-핵심-특징)
2. [아키텍처 및 디렉토리 구조](#2-아키텍처-및-디렉토리-구조)
3. [빠른 시작 (로컬 개발)](#3-빠른-시작-로컬-개발)
4. [데이터 동기화 및 수동 텔레그램 업로드 연동](#4-데이터-동기화-및-수동-텔레그램-업로드-연동)
5. [REST API 요약](#5-rest-api-요약)
6. [Docker Compose 실행](#6-docker-compose-실행)

> GCP 배포(Cloud Build 트리거 · Cloud Run · Firebase Hosting)와 테스트·빌드 검증 절차는 개발 계획서 [11장 · 12장](doc/plans/DEV_PLAN_NEWS_SEARCH_WEB_20261204.md)에 있습니다.

---

## 1. 프로젝트 개요 및 핵심 특징

기존 수집 프로젝트를 **수정하지 않고** 그 결과물(JSON)을 읽어 통합 색인합니다.

| 원천 | 수집 프로젝트 | 대상 |
| --- | --- | --- |
| 뉴스 | `~/tech_news_summary_mcp` (자동 배치) | ZDNet Korea · 디일렉 · 전자신문 **3개 매체**, 10개 섹션 원문 + AI 3줄 요약 |
| X(트위터) | `~/tech_news_summary_mcp` (자동 배치) | 반도체·AI 애널리스트/인플루언서 **28개 계정**(1차 16 + 2차 12) 원문 + 한국어 번역·요약 |
| 텔레그램 | `~/tech_news_telegram` (수동·비정기 실행) | 테크·반도체·해외증시 리서치 **16개 채널** 메시지 전문 + 조회수·공유수 + 700자 이상 긴 글의 AI 3줄 요약(수집기가 만든 `summary`) |

**핵심 특징**

- **2계층 출처 구분** — 1차 유형(`news` / `twitter` / `telegram`) + 2차 세부 출처(매체 3종 / `@handle` / `@채널`). 핸들·채널명은 소문자로 정규화해 중복을 막고, 화면에는 원래 대소문자와 한글 채널 표시명을 보여 줍니다.
- **이중 FTS5 한/영 검색** — 3글자 이상은 `trigram`(한국어 교착어·부분 문자열), 1~2글자(`AI`, `SK`, `삼성`)는 `unicode61` 단어 접두사 인덱스로 정확하게 찾습니다. `엔비디아 ↔ NVIDIA` 같은 한/영 동의어 확장은 기본으로 켜져 있습니다.
- **하이브리드 RAG** — `gemini-embedding-001` 768차원 벡터를 L2 정규화 `float16`(건당 1.5KB)으로 SQLite에 저장하고, 코사인 유사도 상위 후보와 FTS5 BM25 상위 후보를 **RRF(Reciprocal Rank Fusion)** 로 결합합니다. 답변은 **SSE로 실시간 스트리밍**되며, LLM에는 `[1]~[K]` 번호만 넘기고 **원문 URL·제목·발췌문은 백엔드가 DB 레코드에서 직접 매핑**해 가짜 링크가 섞이지 않습니다.
- **파일 지문 기반 증분 동기화** — `synced_files` 테이블에 파일별 지문(로컬 `mtime:<ns>:<size>`, GCS `md5:`/`etag:`)을 기록합니다. 이미 동기화한 **과거 일자 폴더에 수동으로 추가·재수집된 텔레그램 파일도 누락 없이 감지**합니다.
- **환경변수 하나로 실행 모드 전환** — `STORAGE_MODE=local`(디스크 DB) ↔ `cloud_run_snapshot`(GCS 압축 스냅샷 → `/tmp` 복원).

---

## 2. 아키텍처 및 디렉토리 구조

```mermaid
flowchart LR
    subgraph Collectors["기존 수집 프로젝트"]
        MCP["tech_news_summary_mcp/data<br/>(뉴스 + X)"]
        TELE["tech_news_telegram/data/{YYYYMMDD}<br/>(텔레그램 · 수동)"]
        GCS["gs://gcs-private-pjt-data<br/>news_data/{YYYYMMDD}/*.json"]
    end
    SNAP[("GCS 스냅샷<br/>search_db/news_search.db.zst")]
    GEM["Gemini API<br/>(embedding-001 + Flash)"]

    subgraph BE["backend/ — FastAPI :8080 (로컬) / Cloud Run (배포)"]
        SYNC["증분 동기화 · 정제 · 배치 임베딩"]
        DB[("SQLite<br/>contents + FTS5(trigram·unicode61)<br/>+ content_embeddings(float16)")]
        API["REST + SSE API (api/v1)"]
    end
    subgraph FE["frontend/ — React SPA :5173 (로컬) / Firebase Hosting (배포)"]
        SPA["검색 · AI 분석 질의 · 동기화 UI"]
    end

    MCP --> SYNC
    TELE --> SYNC
    GCS --> SYNC
    SYNC --> DB
    SYNC <--> GEM
    API <--> GEM
    SNAP <-->|"기동 시 다운로드 / 동기화 후 업로드"| DB
    DB <--> API
    API <-->|"api/** 중계 (Vite 프록시 · nginx · Firebase 리라이트)"| SPA
```

| 실행 환경 | 프론트엔드 → 백엔드 연결 방식 |
| --- | --- |
| 로컬 개발 (`run_dev.sh`) | Vite 개발 서버 `:5173`의 `/api` 프록시 → `http://127.0.0.1:8080` |
| Docker Compose | nginx 컨테이너(`frontend/nginx.conf`)의 `/api/` 프록시 → `http://backend:8080` (SSE 버퍼링 해제) |
| Firebase Hosting | `firebase.json` 리라이트 `/api/**` → Cloud Run `tech-news-search-api` (같은 도메인이라 CORS 불필요) |
| 별도 도메인 | 빌드 시 `VITE_API_BASE_URL=https://api.example.com`, 백엔드 `CORS_ORIGINS=https://web.example.com` |

```text
tech_news_search/
├── backend/                      # 독립 백엔드 (Python FastAPI)
│   ├── app/
│   │   ├── config.py             # 환경변수 설정, 매체·X 계정·텔레그램 채널 표시명 매핑
│   │   ├── main.py               # FastAPI 앱 (CORS, 기동 시 DB 초기화/스냅샷 복원)
│   │   ├── api/                  # routes.py (/api/v1/*), schemas.py (Pydantic v2)
│   │   ├── cli/                  # usage_digest_cli.py (운영 검색어·AI 질문 정리), briefing_export_cli.py (일간 브리핑 파일 저장). 손으로 실행하고 앱은 쓰지 않음
│   │   ├── db/                   # connection.py, schema.sql, snapshot.py (GCS 스냅샷)
│   │   ├── ingestion/            # normalizer, local_loader, gcs_loader, sync_service (+ CLI),
│   │   │                         # telegram_archive(+_cli, _overrides/) 채널 이관 아카이브 일자 보정
│   │   ├── search/               # repository.py (이중 FTS5·패싯·통계), synonyms.py
│   │   └── rag/                  # embedder.py, retriever.py (RRF), service.py (인용·URL 매핑·SSE)
│   ├── tests/                    # pytest (정제·동기화·스냅샷·검색·RAG·API·배포 설정)
│   ├── requirements.txt
│   ├── Dockerfile                # python:3.14-slim, WORKDIR /app/backend → PROJECT_ROOT=/app
│   ├── docker-entrypoint.sh      # DB 디렉토리 소유자 권한으로 실행 (root 소유 파일 방지)
│   ├── .dockerignore / .gcloudignore
│   └── cloudbuild.yml            # Cloud Build(트리거: main push) → Artifact Registry → Cloud Run(asia-northeast3)
├── frontend/                     # 독립 프론트엔드 (React + TypeScript + Vite + Tailwind)
│   ├── src/                      # components/, hooks/, api/, utils/, types/
│   ├── vite.config.ts            # 개발 서버 :5173 + /api 프록시, Vitest 설정
│   ├── nginx.conf                # 컨테이너용 SPA 서빙 + /api/ (SSE) 프록시 템플릿
│   ├── Dockerfile                # node:22 빌드 → nginx 런타임
│   └── cloudbuild.yml            # Cloud Build(트리거: main push) → 테스트·빌드 → Firebase Hosting
├── scripts/
│   ├── run_api.sh                # 백엔드 단독 실행 (:8080)
│   ├── run_web.sh                # 프론트엔드 단독 실행 (:5173)
│   ├── run_dev.sh                # 백엔드 + 프론트엔드 동시 실행
│   ├── stop_dev.sh               # 실행 중인 개발 서버 종료
│   ├── sync_local_db.sh          # 로컬 DB 증분 동기화 & 임베딩 CLI (원천: 로컬 폴더 또는 GCS)
│   ├── sync_prod.sh              # 운영(Cloud Run) 일자 구간 GCS 동기화 & 임베딩
│   ├── scheduler_prod.sh         # 운영 예약 동기화(Cloud Scheduler 작업) 만들기·고치기·멈추기·지금 실행 (F4-1)
│   ├── pull_prod_db.sh           # 운영 DB 스냅샷(색인 + 임베딩)을 로컬 DB로 내려받기
│   ├── optimize_db.sh            # 로컬 SQLite DB page_size 전환·단편화 해소 (I2-2)
│   ├── usage_digest.sh           # 운영 로그의 검색어·AI 질문 정리본 → data/usage_digest/ (I5-9)
│   ├── briefing_export.sh        # 과거 날짜의 일간 트렌드 브리핑을 md·html 로 저장 → data/briefing/ (F1-3)
│   └── telegram_archive.sh       # 텔레그램 채널 이관 아카이브 일자 보정 도구 (scan / build-overrides / reindex)
├── data/                         # SQLite DB (news_search.db, .gitignore)
├── doc/                          # 개발 계획서
├── docker-compose.yml            # 로컬 통합 컨테이너 (backend + frontend)
├── firebase.json                 # Firebase Hosting + /api/** → Cloud Run 리라이트, 캐시 헤더
├── .env.example                  # 환경변수 예시
└── README.md
```

---

## 3. 빠른 시작 (로컬 개발)

### 3.1 사전 요구사항

- Python **3.14**, Node.js **22.12 이상**(npm 10+), (선택) Docker 24+ / Docker Compose v2
- (선택) GCS 동기화·배포용 `gcloud` CLI

### 3.2 설치

```bash
cd ~/tech_news_search

# 백엔드 가상환경 (scripts/*.sh 는 프로젝트 루트의 .venv 를 자동으로 사용)
python3.14 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

# 프론트엔드 의존성 (nvm 사용 예시 — run_web.sh 가 최초 실행 시 자동 설치도 수행)
nvm install 22 && nvm use 22
(cd frontend && npm ci)
```

### 3.3 환경변수 설정

```bash
cp .env.example .env
```

| 변수 | 설명 |
| --- | --- |
| `GEMINI_API_KEY` | 임베딩·RAG에 사용. 비워 두면 `~/tech_news_summary_mcp/config.json`의 키를 폴백으로 사용 |
| `STORAGE_MODE` | 로컬은 `local` (기본값) |
| `MCP_LOCAL_DATA_DIR`, `TELEGRAM_LOCAL_DATA_DIR` | 수집 데이터 경로 (기본 `~/tech_news_summary_mcp/data`, `~/tech_news_telegram/data`) |
| `APP_ACCESS_TOKEN`, `SYNC_API_TOKEN` | 선택적 경량 인증 (로컬은 비워 두면 비활성) |

백엔드는 프로젝트 루트 `.env`를 자동으로 읽으며, 이미 셸에서 export 한 값이 우선합니다. 전체 목록과 기본값은 [`.env.example`](.env.example)을 참고하세요.

### 3.4 초기 데이터 동기화

```bash
scripts/sync_local_db.sh                # 로컬 summary_mcp + telegram 전체 색인
scripts/sync_local_db.sh --embed        # 색인 + 하이브리드 RAG용 임베딩 생성 (Gemini API 호출)
```

### 3.5 개발 서버 실행

```bash
scripts/run_dev.sh      # 백엔드 :8080 + 프론트엔드 :5173 동시 실행 (Ctrl+C 로 함께 종료)
scripts/stop_dev.sh     # 백그라운드로 띄운 run_dev.sh 및 서버 프로세스 종료

# 또는 각각 실행
scripts/run_api.sh      # http://localhost:8080  (Swagger: /docs)
scripts/run_web.sh      # http://localhost:5173  (/api → 127.0.0.1:8080 프록시)
```

- 포트 변경: `API_PORT=8081 WEB_PORT=5174 scripts/run_dev.sh` (Vite 프록시 대상도 자동으로 따라감)
- 백엔드 자동 리로드: `API_RELOAD=1 scripts/run_api.sh`
- 원격 서버에서 실행 중이면 SSH 포트포워딩으로 `5173`만 열면 됩니다 (`ssh -L 5173:localhost:5173 <서버>`).

---

## 4. 데이터 동기화 및 수동 텔레그램 업로드 연동

### 4.1 로컬 DB 동기화 CLI (`scripts/sync_local_db.sh` = `python -m app.ingestion`)

이 컴퓨터에서 동기화 코드를 직접 실행해 **로컬 DB**(`DB_PATH`, 기본 `data/news_search.db`)에 적재합니다. 운영 DB를 바꾸려면 4.5의 `scripts/sync_prod.sh`를, 운영 DB를 그대로 받아 오려면 `scripts/pull_prod_db.sh`를 씁니다. 옵션·주의 사항의 자세한 설명은 스크립트 머리 주석에 있습니다.

```bash
scripts/sync_local_db.sh [--source local|gcs] [--scope all|news,twitter,telegram]
                         [--date-from YYYYMMDD] [--date-to YYYYMMDD] [--force] [-n|--dry-run]
                         [--embed] [--max-embed N] [--embed-batch-size 50] [--no-snapshot]
```

| 옵션 | 설명 |
| --- | --- |
| `--source local` (기본) | `MCP_LOCAL_DATA_DIR` + `TELEGRAM_LOCAL_DATA_DIR` 로컬 JSON을 스캔 |
| `--source gcs` | `gs://$GCS_BUCKET_NAME/$GCS_NEWS_DATA_PREFIX/{YYYYMMDD}/*.json` 스캔 (`gcloud auth application-default login` 필요) |
| `--scope` | `all` 또는 쉼표로 구분한 `news`, `twitter`, `telegram` |
| `--date-from` / `--date-to` | 대상 일자 범위 (`YYYYMMDD` 또는 `YYYY-MM-DD`) |
| `--force` | 지문이 같아도 다시 적재 (정제 규칙을 바꾼 뒤 재처리할 때) |
| `-n`, `--dry-run` | 미리보기: 파일 메타데이터만 스캔해 `synced_files` 지문과 비교 (파일 내용 다운로드·DB 쓰기·임베딩·스냅샷 리로드/업로드 없음, DB 파일이 없으면 만들지 않음) |
| `--embed` | 동기화 후 아직 임베딩되지 않았거나 본문이 바뀐 문서만 Gemini 768d 임베딩 생성 |
| `--max-embed N` | 이번 실행에서 임베딩할 최대 건수. 남은 건은 다음 `--embed` 실행에서 이어서 처리 |
| `--embed-batch-size` | Gemini API 1회 호출당 문서 수 (기본 50, 배치마다 즉시 커밋) |
| `--no-snapshot` | `cloud_run_snapshot` 모드에서도 GCS 스냅샷 업로드 생략 |

```bash
# 예) 최근 일주일 GCS 텔레그램만 증분 동기화 후 최대 2,000건 임베딩
scripts/sync_local_db.sh --source gcs --scope telegram --date-from 20261128 --embed --max-embed 2000

# 예) 같은 조건으로 처리 예정 규모만 먼저 확인 (1~3초, DB 변경 없음)
scripts/sync_local_db.sh --source gcs --scope telegram --date-from 20261128 --dry-run
```

드라이런 요약에는 `dry_run: true`와 함께 `pending_files`(처리 예정 = `new_files` 신규 + `changed_files` 지문 변경 + `forced_files` `--force` 재적재), `skipped_files`, `pending_by_source_type`(출처별 예정 파일), `pending_embeds`(현재 DB의 미임베딩 문서 수)가 포함됩니다. 웹 UI `[데이터 동기화]` 모달의 `[미리보기]` 버튼과 `POST /api/v1/sync` `{"dry_run": true}`도 같은 동작입니다.

실행 결과는 JSON 요약(`scanned_files`, `skipped_files`, `processed_files`, `inserted_count`, `updated_count`, `embedded_count` …)으로 출력되며, 오류가 있으면 종료 코드 `1`을 반환합니다.

### 4.2 과거 일자에 수동 업로드된 텔레그램 파일 자동 감지 원리

1. 동기화는 일자 폴더 단위로 건너뛰지 않고, **파일마다** `file_key`(`local:<경로>` 또는 `gcs:news_data/20261020/telegram_bumgore_20261020.json`)와 지문을 계산합니다.
2. `synced_files`에 같은 `file_key`·같은 지문이 있으면 건너뛰고, **처음 보는 파일이거나 지문이 바뀐 파일만** 내려받아 정제·Upsert 합니다.
3. 따라서 뉴스·X가 이미 동기화된 `20261020` 폴더에 며칠 뒤 `tech_news_telegram`을 수동 실행해 `telegram_*_20261020.json`이 추가되거나 덮어써져도, **다음 동기화에서 그 파일만** 자동으로 반영됩니다.
4. 중복 레코드는 정규화된 `canonical_url` 기준으로 병합되며, 빈 텍스트(앨범 서브 이미지 등) 메시지는 색인에서 제외됩니다.
5. 대량 아카이브 파일(예: 단일 파일 7,600건+)도 본문·FTS5 색인은 수 초 안에 끝나고, 임베딩은 `--max-embed`로 나눠 처리할 수 있습니다 (429 응답 시 지수 백오프). 채널 이관으로 과거 글이 한 날짜에 몰린 경우의 게시일 보정은 4.4를 참고하세요.
6. 동기화 마무리에서는 본문 변경이 있을 때 두 FTS5 색인(`contents_fts`, `contents_fts_word`)에 증분 `merge`(`SYNC_FTS_MAINTENANCE_MODE=merge`, 색인당 최대 `SYNC_FTS_MERGE_PAGES=256`페이지)만 실행해 대용량 DB에서도 마무리 시간과 WAL 사용량을 상수 범위로 유지합니다. 필요 시 `SYNC_FTS_MAINTENANCE_MODE=optimize`(전체 재작성) 또는 `none`(생략)으로 재배포 없이 전환할 수 있으며, 전체 정리는 월간 보관 기간 롤링(4.9)과 `scripts/optimize_db.sh`(4.7)가 수행합니다.

> 권장 흐름: `tech_news_telegram` 스크립트 실행 → GCS 업로드 확인 → 웹 UI `[데이터 동기화]`에서 **GCS 증분 동기화** 1회 클릭.

### 4.3 웹 UI `[데이터 동기화]` 모달

상단 헤더의 `[데이터 동기화]` 버튼으로 엽니다.

- **원천 선택**: 로컬(`summary_mcp` + `telegram`) / GCS
- **범위·기간**: `전체 / 뉴스 / X / 텔레그램`, 시작·종료일
- **옵션**: 강제 재적재(`force`), 임베딩 생성(`embed`) + 최대 임베딩 수, 스냅샷 업로드(`cloud_run_snapshot` 모드에서만 동작)
- **토큰 설정**: 서버에 `APP_ACCESS_TOKEN` / `SYNC_API_TOKEN`이 설정된 경우 `X-Access-Token` / `X-Sync-Token` 값을 입력 (이 브라우저 `localStorage`에만 저장)
- 완료 후 신규·갱신·임베딩 건수가 표시되고 색인 현황 배지가 새로고침됩니다.

### 4.4 텔레그램 채널 이관 아카이브 일자 보정 (`scripts/telegram_archive.sh`)

채널이 막혀 새 채널로 옮기면서 과거 글을 한꺼번에 다시 올리면, 수집기는 그 글들을 모두 **재게시한 날짜**로 저장합니다. 예를 들어 `aethersemiconductor`는 2026-01-13 ~ 11-05 글 7,600여 건이 `20261106` 파일 하나에 들어 있었습니다. 재게시된 메시지 첫 줄에는 원래 날짜(KST)가 있으므로, `config.py`의 `TELEGRAM_ARCHIVE_MIGRATIONS`에 등록한 채널만 동기화할 때 아래처럼 보정합니다. 분석 근거는 [`doc/analysis/ANALYSIS_TELEGRAM_AETHER_ARCHIVE_DATE_20261205.md`](doc/analysis/ANALYSIS_TELEGRAM_AETHER_ARCHIVE_DATE_20261205.md)에 있습니다.

| 항목 | 처리 |
| --- | --- |
| 날짜 헤더 | `🗓 YYYY.MM.DD 원문` / `↪️ {채널} 에서 전달 · YYYY.MM.DD` → 헤더 날짜(KST)로 게시일 복원. 헤더 줄은 본문·제목에서 빼고 `metadata`에 보관 |
| 분할 조각 | 헤더 없이 60초 안에 이어 올라온 메시지(길이 제한으로 잘린 글)는 앞 글 본문에 병합 |
| 본문 없는 글 | 헤더만 있는 글(사진·영상만 있던 글)은 색인 제외 |
| 게시 시각 | ① 구 채널·타 채널 원본과 대조한 정확한 시각(`telegram_archive_overrides/{채널}.json`) ② 같은 날 정확한 시각 사이 보간 ③ 없으면 KST 정오 + 순번 초 (하루 안 순서 유지) |
| 구 채널 | `TELEGRAM_ARCHIVE_MIGRATIONS`의 이전 채널 파일은 동기화에서 제외 (중복 색인 방지) |

`metadata`에 추가되는 키: `date_source`(`origin_match` / `archive_interpolated` / `archive_header`), `archive_header_type`, `archive_header_date`, `archive_header_raw`, `forwarded_from`, `merged_message_ids`, `origin_url`, `migrated_at`(재게시 시각).

새 채널이 같은 방식으로 이관됐을 때의 절차:

```bash
# 1) 헤더 패턴·시간순·복원 결과 미리 점검 (DB 변경 없음)
scripts/telegram_archive.sh scan --channel <새채널>

# 2) backend/app/config.py: TELEGRAM_ARCHIVE_MIGRATIONS 에 "<새채널>": "<구채널>" 추가

# 3) (선택) 구 채널 GCS 원본 + 로컬 타 채널 원본과 대조해 정확한 시각 파일 생성 → 커밋 대상
scripts/telegram_archive.sh build-overrides --channel <새채널> --gcs-channel <구채널> [--dry-run]

# 4) 해당 채널(+구 채널) 레코드 삭제 후 재적재 (--dry-run 으로 삭제 대상 먼저 확인)
scripts/telegram_archive.sh reindex --channel <새채널> --dry-run
scripts/telegram_archive.sh reindex --channel <새채널> [--source gcs] [--embed]
```

> `reindex`는 로컬 DB만 바꿉니다. Cloud Run에 반영하려면 개발 계획서 11.2의 스냅샷 업로드를 다시 실행하세요.

### 4.5 운영(Cloud Run) 일자 구간 동기화 (`scripts/sync_prod.sh`)

운영 서비스의 `POST /api/v1/sync`를 **Cloud Run URL로 직접** 호출해(Firebase Hosting 경유 60초 제한 회피) 지정한 일자 구간의 GCS 증분 동기화와 임베딩을 실행합니다. URL은 `gcloud run services describe`로, 토큰은 Secret Manager(`tns_app_access_token`, `tns_sync_api_token`)에서 읽습니다. 토큰은 명령행에 넣지 않고 임시 헤더 파일로 넘깁니다.

```bash
scripts/sync_prod.sh 20261201 20261207 --dry-run          # 호출 계획만 확인 (운영 API 호출 없음)
scripts/sync_prod.sh 20261201 20261207                    # 확인 질문 후 실행
scripts/sync_prod.sh 2026-11-01 2026-11-30 -s telegram -c 3 -m 3000 -y
```

| 옵션 | 설명 |
| --- | --- |
| `<FROM> [TO]` | `YYYYMMDD` 또는 `YYYY-MM-DD`. `TO`를 생략하면 하루만 처리 |
| `-s, --scope` | `all`(기본) 또는 `news,twitter,telegram` 조합 |
| `-c, --chunk-days N` | API 1회 호출로 처리할 일수 (기본 7). Cloud Run 요청 제한(600초)을 넘지 않도록 구간을 나눠 순서대로 호출 |
| `-m, --max-embed N` | 호출당 임베딩 최대 건수 (기본 2000, 1~20000). 장문 청크 임베딩에도 호출당 상한으로 적용 |
| `--no-embed` / `--no-drain` | 임베딩 생략 / 구간 처리 뒤 남은 임베딩(문서·장문 청크)을 반복 호출로 소진하지 않음 |
| `--max-drain N` | 남은 임베딩 소진 호출 최대 횟수 (기본 20) |
| `--force` | 지문이 같아도 다시 적재 |
| `-n, --dry-run` / `-y, --yes` | 계획만 출력 / 확인 질문 생략 (cron 등 비대화식 실행 시 필요) |

- 호출마다 신규 파일·임베딩이 있으면 서버가 GCS 스냅샷을 갱신하므로, 중간에 실패해도 그 전 구간 결과는 유지됩니다. 실패하면 이어서 실행할 명령을 출력하고 종료 코드 `3`을 반환합니다 (응답 `errors`가 있으면 `1`).
- 임베딩은 구간과 무관하게 **DB 전체의 미임베딩 문서를 최신순**으로 처리합니다. 마지막 호출이 `--max-embed`를 다 채웠으면 남은 건이 없을 때까지 임베딩 호출을 반복합니다. 이 호출은 `TO` 하루를 강제 적재 없이 다시 보내므로 파일은 건너뜁니다.
- 서버에 `RAG_CHUNK_EMBED_ON_SYNC=true`가 설정돼 있으면 문서 임베딩이 끝난 뒤 **장문 청크**(`content_chunks`)도 임베딩합니다(호출당 청크 `--max-embed`개). 호출마다 청크 임베딩 수와 청크 임베딩을 기다리는 장문 수를 출력하고, 기다리는 장문이 남아 있으면 0건이 될 때까지 임베딩 호출을 반복합니다. 한 호출에서 진행이 전혀 없으면(임베딩 API 오류 등) 반복을 멈추고 남은 건수를 경고로 알립니다.
- 다른 동기화가 진행 중이면(`409`) 30초 간격으로 최대 10회 재시도합니다. 시작 전·완료 후 `/api/v1/health` 색인·임베딩 건수를 함께 출력합니다.
- 보관 기간 하한일(4.9)이 있으면 호출마다와 완료 요약에 `보관 기간 밖 제외 N건 (하한일 YYYY-MM-01)` 줄이 더해집니다. 하한일 이전에 게시된 **새** 글은 넣지 않고 세기만 합니다(이미 있는 글의 갱신은 그대로 반영). 하한일이 없으면 이 줄은 나오지 않습니다.
- 환경변수 `PROD_API_URL`, `PROD_APP_ACCESS_TOKEN`, `PROD_SYNC_API_TOKEN`, `GCP_PROJECT`로 조회 대상을 바꿀 수 있습니다 (`-h` 참고).

### 4.6 운영 DB·임베딩을 로컬로 받기 (`scripts/pull_prod_db.sh`)

운영 Cloud Run이 동기화 뒤 올리는 GCS 스냅샷(`gs://$GCS_BUCKET_NAME/$GCS_SNAPSHOT_BLOB`, 기본 `search_db/news_search.db.zst`)을 받아 로컬 `data/news_search.db`를 통째로 교체합니다. 스냅샷 하나에 색인·FTS5·임베딩(`content_embeddings`)·`synced_files`가 모두 들어 있어, 받은 뒤에는 로컬 검색·AI 분석이 운영과 같은 데이터로 동작합니다. `gcloud auth application-default login` 인증이 필요합니다 (`python -m app.db.pull_snapshot_cli`).

```bash
scripts/pull_prod_db.sh --dry-run                 # 운영 스냅샷·로컬 DB 건수만 비교 (다운로드 없음)
scripts/pull_prod_db.sh                           # 확인 질문 후 백업 → 다운로드 → 교체
scripts/pull_prod_db.sh -y                        # 확인 생략 (cron 등 비대화식 실행)
scripts/pull_prod_db.sh --output /tmp/prod.db -y  # 로컬 DB는 두고 다른 경로에 받기
```

| 옵션 | 설명 |
| --- | --- |
| `-n, --dry-run` | 운영 스냅샷(크기·갱신 시각·generation)과 로컬 DB 건수만 출력 |
| `-y, --yes` | 교체 확인 질문 생략 |
| `--force` | 마지막으로 받은 스냅샷과 같아도 다시 받기 |
| `--output PATH` | `DB_PATH` 대신 지정 경로에 저장 (기존 로컬 DB 유지) |
| `--no-backup` / `--backup-dir DIR` / `--keep-backups N` | 백업 생략 / 백업 폴더(기본 `data/backups/`) / 유지 개수(기본 3, `0`은 모두 유지) |

- **로컬에만 있는 변경은 사라집니다.** 교체 전 기존 DB를 SQLite 백업 API로 `data/backups/news_search_YYYYMMDD_HHMMSS.db`에 보관하므로, 되돌리려면 그 파일을 `data/news_search.db`로 복사하면 됩니다.
- 받은 스냅샷의 generation과 DB 파일 지문을 `data/news_search.db.snapshot.json`에 기록합니다. 운영 스냅샷도 로컬 DB도 그 뒤로 바뀌지 않았으면 다운로드를 건너뜁니다.
- DB 파일을 열고 있는 프로세스가 있으면 교체하지 않습니다. 열려 있는 연결의 WAL이 새 DB에 섞이는 것을 막기 위해서입니다. 로컬 API를 먼저 멈추세요 (`scripts/stop_dev.sh` 또는 `docker compose stop backend`).
- 교체 뒤 `PRAGMA quick_check`로 무결성을 확인하고, 교체 전·후 건수(전체·유형별·임베딩)를 출력합니다. 약 290MB 압축본 기준 20초 안팎이 걸립니다.
- 반대 방향(로컬 → 운영 스냅샷 업로드)은 개발 계획서 11.2를 참고하세요. 운영 스냅샷을 로컬 DB로 덮어쓰면 운영에서만 동기화한 내용이 사라집니다.
- **스냅샷 업로드 방식**: 서버는 동기화 뒤 스냅샷을 올릴 때 DB와 같은 크기의 백업 사본을 만들지 않고, 읽기 트랜잭션 하나 안에서 SQLite `sqlite_dbpage`로 모든 페이지를 읽어 압축기에 바로 넘깁니다(`method=dbpage`). Cloud Run의 `/tmp`는 메모리라 업로드 순간 사용량이 DB의 약 2.6배에서 1.6배로 줄고, 결과물은 이전 방식과 같습니다(1번 페이지 머리말 카운터만 다름). `sqlite_dbpage`가 없는 SQLite(예: Ubuntu 시스템 3.45 기반 로컬 `.venv`)나 `SNAPSHOT_DIRECT_COMPRESS_ENABLED=false`에서는 이전 방식(백업 사본 → 압축, `method=backup`)으로, 페이지 크기 재작성이 필요하면 `VACUUM INTO` 사본(`method=vacuum_into`)으로 올립니다. 기동 로그 `Python <버전>, SQLite <버전>, sqlite_dbpage=True|False`와 업로드 로그의 `method=`로 확인합니다.
- **스냅샷 내려받기 방식**: 서버 기동(콜드스타트)과 동기화 전 리로드, `pull_prod_db.sh`는 압축본을 파일로 저장하지 않고, 받는 바이트를 바로 풀어 DB 임시 파일에 씁니다(`method=stream`). Cloud Run의 `/tmp` 최고 사용량이 기동 때 DB의 약 1.6배에서 1.0배로, 리로드 때 약 2.6배에서 2.0배로 줄어듭니다. 임시 파일이 DB를 교체하기 전에 (1) 받은 압축 바이트 수가 객체 크기와 같은지, (2) 받은 바이트의 crc32c가 객체 메타데이터와 같은지(끊긴 뒤 이어 받은 경우에도), (3) 압축 스트림이 끝 표시에서 정확히 끝났는지, (4) 복원 파일의 SQLite 머리말(페이지 크기·페이지 수)이 맞는지 확인하고, 하나라도 어긋나면 기존 DB·마커를 그대로 둔 채 실패합니다. 동기화 직전 리로드에서는 리로드 전후로 RAG 벡터 캐시의 감시 연결을 닫아(로그 `Released DB handles before|after snapshot reload`) 교체된 옛 DB의 메모리를 같은 동기화 안에서 돌려줍니다. `SNAPSHOT_STREAM_DOWNLOAD_ENABLED=false`면 이전 방식(압축본 파일 → 압축 해제, `method=file`)입니다. 복원 로그 `Restored snapshot generation … method=stream|file, <초>s)`로 확인합니다.

### 4.7 로컬 DB 페이지 크기 전환·단편화 해소 (`scripts/optimize_db.sh`)

새로 만드는 DB는 `SQLITE_PAGE_SIZE`(기본 `16384`)로 바로 생성됩니다. 기존 `4096` DB는 아래 명령으로 한 번 재작성하면 스키마 변경 없이 `content_embeddings` 페이지 슬랙이 사라집니다 (운영 DB 사본 실측 `612.44MB → 475.30MB`, 약 50초). `python -m app.db.optimize_cli`와 같습니다.

```bash
scripts/optimize_db.sh --dry-run   # 현재 page_size·freelist·임베딩 페이지 충전율과 재작성 필요 여부만 출력
scripts/optimize_db.sh             # VACUUM INTO 스테이징본 생성·검증 → 원본에 반영 (JSON 요약 출력)
scripts/optimize_db.sh --force     # 이미 최적화된 DB도 다시 재작성
```

- `--page-size N`(`4096`/`8192`/`16384`/`32768`/`65536`), `--no-fts-optimize`, `--db PATH`, `-v`(진행 로그)를 지원합니다.
- 스테이징본에서 `quick_check`·양쪽 FTS5 `integrity-check`·건수·스키마를 먼저 검증하고, 원본 반영은 롤백 저널로 보호되는 단일 트랜잭션이라 실패해도 원본은 그대로입니다. `data/news_search.db.snapshot.json`의 generation은 유지됩니다.
- DB를 열고 있는 프로세스가 있으면 종료 코드 `3`으로 중단합니다. 로컬 API를 먼저 멈추세요. 작업 중 DB 크기만큼의 여유 디스크가 추가로 필요합니다.
- 운영 스냅샷은 다음 업로드 때 자동으로 목표 `page_size`로 재작성됩니다 (`SnapshotManager.upload_snapshot(compact_page_size=None)`, 운영 DB 본체는 건드리지 않음).

### 4.8 월 단위 보관 파일 (`scripts/archive_db.sh`)

게시일(`published_date`) 한 달의 글 전체(`id` 포함)와 그 글들의 임베딩(`content_embeddings`)·장문 청크(`content_chunks`)를 SQLite 파일 하나에 담아 zstd로 압축한 **보관 파일**을 만들고, 운영 스냅샷과 같은 버킷의 `gs://$GCS_BUCKET_NAME/$GCS_ARCHIVE_PREFIX/YYYY-MM/part-<스냅샷 generation>.sqlite.zst`(기본 접두사 `search_db/archive/v1`)에 **새 객체로만** 올립니다. FTS 색인·`synced_files`·`sync_history`는 담지 않고, 복원할 때 트리거가 FTS를 다시 만듭니다. 복원은 Gemini를 호출하지 않습니다. 어떤 DB에서도 글을 지우지 않습니다 (`python -m app.db.archive_cli`).

- **끝난 달**: UTC 오늘이 그 달 다음 달 1일 + 유예 5일(`--grace-days`) 이상인 달입니다(예: 2026-11은 2026-12-06 UTC부터). X·텔레그램의 게시일은 UTC 날짜라 UTC로 판정합니다. 끝나지 않은 달은 올리지 않습니다.
- **올리기 원본**: `upload`는 매번 운영 스냅샷을 임시 폴더에 새로 받아(약 1GB, 올리기 전에 지움) 거기서 잘라 냅니다. 로컬 DB는 올리는 원본으로 쓰지 않습니다. 이미 보관된 달은 건너뛰고(`--include-archived`로 다시 만들기), 같은 이름의 객체가 다른 내용으로 있으면 어떤 달도 올리지 않고 실패합니다. 올린 객체는 다시 내려받아 크기·crc32c·건수·내용 해시(`content_sha256`)를 확인합니다. 로컬 사본은 `data/archive/YYYY-MM/`에 남습니다.
- **동일성**: 파일 바이트는 SQLite 버전·생성 시각에 따라 달라지므로, 행 단위 해시 `content_sha256`(목록·메타데이터에 표시)으로 같은 내용인지 판단합니다.

```bash
scripts/archive_db.sh upload --closed -n                 # 운영 스냅샷을 받아 끝난 달 계획·로컬 사본까지 (GCS 쓰기 없음)
scripts/archive_db.sh upload --closed -y                 # 새 객체로 올리고 다시 받아 검증
scripts/archive_db.sh list                               # 보관 객체 목록 (--json, --months SPEC)
scripts/archive_db.sh verify --months 2025-11..2026-11   # 객체를 다시 받아 검증 (--against-db PATH 로 같은 달 대조)
scripts/archive_db.sh restore --months 2026-09 --db data/archive_view.db -n   # 분류만 (DB 변경 없음)
scripts/archive_db.sh restore --months 2026-09 --db data/archive_view.db -y   # 로컬 DB 에 넣기
scripts/archive_db.sh export --months 2026-09 --db data/news_search.db       # GCS 없이 로컬 파일만 만들기
```

`--months`는 `YYYY-MM`, `YYYY-MM..YYYY-MM`, 쉼표로 여러 개를 받습니다. 진행·요약·경고 로그는 stderr로, `list`의 결과(표, `--json`)만 stdout으로 나갑니다(`list --json | jq …`). 복원은 로컬 전용이며 `STORAGE_MODE=cloud_run_snapshot`에서는 거부합니다. 복원할 글이 대상 DB에 이미 있으면 먼저 분류해 보여 주고, 충돌 정책(`--on-conflict`)에 따라 씁니다.

| 분류 | 뜻 | `abort`(기본) | `skip` | `replace` |
| --- | --- | --- | --- | --- |
| 새 글 | 같은 `id`·같은 URL이 대상에 없음 | 넣음 | 넣음 | 넣음 |
| 같음 | 글·임베딩·청크가 모두 같음 | 그대로 | 그대로 | 그대로 |
| 다름 | 같은 글(`id`·URL 같음)의 내용·임베딩·청크가 다름 | **전체 중단** | 대상 유지 | 보관본으로 덮음 |
| id 충돌 · url 다른 id | 같은 `id`에 다른 URL, 또는 같은 URL이 다른 `id`로 있음 | **전체 중단** | 건너뜀 | 건너뜀 |

- 같은 달의 보관 파일이 여러 개면 새 파일(스냅샷 generation이 큰 것)부터 적용하고, 같은 글은 가장 새 파일의 것을 씁니다.
- 과거 자료를 볼 때는 새 빈 DB(`--db data/archive_view.db`)나 방금 받은 운영 사본에 복원하세요. 로컬에서 동기화한 DB는 `id`가 운영과 달라 `id 충돌`이 생길 수 있습니다.
- 대상 DB가 WAL 모드가 아니면 `restore`가 연결하는 것만으로(충돌로 막히거나 취소되어도) WAL 모드로 바뀝니다. 행은 바뀌지 않습니다. 운영 스냅샷 사본과 앱이 만든 DB는 이미 WAL입니다.
- **주의**: (1) 복원한 DB를 `scripts/pull_prod_db.sh`로 다시 받으면 복원한 글은 사라집니다(파일이 바뀌어 운영 스냅샷으로 교체됨). (2) 복원한 로컬 DB는 운영 스냅샷으로 올라가지 않습니다: `restore`가 대상 DB의 `local_db_marks` 표에 `archive_restore` 행을 남기고, 스냅샷 업로드는 이 표에 행이 있는 DB를 거부합니다(`LocalOnlyDatabaseError`, `force`여도). (3) 이 도구는 보관 객체를 지우거나 덮어쓰지 않습니다. 잘못 올린 객체는 사람이 `gcloud storage rm`으로 지우고, 버킷 소프트 삭제 기간(7일) 안에는 `gcloud storage restore`로 되살릴 수 있습니다.
- 보관 기간 롤링(4.9)은 같은 이름 규칙·같은 형식의 객체를 근거로 씁니다. 이미 `upload`로 올린 달은 롤링이 다시 받아 검증만 하고, 내용이 달라졌으면 롤링이 그 시점 스냅샷 generation 이름으로 새 객체를 올립니다. 매달 `upload --closed`는 선택이고, 롤링만으로도 지울 달은 모두 보관됩니다.

### 4.9 보관 기간 롤링 (`scripts/retention_prod.sh`)

운영 검색 DB에는 최근 `RETENTION_MONTHS`개월(기본 12, 6~120)의 글만 둡니다. 하한일은 UTC 오늘이 속한 달의 1일에서 `RETENTION_MONTHS`개월을 뺀 날입니다(2026-12-11 → `2025-12-01`). 롤링은 하한일보다 이른 달마다 그 달의 지금 글을 담은 4.8절 보관 객체를 찾거나(같은 `content_sha256`) 새로 올리고, **다시 내려받아 검증한 뒤에만** 한 달씩 한 트랜잭션으로 지웁니다(임베딩·청크·FTS 색인도 함께). 지운 글은 모두 검증된 보관 객체에 있고, 객체는 지우거나 덮어쓰지 않습니다. 하한일은 올라가기만 하며 `retention_state` 표에 남고, 그 뒤 동기화는 하한일 이전에 게시된 새 글을 넣지 않습니다(4.5절).

```bash
scripts/retention_prod.sh -n                       # 미리보기만 (운영 API 를 읽기 전용으로 부름: 토큰 조회·API 호출 있음)
scripts/retention_prod.sh                          # 미리보기 → 확인 질문 → 실행
scripts/retention_prod.sh --floor 2025-12-01 -y    # 하한일 직접 지정(계산값 이하, 단계적 롤링)
scripts/retention_prod.sh --max-months 3           # 실행 호출 한 번에 3개월씩
scripts/retention_prod.sh --upload-snapshot -y     # 지난 실행이 삭제 뒤 스냅샷 업로드·FTS 정리에서 멈췄을 때 스냅샷만 올리기
```

- 스크립트는 `sync_prod.sh`와 같은 방식으로 URL·토큰을 얻고 `POST /api/v1/retention/roll`을 부릅니다. 늘 미리보기를 먼저 받아 달별 건수·처리(기존 객체 검증 / 새 객체 올림)·객체 이름을 보여 주고, 실행 요청에는 미리보기의 `expected_floor`·`expected_rows`를 보냅니다. 그 사이 계획이 바뀌면 서버가 `409 plan_changed`로 거부합니다. 한 호출에 다 못 하면(`has_more_months`) 미리보기를 다시 받아 이어 갑니다.
- 종료 코드: `0` 완료·미리보기·할 일 없음·취소, `1` 실행 응답이 `200 stopped`(앞 달을 처리한 뒤 다음 달에서 멈춤, 또는 삭제 뒤 스냅샷 업로드·FTS 정리 실패. 처리한 달은 유지)이거나 `--upload-snapshot`의 스냅샷이 올라가지 않음, `2` 인자·환경 오류, `3` API 요청 실패(첫 달에서 멈춰 아무것도 지우지 않은 경우의 `500`/`502`/`409` 포함. 응답의 `detail`을 출력). 할 일 없음에서 보낸 `--upload-snapshot` 업로드 요청이 실패한 경우(`502`, 다른 곳에서 GCS 스냅샷이 바뀌었으면 `409`)도 `3`이고, `409`면 인스턴스가 그 새 스냅샷을 다시 받으므로 옵션 없이 다시 실행합니다(검증만 하고 지움).
- `--upload-snapshot`: 첫 실행 요청에 `force_snapshot_upload=true`를 보냅니다. 미리보기가 할 일 없음(`noop`)이어도 확인 뒤 실행 요청을 한 번 보내 지금 인스턴스 DB를 GCS 스냅샷으로 올리고 그 generation을 출력합니다. 롤링이 달 삭제를 커밋한 뒤 스냅샷 업로드나 FTS 정리에서 멈췄을 때(`stopped`의 단계 `snapshot_upload`·`fts_optimize`, GCS 스냅샷은 롤링 전 그대로)의 복구 방법이고, 그 전에 인스턴스가 다시 시작하면 롤링 전 스냅샷으로 돌아갑니다(다시 롤링하면 검증만 하고 지움). FTS 정리가 실패한 호출은 스냅샷을 올리지 않고(`snapshot_action: skipped_fts_failure`), 이 복구는 FTS 정리를 다시 하지 않습니다(검색 결과는 정리 없이도 맞으며, 일상 동기화는 증분 `merge`만 실행하므로 전체 정리는 다음 월간 롤링이나 일시적 `SYNC_FTS_MAINTENANCE_MODE=optimize` 설정 시 수행됩니다). `-n --upload-snapshot`은 요청을 보내지 않고 무엇을 할지만 알립니다.
- 다시 실행하면 지울 것이 없어 쓰기·업로드가 없습니다(`noop`). 지울 글이 0건이어도 하한일이 올라가면 하한일만 올리고 스냅샷을 올립니다.
- 끄기: `RETENTION_ENABLED=false`면 롤링 API가 `503`이고 동기화도 하한일을 보지 않습니다(이전 동작). 표와 하한일 값은 남습니다. `RETENTION_MONTHS`를 늘려도 이미 지운 달은 돌아오지 않습니다(4.8절 `restore`로 별도 DB에서 보거나, 운영 복원 절차가 필요).
- 웹 화면: 하한일이 있으면 바닥글이 `검색 기간 … · 최근 N개월 보관 (… 이전 글은 월별 보관 파일에 있습니다)`로 바뀌고, 기간이 하한일 이전인 검색의 빈 결과에 안내가 붙습니다. `[데이터 동기화]` 결과에 `보관 기간 밖 제외` 칸이 보입니다.

**로컬 CLI** (`python -m app.db.retention_cli`, 개발·검증용): 같은 계획·실행 코드를 로컬 DB와 **로컬 폴더 보관소**(GCS와 같은 객체 이름, 옆에 메타데이터 JSON)로 돌립니다. GCS 클라이언트를 만들지 않고 스냅샷을 올리지 않으며, `STORAGE_MODE=cloud_run_snapshot`·Cloud Run에서는 거부합니다. `roll`을 실행한 DB에는 `local_db_marks`의 `retention_local_roll` 행이 남아 운영 스냅샷으로 올라가지 않습니다. 로컬 하한일은 운영 하한일과 별개입니다(`pull_prod_db.sh`로 받은 DB는 운영 하한일을 가짐). `roll` 도중 프로세스가 강제로 죽으면 DB 폴더에 `.retention_*` 작업 폴더가 남을 수 있습니다(다음 실행이 치우지 않음. 지워도 됩니다).

```bash
cd backend
../.venv/bin/python -m app.db.retention_cli status --db ../data/news_search.db                 # 하한일·하한일 아래 달별 건수 (읽기 전용)
../.venv/bin/python -m app.db.retention_cli seed --archive-dir /tmp/tns_archive --from ../data/archive   # 4.8절 로컬 사본을 보관소 폴더로
../.venv/bin/python -m app.db.retention_cli roll --db /tmp/copy.db --archive-dir /tmp/tns_archive -n    # 계획만
../.venv/bin/python -m app.db.retention_cli roll --db /tmp/copy.db --archive-dir /tmp/tns_archive -y    # 실행 (--today, --floor, --months, --max-months, --json)
```

### 4.10 운영 검색어·AI 질문 정리 (`scripts/usage_digest.sh`)

운영 Cloud Logging에 이미 있는 로그에서 **검색어와 AI 질문만** 뽑아 정리본(md)을 만듭니다. 동의어 사전·검색·RAG를 고칠 근거로 씁니다. 운영은 `gcloud logging read`로 읽기만 하고, 원본 로그는 파일로 남기지 않습니다. 손으로 실행하는 배치이며 `gcloud auth login`과 로그 보기 권한이 필요합니다 (`python -m app.cli.usage_digest_cli`).

```bash
scripts/usage_digest.sh              # 최근 14일을 정리해 data/usage_digest/ 에 저장
scripts/usage_digest.sh --days 30    # 로그 보존 한도까지
scripts/usage_digest.sh --no-save    # 저장하지 않고 정리본을 화면에만 출력
scripts/usage_digest.sh --no-db      # 로컬 DB 로 지금 결과 수를 세지 않음
```

- **저장 위치**: `data/usage_digest/usage_digest_<시작일>_<종료일>.md` (KST, 시작일은 오늘에서 N일 전 0시). 폴더가 없으면 만들고, 같은 기간으로 다시 실행하면 덮어씁니다. 임시 파일에 다 쓴 뒤 이름을 바꾸므로 도중에 실패해도 이전 파일은 그대로입니다. 자동으로 지우지 않습니다. `data/`는 git에서 제외되어 있어 정리본(실제 검색어·질문)도 커밋되지 않습니다. `--output-dir DIR`로 바꿀 수 있습니다.
- **실행 주기**: 2주에 한 번을 권합니다. 운영 로그는 30일 뒤 지워지므로 **4주를 넘기면 그 사이 기록은 정리할 수 없습니다.** 지난 기간은 쌓인 정리본으로 비교합니다.
- **정리본 내용**: 결과가 없던 검색어(당시 필터, 같은 필터로 지금 다시 찾은 수, 필터 없이 찾은 수, 동의어 여부) / 많이 쓴 검색어(당시 필터) / 동의어 사전에 없는 검색어(사전에 없는 낱말) / AI 질문 전체 목록(당시 필터) / 확인이 필요한 질문(오류·문서 없음·답변 잘림·중단·인용 0건, 당시 필터). 맨 위에 기간, 만든 시각, 비교에 쓴 로컬 DB의 마지막 글 날짜, 뺀 요청 수가 나옵니다.
- **필터 표시**: 출처, 언론사·X 계정·텔레그램 채널 이름(10개까지, 나머지는 `외 N개`), 분야, 기간, `요약 있는 글만`, `이미지 있는 X 글만`을 적습니다. 같은 검색어·질문을 여러 조건으로 요청했으면 조건마다 요청 수를 적고, 5가지를 넘으면 `외 N가지`로 줄입니다. AI 질문은 2026-12-23 배포(I5-10) 전의 로그에 필터가 없어 `-`로 나옵니다.
- **세는 방법**: 검색어가 빈 요청, 실패한 요청(401 등), 브라우저가 아닌 요청(`curl` 점검), 2페이지 이상은 뺍니다. 같은 검색어(대소문자 무시)를 10분 안에 되풀이하면 1회로 셉니다. 화면 예시 버튼과 같은 문구에는 `예시`를 붙입니다. AI 질문은 로그에 앞 120자만 남고, 점검용 호출도 함께 세어집니다.
- **결과 없음 판단**: 로그에는 결과 수가 없어 1페이지 응답이 900바이트 미만이면 결과 없음으로 봅니다(추정). 아주 긴 검색어처럼 크기로 판단할 수 없는 요청은 로컬 DB에서도 0건일 때만 `추정`으로 올립니다.
- **지금 결과 수**: 로컬 DB(`DB_PATH`, 기본 `data/news_search.db`, `--db PATH`로 지정)가 있으면 앱과 같은 검색 코드로 다시 셉니다(Gemini 호출 없음). 지금 작업 중인 동의어 사전이 적용되므로 사전을 고친 뒤 다시 실행하면 0건이던 검색어가 풀렸는지 바로 보입니다. 당시 기간이 로컬 DB의 마지막 글보다 뒤면 `DB에 없는 기간`으로 표시합니다. 최신 비교가 필요하면 먼저 `scripts/pull_prod_db.sh`를 돌리세요. DB 파일은 바꾸지 않습니다: 다른 프로세스(로컬 API 등)가 WAL로 열어 둔 DB는 그 `-wal`·`-shm`을 함께 읽고, 아무도 열지 않은 DB는 `immutable` 읽기 전용으로 열어 `-wal`·`-shm`을 만들지 않습니다. 세는 도중 DB가 바뀌면 정리본에 주의 문구를 남깁니다.
- 대상은 `GCP_PROJECT`(기본: gcloud 기본 프로젝트), `CLOUD_RUN_SERVICE`(기본 `tech-news-search-api`)로 바꿀 수 있습니다. 조회는 보통 검색·질문 각각 수 초에서 1분 안쪽이고, 진행 상황은 stderr로 나옵니다.
- 종료 코드: `0` 저장(또는 `--no-save` 출력), `1` 로그 조회 실패(로그인 필요·권한 없음·시간 초과. 안내 문구와 gcloud 오류를 출력), `2` 인자·환경 오류(`gcloud` 없음, `--days`가 1~30 밖), `3` 기간 안에 검색과 질문이 모두 0건(저장하지 않음). 0이 아니면 정리본을 만들거나 바꾸지 않습니다.

### 4.11 예약 동기화 (`scripts/scheduler_prod.sh`)

Cloud Scheduler 작업 두 개가 정한 시각마다 운영 서비스의 `POST /api/v1/sync/scheduled`를 **Cloud Run URL로 직접** 불러, 최근 폴더의 GCS 증분 동기화 → 임베딩 → 스냅샷 업로드를 사람 없이 한 번에 돌립니다. 이 스크립트는 그 작업들을 만들고 고치고 멈추고 지금 실행합니다. 작업은 스케줄러 계정의 OIDC 토큰으로 인증하므로 스크립트가 앱 토큰을 읽거나 보내지 않습니다.

| 작업 | 기본 일정 (한국 시간, 매일) |
| --- | --- |
| `tech-news-search-scheduler-trigger` | 01:40·08:40·12:40·20:40 (`40 1,8,12,20 * * *`) |
| `tech-news-search-2nd-scheduler-trigger` | 08:00·14:00·19:00·22:00 (`0 8,14,19,22 * * *`) |

```bash
scripts/scheduler_prod.sh status              # 작업 설정·상태·마지막 실행 (읽기만)
scripts/scheduler_prod.sh apply -n            # 실행할 gcloud 명령과 본문만 출력 (작업을 바꾸지 않음)
scripts/scheduler_prod.sh apply --paused -y   # 없으면 만들고 있으면 고친 뒤 멈춘 상태로 둠
scripts/scheduler_prod.sh run -y              # 첫 작업을 지금 한 번 실행 (작업에 저장된 요청 그대로)
scripts/scheduler_prod.sh pause -y            # 멈추기 (다시 켜기: resume -y)
```

명령은 두 작업에 모두 적용됩니다. `run`만 첫 작업 하나를 실행합니다(함께 실행하면 하나는 `409`). 하나만 다루려면 `SCHEDULER_JOB`에 작업 이름을 줍니다.

```bash
SCHEDULER_JOB=tech-news-search-2nd-scheduler-trigger scripts/scheduler_prod.sh pause -y
```

| `apply` 옵션 | 설명 |
| --- | --- |
| `-n, --dry-run` / `--paused` | 계획만 출력 / 만들거나 고친 뒤 멈춘 상태로 둠 |
| `--schedule CRON` / `--time-zone TZ` | 일정 (기본: 위 표의 작업별 일정, `Asia/Seoul`). `--schedule`은 `SCHEDULER_JOB`으로 작업 하나를 고른 때만 쓸 수 있음 |
| `--lookback-days N` | 한국 시간 오늘에서 며칠 전 폴더부터 볼지 (기본 3, 0~14) |
| `--max-embed N` | 실행 한 번의 임베딩 상한 (기본 1000, 1~20000). 장문 청크에도 같은 상한을 따로 적용 |
| `--time-budget-sec N` | 파일 적재와 임베딩에 쓰는 시간(초) (기본 420, 60~540). 스냅샷 업로드 같은 마무리는 그 뒤에 함 |
| `--max-gap-hours N` / `--no-notify` | 지난 실행 뒤 이 시간보다 오래 실행이 없었으면 공백 알림 (기본 12, 0~168, 0이면 끔) / 알림을 기록하지도 보내지도 않음 |

- **기간**: 날짜는 서버가 정합니다. 기본값이면 한국 시간 오늘을 포함한 최근 4일 폴더입니다. 이미 반영한 파일은 건너뛰므로 같은 일정이 두 번 와도 결과가 같습니다. 사흘 넘게 멈췄으면 빠진 기간을 `sync_prod.sh`(4.5)로 채웁니다.
- **응답 `status`**: `ok`(모두 반영), `partial`(시간·건수 상한이나 임베딩 요청 한도 때문에 남은 작업이 있음. 다음 실행이 이어서 처리), `error`(깨진 파일이나 임베딩 오류가 있음. 나머지는 반영), `preview`(`dry_run=true`). 사유는 `reasons`에 있습니다. 끝난 실행은 `error`여도 HTTP `200`이라 스케줄러가 다시 부르지 않습니다. 다른 동기화·롤링과 겹치거나 도중에 스냅샷이 바뀌면 `409`, 예기치 못한 실패는 `500`이고 스케줄러가 최대 2번 다시 부릅니다. `500`으로 끝난 실행이 DB를 바꿨으면 다음 실행이 새 파일이 없어도 스냅샷을 올리고, 그때까지 보관 기간 롤링(4.9)은 거부됩니다.
- **결과 보기**: 실행마다 Cloud Run 로그에 `Scheduled sync: status=… window=… embedded=…` 한 줄이 남습니다. `status` 명령은 마지막 실행 시각과 성공 여부만 보여 줍니다.
- **알림**: 실패(`error`, 예외로 끝난 실행 포함), 남은 작업(`partial`), 복구(실패나 남은 작업 뒤의 첫 `ok`), 실행 공백을 Mattermost 수신 웹훅(`MATTERMOST_WEBHOOK_URL`)으로 보냅니다. 성공이 이어지면 보내지 않고, 같은 실패나 같은 남은 작업이 이어지면 처음 한 번만 보냅니다. 보내지 못한 알림은 상태 파일(`GCS_BUCKET_NAME` 버킷의 `SCHEDULED_SYNC_STATE_BLOB`)에 남겨 두었다가 다음 실행이 끝난 뒤 오래된 것부터 보냅니다(7일 또는 50개를 넘으면 오래된 것부터 버림). 실행 한 번의 전송이 30초를 넘으면 남은 알림은 다음 실행으로 넘깁니다. 웹훅이 없으면 보관만 합니다. 로컬 모드에는 상태 파일이 없어, 웹훅이 있을 때 그 실행의 알림만 바로 보냅니다. `dry_run`과 `409`는 알림을 만들지 않습니다.
- **`notify` 값** (응답과 로그): `sent`(모두 보냄), `stored`(보관 중인 알림이 있음), `none`(보낼 알림 없음), `failed`(상태 파일을 읽거나 쓰지 못함. 로컬 모드에서는 보내지 못함), `off`(알림 처리를 하지 않음). 알림에 문제가 생겨도 동기화 결과와 HTTP 상태는 바뀌지 않습니다.
- **서버 설정**: Cloud Run에 `SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT`(스케줄러 계정)와 `SCHEDULED_SYNC_OIDC_AUDIENCE`(Cloud Run 서비스 주소)가 둘 다 있어야 스케줄러 호출을 받아들입니다. 없으면 `401`입니다. `apply`는 넣어야 할 값을 출력만 하고 Cloud Run 설정은 바꾸지 않습니다.
- **지금 실행**: 멈춘 작업은 Cloud Scheduler가 `run`을 거절합니다. `resume` → `run` → `pause` 순서로 합니다.
- **멈추기**: `pause`는 두 작업을 모두 멈춥니다. 작업만 멈추므로 다시 배포할 필요가 없습니다. `apply`로 값을 고쳐도 멈춘 작업은 멈춘 채로 남습니다. **보관 기간 롤링(4.9) 전에는 `pause`, 끝나면 `resume`** 하세요. 롤링과 동기화는 같은 잠금을 쓰고, 미리보기와 실행 사이에 예약 동기화가 끼어들면 계획이 달라져 롤링이 거부될 수 있습니다.
- 변경 명령(`apply`·`pause`·`resume`·`run`)은 확인을 묻고, 비대화식 실행에는 `-y`가 필요합니다. 종료 코드: `0` 완료·출력만·취소, `2` 인자·환경 오류, `3` Cloud Scheduler `gcloud` 명령 실패.
- 환경변수 `SCHEDULER_JOB`, `SCHEDULER_LOCATION`, `SCHEDULER_SA`, `PROD_API_URL`, `GCP_PROJECT`로 대상을 바꿀 수 있습니다 (`-h` 참고).

### 4.12 일간 트렌드 브리핑 파일로 저장 (`scripts/briefing_export.sh`)

로컬 DB로 과거 날짜의 일간 트렌드 브리핑을 만들어 md와 html 파일로 저장합니다. 이슈를 고르는 방법은 화면의 트렌드 브리핑과 같습니다(그날과 전날 이틀, 이슈 최대 7개). DB는 읽기만 하고 Gemini는 호출하지 않습니다 (`python -m app.cli.briefing_export_cli`).

```bash
scripts/briefing_export.sh --date 2026-12-15                     # 하루
scripts/briefing_export.sh --from 2026-12-01 --to 2026-12-15     # 기간(날짜마다 파일)
scripts/briefing_export.sh                                       # DB의 가장 최근 날짜
scripts/briefing_export.sh --date 2026-12-15 --format html       # md | html | md,html(기본)
```

- **저장 위치**: `data/briefing/briefing_daily_<날짜>.md`, `.html`. 같은 날짜로 다시 실행하면 덮어씁니다. `data/`는 git에서 제외되어 있습니다. `--output-dir DIR`로 바꿀 수 있고, 상대 경로는 명령을 실행한 폴더 기준입니다.
- **요약**: 대표 글에 저장된 AI 요약이 있으면 글 아래에 함께 나옵니다(글마다 5줄, 줄마다 300자까지). 요약이 없는 글은 제목만 나옵니다. 텔레그램 요약은 2026-11-07 글부터 있습니다. 수집할 때 만든 요약을 그대로 옮기므로 틀린 내용이 있을 수 있습니다.
- **건너뛰는 날짜**: 여러 출처가 함께 다룬 이슈가 없는 날과, DB의 첫 글 날짜보다 앞이거나 마지막 글 날짜보다 뒤인 날은 파일을 만들지 않고 이유를 stderr로 알립니다. 최신 날짜가 필요하면 먼저 `scripts/pull_prod_db.sh`를 돌리세요. DB의 첫 글 날짜는 전날 글이 없어 하루치로만 만들고, 마지막 글 날짜는 하루치가 다 모이지 않았을 수 있습니다.
- **화면과 다를 수 있음**: 지금 DB로 다시 계산하므로 나중에 수집된 글이 들어갑니다. 읽을 DB는 `DB_PATH`(기본 `data/news_search.db`)이고 `--db PATH`로 바꿀 수 있습니다. DB 파일은 바꾸지 않지만 옆에 빈 `-wal`과 `-shm` 파일이 생길 수 있습니다.
- 종료 코드: `0` 하루 이상 저장, `2` 인자 오류·DB를 읽을 수 없음·저장 실패, `3` 저장한 날이 없음.

---

## 5. REST API 요약

Base URL: 로컬 `http://localhost:8080`, 배포 `https://<firebase-domain>` (Swagger UI: `/docs`)

| 메서드 | 경로 | 설명 | 인증 헤더 (설정 시) |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | 상태, 저장소 모드, 유형별 색인·임베딩 건수, 마지막 동기화 시각 | 없음 |
| `GET` | `/api/v1/search` | 통합·뉴스·X·텔레그램 키워드 검색 + 패싯 집계 | `X-Access-Token` |
| `GET` | `/api/v1/contents/{id}` | 단건 상세 (뉴스 전문 / 번역+영문 원문+이미지 / 텔레그램 전문+조회수) | `X-Access-Token` |
| `GET` | `/api/v1/contents/{id}/similar` | 다른 출처의 관련 글 최대 `limit`(1~10, 기본 6)개. 저장된 임베딩만 사용(Gemini 호출 없음). `status`: `ok`·`too_short`·`no_embedding`·`unavailable`(동기화 중·캐시 불가)·`disabled`(`SIMILAR_CONTENTS_ENABLED=false`) | `X-Access-Token` |
| `GET` | `/api/v1/briefing` | 트렌드 브리핑: 최근 이틀(`period=daily`, 기본)·7일(`weekly`)에 출처 3곳 이상이 함께 다룬 이슈 최대 `limit`(1~10, 기본 7)개와 대표 글. 저장된 임베딩만 사용(Gemini 호출 없음). `date`(`YYYY-MM-DD`)를 비우면 최신 날짜 기준. `status`: `ok`·`empty`·`unavailable`(동기화 중·캐시 불가)·`disabled` | `X-Access-Token` |
| `POST` | `/api/v1/briefing/summary` | 브리핑 이슈 하나(`key`)의 제목·핵심·출처 종류별 시각 요약(Gemini 생성 1회, 서버 메모리에 캐시). `status`: `ok`·`stale`(이슈가 바뀜)·`unavailable`·`failed`·`disabled` | `X-Access-Token` |
| `GET` | `/api/v1/stats` | 유형별 총계, 매체·X 사용자·텔레그램 채널·섹션별 건수, 날짜 범위, 보관 기간(`retention`: 하한일·개월 수·마지막 롤링, 없으면 `null`) | `X-Access-Token` |
| `POST` | `/api/v1/rag/ask` | 하이브리드 RAG 분석 답변 + 근거 발췌 + 실제 원문 URL (`stream: true` 시 SSE) | `X-Access-Token` |
| `POST` | `/api/v1/sync` | 로컬/GCS 증분 동기화(+임베딩·스냅샷 업로드). 응답 `skipped_retention`·`retention_floor` | `X-Access-Token` + `X-Sync-Token` |
| `POST` | `/api/v1/sync/scheduled` | 예약 동기화(4.11절). 한국 시간 오늘에서 `lookback_days`일 전(0~14, 기본 3)부터 오늘까지의 폴더를 증분 동기화하고 임베딩·스냅샷 업로드까지 한 번 실행. 본문 생략 가능. `status`: `ok`·`partial`·`error`·`preview` | OIDC(스케줄러 계정) 또는 `X-Access-Token` + `X-Sync-Token` |
| `POST` | `/api/v1/retention/roll` | 보관 기간 롤링(4.9절). `dry_run` 기본 `true`, 실행은 `expected_floor`·`expected_rows` 필수. `cloud_run_snapshot` 모드 전용 | `X-Access-Token` + `X-Sync-Token` |

- `APP_ACCESS_TOKEN`이 설정되면 `/health`를 제외한 모든 API에 `X-Access-Token`(또는 `Authorization: Bearer <token>`)이 필요합니다.
- `SYNC_API_TOKEN`이 설정되면 `/sync`·`/sync/scheduled`·`/retention/roll`에 `X-Sync-Token`이 추가로 필요합니다(`/sync/scheduled`는 스케줄러 계정의 OIDC 토큰이면 두 토큰 없이 됩니다). 둘 다 비어 있으면 인증을 하지 않습니다.

**검색 주요 파라미터** (`GET /api/v1/search`)

| 파라미터 | 기본값 | 설명 |
| --- | --- | --- |
| `q` | `""` | 검색어 (공백 = AND). 비우면 필터 조건 내 최신 목록 |
| `source_type` | `all` | `news`, `twitter`, `telegram` (쉼표로 복수 지정) |
| `media` / `twitter_user` / `telegram_channel` | `all` | 세부 출처 (`zdnet,thelec,etnews` / `SemiAnalysis_` / `bumgore,d_ticker`, `@`·대소문자 무관) |
| `category` | `all` | 뉴스 섹션 (`반도체`, `컴퓨팅`, `자동차`, `배터리`, `전자`, `SW`, `IT`) |
| `date_from` / `date_to` | — | 발행일 범위 (`YYYY-MM-DD`, UTC 날짜. 2026년까지 수집한 뉴스의 발행일만 한국 날짜) |
| `has_summary` / `expand_synonyms` | `false` / `true` | AI 요약 보유 항목만 / 한·영 동의어 확장 |
| `has_images` | `false` | X 글 가운데 첨부 이미지가 있는 글만 (뉴스·텔레그램 글은 거르지 않음) |
| `sort` | 자동 | `relevance`(검색어 있을 때) · `latest`(없을 때) · `oldest` · `views`(조회수순) · `forwards`(공유수순, 텔레그램 전용) |
| `page` / `size` | `1` / `20` | 페이지 (size 최대 100) |

```bash
curl -s localhost:8080/api/v1/health
curl -s 'localhost:8080/api/v1/search?q=HBM&source_type=news,telegram&size=5'
curl -s localhost:8080/api/v1/contents/512
curl -s localhost:8080/api/v1/stats

# RAG (SSE 스트리밍: references → delta… → done | error 이벤트)
curl -N -X POST localhost:8080/api/v1/rag/ask -H 'Content-Type: application/json' \
  -d '{"question": "DRAM 가격 추이 및 분석", "telegram_channel": "all", "top_k": 12, "stream": true}'

# 동기화 (토큰 설정 시 헤더 추가)
curl -X POST localhost:8080/api/v1/sync -H 'Content-Type: application/json' \
  -H "X-Access-Token: $APP_ACCESS_TOKEN" -H "X-Sync-Token: $SYNC_API_TOKEN" \
  -d '{"source": "gcs", "scope": "telegram", "date_from": "2026-11-28", "embed": true, "max_embed": 2000}'
```

`POST /api/v1/rag/ask` 요청 필드: `question`(1~500자), 검색과 같은 출처·기간 필터, `top_k`(1~25, 기본 12), `stream`. 비스트리밍 응답은 `answer`, `references[]`(`ref_index`, `cited`, `title`, `url`, `source_label`, `published_date`, `relevant_text` …), `expanded_keywords`, `model`, `elapsed_ms`를 반환합니다. Gemini 키가 없으면 `503`(SSE는 `error` 이벤트)을 반환합니다.

**후속 질문(멀티턴)**: 요청에 `conversation`을 붙이면 앞 답변의 근거 번호를 이어 쓰는 후속 질문이 됩니다. 서버는 대화를 저장하지 않으므로 클라이언트가 매번 `turns[]`(앞 턴의 `question`, `answer` 앞부분, 그 턴에 보인 `ref_indices`, 인용한 `cited`), 번호표 `references[]`(`{"ref_index", "id"}`, 지금까지 화면에 나간 번호 → 문서 ID), `mode`(`auto`·`reanalyze`·`search`), `suggest`를 보냅니다. 첫 질문은 `{"turns": []}`로 보냅니다. 한 번 나간 번호는 대화 끝까지 같은 문서를 가리키고, 새로 찾은 문서는 번호표 최대값 다음 번호를 받습니다. 제목·URL·발췌는 항상 서버 DB 값입니다. 응답은 `references` 이벤트(JSON 응답은 본문)에 `conversation` 메아리(`turn`, 실제 `mode`·`mode_reason`, 이번 턴 `ref_indices`, `new_ref_indices`, `missing_ref_indices`, `dropped_ref_indices`, `max_turns`, `suggest`)를 싣고, `done` 뒤에 추천 후속 질문 `suggestions` 이벤트(`{"questions": [...]}`, 최대 3개, JSON은 `suggested_questions`)를 보냅니다. `conversation`이 없는 요청은 이전과 똑같이 동작합니다. 설정: `RAG_FOLLOWUP_ENABLED`(기본 `true`, `false`면 `conversation`을 무시), `RAG_FOLLOWUP_MAX_TURNS`(첫 질문 포함 턴 한도, 기본 5, 2~8), `RAG_FOLLOWUP_MAX_DOCS`(후속 턴 근거 문서 상한, 기본 20, 12~40), `RAG_FOLLOWUP_SUGGESTIONS_ENABLED`(추천 질문 생성, 기본 `true`, 켜면 `conversation`이 있는 답변마다 작은 생성 호출 1회가 더해짐).

**비교 분석(F1-2)**: 요청에 `"compare": {}`를 붙이면 질문이 비교형인지 규칙으로 감지합니다(모델 호출 없음). 감지 규칙은 세 가지입니다: `vs`·`versus`·`대` 연결어(`엔비디아 블랙웰 vs 구글 TPU 성능 비교`), `A와 B` 꼴 + `비교`·`차이`(`삼성전자와 SK하이닉스의 HBM4 경쟁력 비교`), 동의어 사전에서 같은 분류인 낱말 2~3개 + `비교`·`차이`(`삼성전자 SK하이닉스 HBM4 경쟁력 비교`). `대`와 `A와 B` 꼴은 바로 앞뒤 낱말이 사전에 있거나 영문자·숫자를 포함할 때만 비교로 보고, `대`는 앞 낱말이 `30`·`$30`·`약30`처럼 숫자나 수량이면 연결어로 보지 않습니다(`TC본더 30 대 수주`. `제미나이3` 같은 이름은 괜찮습니다). `A와 B와 C`는 대상 3개로 잡습니다. `A와 B, C`처럼 쉼표로 덧붙인 이름은 대상으로 잡지 않으므로 `A, B, C 비교`(사전에서 같은 분류인 낱말)나 `A vs B vs C`로 쓰면 됩니다. 기간 표현끼리의 비교(`3분기 vs 4분기`)는 적용하지 않습니다. 비교형이면 대상별 검색과 질문 전체 검색(공통 묶음)을 따로 돌려 근거 문서를 나누고(대상은 최대 3개), 표·공통점·차이점·시사점으로 답하게 합니다. 대상 묶음은 `top_k`를 묶음 수로 나눈 몫을(나누어떨어지지 않으면 앞 묶음부터 1건씩 더), 공통 묶음은 그 몫에 4건을 더해 받습니다. `top_k` 12면 대상 2개는 4 · 4 · 8, 대상 3개는 3 · 3 · 3 · 7로 모두 16건입니다. 그래서 비교가 적용된 응답의 `references`는 `top_k`보다 많을 수 있습니다. 비교 답변 뒤의 후속 질문도 근거 문서 상한(`RAG_FOLLOWUP_MAX_DOCS`, 기본 20)을 그대로 따르므로, 16건을 모두 인용한 답변 뒤에 새로 검색하는 후속 질문에는 새 문서가 4건까지만 들어옵니다. 한 묶음의 문서가 모자라면 다른 묶음이 채웁니다. 임베딩 API 호출은 그대로 1회입니다. 응답은 `references` 이벤트(JSON 응답은 본문)에 `comparison` 메아리(`applied`, `kind`, `reason`, `groups[]`의 `key`(`A`·`B`·`C`·`joint`)·`name`·`query`·`ref_indices`·`found`)를 싣습니다. 비교형이 아니면 일반 분석으로 답하고 `applied: false`와 사유 `reason`만 알립니다. 후속 질문에는 적용하지 않습니다(`reason: "followup_turn"`). `compare`가 없는 요청은 이전과 똑같이 동작합니다. 설정: `RAG_COMPARE_ENABLED`(기본 `true`, `false`면 `compare`를 무시), `RAG_COMPARE_JOINT_EXTRA_DOCS`(공통 묶음에 더하는 문서 수, 기본 4, 0~8, `0`이면 예전 배분 4 · 4 · 4).

**트렌드 브리핑(F1-3)**: 기간 안 글의 저장된 임베딩을 서로 다른 출처끼리 비교해 이슈로 묶고, 출처 수가 많은 순으로 보여 줍니다. 이슈마다 대표 글을 출처 종류별 최대 3개(`docs[]`, 번호 `number`) 싣고, 요약은 이 대표 글만 근거로 만들며 `[n]`은 그 번호입니다. 요약 요청은 브리핑 응답의 `period`·`date`와 이슈의 `key`(대표 글과 그 번호 순서로 정해짐)를 그대로 보냅니다(`{"period": "daily", "date": "2026-12-23", "key": "8b3f3b4fe910"}`). 결과는 DB에 저장하지 않으므로 서버가 다시 뜨면 요약을 새로 생성합니다. 설정: `BRIEFING_ENABLED`(기본 `true`, `false`면 두 API 모두 `disabled`), `BRIEFING_SUMMARY_ENABLED`(기본 `false`. `true`로 켜면 브리핑을 열 때 이슈마다 Gemini 요약을 생성하고, 꺼 두면 이슈 목록과 대표 글만 보임).

**Markdown 내보내기(F1-4)**: AI 분석 답변 카드 아래 `Markdown 복사`·`.md 내려받기`는 본문 끝에 `## 참고 출처`(답변이 인용한 문서만, `- [n] [출처] 제목 (KST 날짜) - <URL>`)를 붙인 문서를 만듭니다. 질문이 2개 이상이면 대화 아래 `대화 전체 내보내기`로 모든 질문·답변과 합친 참고 출처를 한 파일에 담습니다. 브라우저 안에서만 만들며 서버를 부르지 않습니다.

**텔레그램 AI 요약(I3-2)**: 수집 JSON의 `summary`(URL을 뺀 본문 700자 이상 글의 3줄 요약)를 뉴스·X 요약과 같은 `summary` 컬럼에 저장합니다. 텔레그램은 파일 값을 그대로 따르므로 파일의 `summary`가 `null`이거나 없으면 DB 요약도 지워집니다(뉴스·X는 파일에 요약이 없으면 기존 값 유지). 날짜를 복원하는 아카이브 글은 요약을 쓰지 않습니다. 요약은 카드·상세 화면, `AI 요약 있는 항목만` 필터, 키워드 검색, 임베딩에 들어가고, RAG 프롬프트에는 텔레그램 근거에도 `AI 요약:` 줄이 붙습니다. `RAG_TELEGRAM_SUMMARY_ENABLED=false`(기본 `true`)면 텔레그램 근거의 그 줄만 빠집니다(화면·검색은 그대로).

---

## 6. Docker Compose 실행

`docker-compose.yml`은 `backend`(FastAPI, 컨테이너 `8080`)와 `frontend`(nginx, 컨테이너 `80`)를 묶어 실행합니다. 프론트엔드 nginx가 `/api/`(REST + SSE)를 `http://backend:8080`으로 중계하므로 브라우저는 `http://localhost:5173` 하나만 열면 됩니다.

```bash
docker compose up --build -d              # 빌드 + 백그라운드 기동 (backend healthy 후 frontend 시작)
docker compose ps                         # 상태 / 헬스체크 확인
docker compose logs -f backend            # 로그 (frontend 도 동일)
docker compose down                       # 종료 + 컨테이너·네트워크 정리 (./data 의 DB 는 유지)

API_PORT=18080 WEB_PORT=15173 docker compose up -d   # 호스트 포트 변경
```

- **DB**: 호스트 `./data`를 `/app/data`에 마운트해 로컬 개발과 **같은 `news_search.db`** 를 사용합니다 (`STORAGE_MODE=local`).
  엔트리포인트가 `./data` 디렉토리 **소유자 UID/GID로 권한을 낮춰** 실행하므로 `-wal`/`-shm` 파일이 root 소유로 남지 않습니다.
- **환경변수**: `GEMINI_API_KEY`, `GEMINI_EMBEDDING_MODEL`, `GEMINI_RAG_MODEL`, `GEMINI_RAG_MAX_OUTPUT_TOKENS`, `GEMINI_RAG_THINKING_LEVEL`, `GCS_*`, `SYNC_API_TOKEN`, `APP_ACCESS_TOKEN`, `CORS_ORIGINS`는 셸 또는 루트 `.env`의 값을 그대로 넘기며, 없으면 `config.py` 기본값을 씁니다.
  컨테이너에서는 `~/tech_news_summary_mcp/config.json` 키 폴백을 쓸 수 없으므로 RAG를 쓰려면 `GEMINI_API_KEY`를 설정하세요.
- **로컬 수집 폴더 / GCS 인증 (선택)**: `docker-compose.yml`의 `volumes` 주석을 해제하면 수집 폴더(읽기 전용)와 gcloud ADC 자격증명을 마운트할 수 있습니다. 마운트하지 않아도 기동에는 문제가 없습니다.
- **컨테이너에서 CLI 동기화**: 엔트리포인트(권한 하향)를 거치도록 `run`을 사용하세요.
  ```bash
  docker compose run --rm --no-deps backend python -m app.ingestion --source gcs --embed --max-embed 1000
  ```
