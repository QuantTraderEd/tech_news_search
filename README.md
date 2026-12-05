# Tech News · X · Telegram 통합 검색 & 하이브리드 RAG

국내 테크 뉴스, 글로벌 반도체·AI 인플루언서의 X(트위터) 게시글, 텔레그램 리서치 채널 분석 글을 **하나의 SQLite 검색 DB로 통합 색인**하고, 키워드 검색과 **근거 기반 AI 분석 질의(하이브리드 RAG)** 를 제공하는 개인용 웹 애플리케이션입니다.

- 백엔드: `backend/` — Python 3.12 · FastAPI REST/SSE API (`:8080`)
- 프론트엔드: `frontend/` — React 18 · TypeScript · Vite · Tailwind CSS SPA (`:5173`)
- 배포: Firebase Hosting(정적 SPA) + Cloud Run 서울 리전(`min=0, max=1`) + GCS 압축 DB 스냅샷

> 상세 설계는 [`doc/DEV_PLAN_NEWS_SEARCH_WEB_20261204.md`](doc/DEV_PLAN_NEWS_SEARCH_WEB_20261204.md)를 참고하세요.

---

## 목차

1. [프로젝트 개요 및 핵심 특징](#1-프로젝트-개요-및-핵심-특징)
2. [아키텍처 및 디렉토리 구조](#2-아키텍처-및-디렉토리-구조)
3. [빠른 시작 (로컬 개발)](#3-빠른-시작-로컬-개발)
4. [데이터 동기화 및 수동 텔레그램 업로드 연동](#4-데이터-동기화-및-수동-텔레그램-업로드-연동)
5. [REST API 요약](#5-rest-api-요약)
6. [Docker Compose 실행](#6-docker-compose-실행)
7. [개인용 GCP 비용 최적화 배포](#7-개인용-gcp-비용-최적화-배포)
8. [테스트 및 빌드 검증](#8-테스트-및-빌드-검증)

---

## 1. 프로젝트 개요 및 핵심 특징

기존 수집 프로젝트를 **수정하지 않고** 그 결과물(JSON)을 읽어 통합 색인합니다.

| 원천 | 수집 프로젝트 | 대상 |
| --- | --- | --- |
| 뉴스 | `~/tech_news_summary_mcp` (자동 배치) | ZDNet Korea · 디일렉 · 전자신문 **3개 매체**, 10개 섹션 원문 + AI 3줄 요약 |
| X(트위터) | `~/tech_news_summary_mcp` (자동 배치) | 반도체·AI 애널리스트/인플루언서 **28개 계정**(1차 16 + 2차 12) 원문 + 한국어 번역·요약 |
| 텔레그램 | `~/tech_news_telegram` (수동·비정기 실행) | 테크·반도체·해외증시 리서치 **8개 채널** 메시지 전문 + 조회수·공유수 |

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
│   │   ├── db/                   # connection.py, schema.sql, snapshot.py (GCS 스냅샷)
│   │   ├── ingestion/            # normalizer, local_loader, gcs_loader, sync_service (+ CLI),
│   │   │                         # telegram_archive(+_cli, _overrides/) 채널 이관 아카이브 일자 보정
│   │   ├── search/               # repository.py (이중 FTS5·패싯·통계), synonyms.py
│   │   └── rag/                  # embedder.py, retriever.py (RRF), service.py (인용·URL 매핑·SSE)
│   ├── tests/                    # pytest (정제·동기화·스냅샷·검색·RAG·API·배포 설정)
│   ├── requirements.txt
│   ├── Dockerfile                # python:3.12-slim, WORKDIR /app/backend → PROJECT_ROOT=/app
│   ├── docker-entrypoint.sh      # DB 디렉토리 소유자 권한으로 실행 (root 소유 파일 방지)
│   ├── .dockerignore / .gcloudignore
│   └── cloudbuild.yml            # Cloud Build(트리거: main push) → Artifact Registry → Cloud Run(asia-northeast3)
├── frontend/                     # 독립 프론트엔드 (React + TypeScript + Vite + Tailwind)
│   ├── src/                      # components/, hooks/, api/, utils/, types/
│   ├── vite.config.ts            # 개발 서버 :5173 + /api 프록시, Vitest 설정
│   ├── nginx.conf                # 컨테이너용 SPA 서빙 + /api/ (SSE) 프록시 템플릿
│   └── Dockerfile                # node:22 빌드 → nginx 런타임
├── scripts/
│   ├── run_api.sh                # 백엔드 단독 실행 (:8080)
│   ├── run_web.sh                # 프론트엔드 단독 실행 (:5173)
│   ├── run_dev.sh                # 백엔드 + 프론트엔드 동시 실행
│   ├── stop_dev.sh               # 실행 중인 개발 서버 종료
│   ├── sync_data.sh              # 로컬/GCS 증분 동기화 & 임베딩 CLI
│   └── telegram_archive.sh       # 텔레그램 채널 이관 아카이브 일자 보정 도구 (scan / build-overrides / reindex)
├── data/                         # SQLite DB (news_search.db, .gitignore)
├── doc/                          # 개발 계획서
├── docker-compose.yml            # 로컬 통합 컨테이너 (backend + frontend)
├── firebase.json                 # Firebase Hosting + /api/** → Cloud Run 리라이트
├── .env.example                  # 환경변수 예시
└── README.md
```

---

## 3. 빠른 시작 (로컬 개발)

### 3.1 사전 요구사항

- Python **3.12**, Node.js **22.12 이상**(npm 10+), (선택) Docker 24+ / Docker Compose v2
- (선택) GCS 동기화·배포용 `gcloud` CLI

### 3.2 설치

```bash
cd ~/tech_news_search

# 백엔드 가상환경 (scripts/*.sh 는 프로젝트 루트의 .venv 를 자동으로 사용)
python3.12 -m venv .venv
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
scripts/sync_data.sh                    # 로컬 summary_mcp + telegram 전체 색인
scripts/sync_data.sh --embed            # 색인 + 하이브리드 RAG용 임베딩 생성 (Gemini API 호출)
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

### 4.1 CLI (`scripts/sync_data.sh` = `python -m app.ingestion`)

```bash
scripts/sync_data.sh [--source local|gcs] [--scope all|news,twitter,telegram]
                     [--date-from YYYYMMDD] [--date-to YYYYMMDD] [--force]
                     [--embed] [--max-embed N] [--embed-batch-size 50] [--no-snapshot]
```

| 옵션 | 설명 |
| --- | --- |
| `--source local` (기본) | `MCP_LOCAL_DATA_DIR` + `TELEGRAM_LOCAL_DATA_DIR` 로컬 JSON을 스캔 |
| `--source gcs` | `gs://$GCS_BUCKET_NAME/$GCS_NEWS_DATA_PREFIX/{YYYYMMDD}/*.json` 스캔 (`gcloud auth application-default login` 필요) |
| `--scope` | `all` 또는 쉼표로 구분한 `news`, `twitter`, `telegram` |
| `--date-from` / `--date-to` | 대상 일자 범위 (`YYYYMMDD` 또는 `YYYY-MM-DD`) |
| `--force` | 지문이 같아도 다시 적재 (정제 규칙을 바꾼 뒤 재처리할 때) |
| `--embed` | 동기화 후 아직 임베딩되지 않았거나 본문이 바뀐 문서만 Gemini 768d 임베딩 생성 |
| `--max-embed N` | 이번 실행에서 임베딩할 최대 건수. 남은 건은 다음 `--embed` 실행에서 이어서 처리 |
| `--embed-batch-size` | Gemini API 1회 호출당 문서 수 (기본 50, 배치마다 즉시 커밋) |
| `--no-snapshot` | `cloud_run_snapshot` 모드에서도 GCS 스냅샷 업로드 생략 |

```bash
# 예) 최근 일주일 GCS 텔레그램만 증분 동기화 후 최대 2,000건 임베딩
scripts/sync_data.sh --source gcs --scope telegram --date-from 20261128 --embed --max-embed 2000
```

실행 결과는 JSON 요약(`scanned_files`, `skipped_files`, `processed_files`, `inserted_count`, `updated_count`, `embedded_count` …)으로 출력되며, 오류가 있으면 종료 코드 `1`을 반환합니다.

### 4.2 과거 일자에 수동 업로드된 텔레그램 파일 자동 감지 원리

1. 동기화는 일자 폴더 단위로 건너뛰지 않고, **파일마다** `file_key`(`local:<경로>` 또는 `gcs:news_data/20261020/telegram_bumgore_20261020.json`)와 지문을 계산합니다.
2. `synced_files`에 같은 `file_key`·같은 지문이 있으면 건너뛰고, **처음 보는 파일이거나 지문이 바뀐 파일만** 내려받아 정제·Upsert 합니다.
3. 따라서 뉴스·X가 이미 동기화된 `20261020` 폴더에 며칠 뒤 `tech_news_telegram`을 수동 실행해 `telegram_*_20261020.json`이 추가되거나 덮어써져도, **다음 동기화에서 그 파일만** 자동으로 반영됩니다.
4. 중복 레코드는 정규화된 `canonical_url` 기준으로 병합되며, 빈 텍스트(앨범 서브 이미지 등) 메시지는 색인에서 제외됩니다.
5. 대량 아카이브 파일(예: 단일 파일 7,600건+)도 본문·FTS5 색인은 수 초 안에 끝나고, 임베딩은 `--max-embed`로 나눠 처리할 수 있습니다 (429 응답 시 지수 백오프). 채널 이관으로 과거 글이 한 날짜에 몰린 경우의 게시일 보정은 4.4를 참고하세요.

> 권장 흐름: `tech_news_telegram` 스크립트 실행 → GCS 업로드 확인 → 웹 UI `[데이터 동기화]`에서 **GCS 증분 동기화** 1회 클릭.

### 4.3 웹 UI `[데이터 동기화]` 모달

상단 헤더의 `[데이터 동기화]` 버튼으로 엽니다.

- **원천 선택**: 로컬(`summary_mcp` + `telegram`) / GCS
- **범위·기간**: `전체 / 뉴스 / X / 텔레그램`, 시작·종료일
- **옵션**: 강제 재적재(`force`), 임베딩 생성(`embed`) + 최대 임베딩 수, 스냅샷 업로드(`cloud_run_snapshot` 모드에서만 동작)
- **토큰 설정**: 서버에 `APP_ACCESS_TOKEN` / `SYNC_API_TOKEN`이 설정된 경우 `X-Access-Token` / `X-Sync-Token` 값을 입력 (이 브라우저 `localStorage`에만 저장)
- 완료 후 신규·갱신·임베딩 건수가 표시되고 색인 현황 배지가 새로고침됩니다.

### 4.4 텔레그램 채널 이관 아카이브 일자 보정 (`scripts/telegram_archive.sh`)

채널이 막혀 새 채널로 옮기면서 과거 글을 한꺼번에 다시 올리면, 수집기는 그 글들을 모두 **재게시한 날짜**로 저장합니다. 예를 들어 `aethersemiconductor`는 2026-01-13 ~ 11-05 글 7,600여 건이 `20261106` 파일 하나에 들어 있었습니다. 재게시된 메시지 첫 줄에는 원래 날짜(KST)가 있으므로, `config.py`의 `TELEGRAM_ARCHIVE_MIGRATIONS`에 등록한 채널만 동기화할 때 아래처럼 보정합니다. 분석 근거는 [`doc/ANALYSIS_TELEGRAM_AETHER_ARCHIVE_DATE_20261205.md`](doc/ANALYSIS_TELEGRAM_AETHER_ARCHIVE_DATE_20261205.md)에 있습니다.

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

> `reindex`는 로컬 DB만 바꿉니다. Cloud Run에 반영하려면 7.2의 스냅샷 업로드를 다시 실행하세요.

---

## 5. REST API 요약

Base URL: 로컬 `http://localhost:8080`, 배포 `https://<firebase-domain>` (Swagger UI: `/docs`)

| 메서드 | 경로 | 설명 | 인증 헤더 (설정 시) |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | 상태, 저장소 모드, 유형별 색인·임베딩 건수, 마지막 동기화 시각 | 없음 |
| `GET` | `/api/v1/search` | 통합·뉴스·X·텔레그램 키워드 검색 + 패싯 집계 | `X-Access-Token` |
| `GET` | `/api/v1/contents/{id}` | 단건 상세 (뉴스 전문 / 번역+영문 원문+이미지 / 텔레그램 전문+조회수) | `X-Access-Token` |
| `GET` | `/api/v1/stats` | 유형별 총계, 매체·X 사용자·텔레그램 채널·섹션별 건수, 날짜 범위 | `X-Access-Token` |
| `POST` | `/api/v1/rag/ask` | 하이브리드 RAG 분석 답변 + 근거 발췌 + 실제 원문 URL (`stream: true` 시 SSE) | `X-Access-Token` |
| `POST` | `/api/v1/sync` | 로컬/GCS 증분 동기화(+임베딩·스냅샷 업로드) | `X-Access-Token` + `X-Sync-Token` |

- `APP_ACCESS_TOKEN`이 설정되면 `/health`를 제외한 모든 API에 `X-Access-Token`(또는 `Authorization: Bearer <token>`)이 필요합니다.
- `SYNC_API_TOKEN`이 설정되면 `/sync`에 `X-Sync-Token`이 추가로 필요합니다. 둘 다 비어 있으면 인증을 하지 않습니다.

**검색 주요 파라미터** (`GET /api/v1/search`)

| 파라미터 | 기본값 | 설명 |
| --- | --- | --- |
| `q` | `""` | 검색어 (공백 = AND). 비우면 필터 조건 내 최신 목록 |
| `source_type` | `all` | `news`, `twitter`, `telegram` (쉼표로 복수 지정) |
| `media` / `twitter_user` / `telegram_channel` | `all` | 세부 출처 (`zdnet,thelec,etnews` / `SemiAnalysis_` / `bumgore,d_ticker`, `@`·대소문자 무관) |
| `category` | `all` | 뉴스 섹션 (`반도체`, `컴퓨팅`, `자동차`, `배터리`, `전자`, `SW`, `IT`) |
| `date_from` / `date_to` | — | 발행일 범위 (`YYYY-MM-DD`) |
| `has_summary` / `expand_synonyms` | `false` / `true` | AI 요약 보유 항목만 / 한·영 동의어 확장 |
| `sort` | 자동 | `relevance`(검색어 있을 때) · `latest`(없을 때) · `oldest` |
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
- **환경변수**: `GEMINI_API_KEY`, `GEMINI_EMBEDDING_MODEL`, `GEMINI_RAG_MODEL`, `GCS_*`, `SYNC_API_TOKEN`, `APP_ACCESS_TOKEN`, `CORS_ORIGINS`는 셸 또는 루트 `.env`의 값을 그대로 넘기며, 없으면 `config.py` 기본값을 씁니다.
  컨테이너에서는 `~/tech_news_summary_mcp/config.json` 키 폴백을 쓸 수 없으므로 RAG를 쓰려면 `GEMINI_API_KEY`를 설정하세요.
- **로컬 수집 폴더 / GCS 인증 (선택)**: `docker-compose.yml`의 `volumes` 주석을 해제하면 수집 폴더(읽기 전용)와 gcloud ADC 자격증명을 마운트할 수 있습니다. 마운트하지 않아도 기동에는 문제가 없습니다.
- **컨테이너에서 CLI 동기화**: 엔트리포인트(권한 하향)를 거치도록 `run`을 사용하세요.
  ```bash
  docker compose run --rm --no-deps backend python -m app.ingestion --source gcs --embed --max-embed 1000
  ```

---

## 7. 개인용 GCP 비용 최적화 배포

| 구성 요소 | 선택 | 비용 포인트 |
| --- | --- | --- |
| 프론트엔드 | **Firebase Hosting** (`frontend/dist`) | 무료 CDN, `/api/**`는 Cloud Run으로 리라이트 |
| 백엔드 | **Cloud Run** 서울(`asia-northeast3`), `--min-instances=0 --max-instances=1 --cpu-boost --memory=1Gi --timeout=600` | 유휴 시 0대 → 과금 $0, 단일 인스턴스로 스냅샷 충돌 방지 |
| DB | 컨테이너 `/tmp`(메모리) SQLite + GCS `search_db/news_search.db.zst` | 검색 시 GCS 호출 0회, 같은 리전이라 Egress $0 |
| 이미지 | Artifact Registry `gar-pvt-pjt-repository` | Cleanup Policy로 오래된 이미지 자동 삭제 |

**동작 방식**: 콜드 스타트 때 GCS 스냅샷을 `/tmp/news_search.db`로 한 번 내려받아 압축을 풀고, 이후 검색은 모두 메모리에서 처리합니다. `POST /api/v1/sync`(웹 UI 동기화)를 실행하면 신규 파일만 색인·임베딩한 뒤 스냅샷을 GCS에 다시 업로드하므로, 인스턴스가 내려가도 데이터가 유지됩니다.

### 7.1 사전 준비 (최초 1회)

```bash
export PROJECT_ID="$(gcloud config get-value project)"
export PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# Cloud Run 런타임 전용 서비스 계정 생성 + 버킷에만 객체 읽기/쓰기 권한 부여 (스냅샷 다운로드·업로드)
gcloud iam service-accounts create sa-pvt-pjt-cloudrun-tnsearch \
  --display-name="sa-pvt-pjt-cloudrun-tnsearch"
gcloud storage buckets add-iam-policy-binding gs://gcs-private-pjt-data \
  --member="serviceAccount:sa-pvt-pjt-cloudrun-tnsearch@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role="roles/storage.objectUser"
```

> 빌드는 `tech_news_summary_mcp` 트리거와 같은 Cloud Build 서비스 계정 `sa-pvt-pjt-cloudbuild`로 실행합니다. 필요한 권한은 `roles/cloudbuild.builds.builder`(Artifact Registry 푸시), `roles/run.developer`(Cloud Run 배포), `roles/iam.serviceAccountUser`(런타임 SA로 배포)이며 이미 부여되어 있습니다. `roles/run.developer`는 IAM 정책을 바꿀 수 없으므로 공개 접근 설정은 7.3의 최초 1회 단계에서 직접 합니다.

### 7.2 초기 DB 스냅샷 업로드

로컬에서 동기화(+임베딩)를 마친 `data/news_search.db`를 일관된 백업 → zstd 압축 → GCS 업로드합니다. 로컬 DB에는 FTS 최적화와 WAL 체크포인트만 수행하며 데이터는 바뀌지 않습니다.

```bash
gcloud auth application-default login     # 로컬 ADC 인증 (최초 1회)

cd backend
../.venv/bin/python -c "from app.db.snapshot import SnapshotManager; print(SnapshotManager().upload_snapshot(force=True))"
cd ..
# → gs://gcs-private-pjt-data/search_db/news_search.db.zst

gcloud storage ls -l gs://gcs-private-pjt-data/search_db/
```

> 배포 이후에는 Cloud Run 쪽 동기화가 스냅샷을 갱신합니다. 로컬 DB로 다시 덮어쓰면 Cloud Run에서만 동기화한 내용이 사라지므로, 스냅샷 원본은 한쪽으로 정해 운영하세요.

### 7.3 백엔드 배포 (Cloud Build → Artifact Registry → Cloud Run)

#### 자동 배포: Cloud Build 트리거 (GitHub `main` push)

`tech_news_summary_mcp`의 `trigger-tech-news-summary-mcp`와 같은 방식(1세대 GitHub App 연결, `asia-northeast3`, `sa-pvt-pjt-cloudbuild`)입니다. `main`에 `backend/**` 변경이 push 되면 `backend/cloudbuild.yml`로 빌드·배포합니다. 테스트(`backend/tests/**`, `backend/pytest.ini`)나 `*.md`만 바뀐 push는 무시합니다.

1. **저장소 연결 (최초 1회, 콘솔)**: [Cloud Build > 트리거 > 저장소 연결](https://console.cloud.google.com/cloud-build/triggers;region=asia-northeast3/connect)에서 리전 `asia-northeast3`, 소스 **GitHub (Cloud Build GitHub 앱)**을 고르고 `QuantTraderEd/tech_news_search`를 연결합니다. GitHub 앱을 "선택한 저장소만"으로 설치했다면 GitHub 설정 > Applications > Google Cloud Build에서 이 저장소를 추가하세요.
2. **트리거 생성 (최초 1회)**:

   ```bash
   gcloud builds triggers create github \
     --name=trigger-tech-news-search-api \
     --region=asia-northeast3 \
     --description="tech_news_search backend -> Artifact Registry -> Cloud Run(tech-news-search-api)" \
     --repo-owner=QuantTraderEd --repo-name=tech_news_search \
     --branch-pattern='^main$' \
     --build-config=backend/cloudbuild.yml \
     --included-files='backend/**' \
     --ignored-files='backend/tests/**,backend/pytest.ini,**/*.md' \
     --service-account="projects/${PROJECT_ID}/serviceAccounts/sa-pvt-pjt-cloudbuild@${PROJECT_ID}.iam.gserviceaccount.com"

   # push 없이 바로 실행하려면
   gcloud builds triggers run trigger-tech-news-search-api --region=asia-northeast3 --branch=main
   ```

3. **공개 접근 허용 (서비스 최초 생성 후 1회)**: 빌드 SA는 IAM 정책을 바꿀 수 없어 `cloudbuild.yml`에 `--allow-unauthenticated`를 넣지 않았습니다. 첫 배포로 서비스가 생긴 뒤 한 번만 실행하면, 이후 재배포에도 유지됩니다. 실제 보호는 7.4의 `APP_ACCESS_TOKEN` / `SYNC_API_TOKEN`이 맡습니다.

   ```bash
   gcloud run services add-iam-policy-binding tech-news-search-api --region=asia-northeast3 \
     --member=allUsers --role=roles/run.invoker
   ```

#### 수동 배포: `gcloud builds submit`

```bash
# 프로젝트 루트에서 (루트 .gitignore 기준으로 data/, node_modules/, .env 등은 업로드되지 않음)
gcloud builds submit --config=backend/cloudbuild.yml .

# 또는 backend/ 에서 (backend/.gcloudignore 적용)
cd backend && gcloud builds submit --config=cloudbuild.yml .
```

- 이미지: `asia-northeast3-docker.pkg.dev/$PROJECT_ID/gar-pvt-pjt-repository/tech-news-search-api:latest`
- 기본 substitutions(`_REPO_NAME`, `_IMAGE_NAME`, `_CLOUD_RUN_SERVICE_NAME`, `_CLOUD_RUN_REGION`, `_CLOUD_RUN_SERVICE_ACCOUNT`, `_GCS_BUCKET_NAME`, `_GCS_NEWS_DATA_PREFIX`, `_GCS_SNAPSHOT_BLOB`)는 `--substitutions=_GCS_SNAPSHOT_BLOB=search_db/news_search.db.gz` 처럼 바꿀 수 있습니다.
- 배포 단계는 `--update-env-vars`로 `STORAGE_MODE=cloud_run_snapshot`과 `GCS_*`만 갱신하므로, 아래에서 등록한 **Gemini 키·토큰은 재배포해도 지워지지 않습니다.**
- DB가 커지면(장기 누적) `backend/cloudbuild.yml`의 `--memory=1Gi`를 `2Gi`로 올리세요.

### 7.4 Gemini 키·접근 토큰 등록 (최초 1회)

```bash
read -rsp 'GEMINI_API_KEY: ' GEMINI_API_KEY; echo
APP_ACCESS_TOKEN="$(openssl rand -hex 24)"
SYNC_API_TOKEN="$(openssl rand -hex 24)"

gcloud run services update tech-news-search-api --region=asia-northeast3 \
  --update-env-vars="GEMINI_API_KEY=${GEMINI_API_KEY},APP_ACCESS_TOKEN=${APP_ACCESS_TOKEN},SYNC_API_TOKEN=${SYNC_API_TOKEN}"

echo "APP_ACCESS_TOKEN=${APP_ACCESS_TOKEN}"   # 웹 UI [데이터 동기화] > 토큰 설정에 입력
echo "SYNC_API_TOKEN=${SYNC_API_TOKEN}"
```

> Secret Manager를 쓰려면 `--update-secrets=GEMINI_API_KEY=gemini-api-key:latest`를 사용하고, 런타임 서비스 계정에 `roles/secretmanager.secretAccessor`를 부여하세요.

### 7.5 프론트엔드 배포 (Firebase Hosting)

GCP 프로젝트에 Firebase를 추가한 뒤 실행합니다.

```bash
npm install -g firebase-tools      # 또는 npx firebase-tools@latest <명령>
firebase login
firebase use --add "$PROJECT_ID"   # .firebaserc 생성

(cd frontend && npm ci && npm run build)   # VITE_API_BASE_URL 은 비워 둠 → 상대 경로 /api/v1
firebase deploy --only hosting
```

`firebase.json`은 `/api/**` → Cloud Run `tech-news-search-api`(asia-northeast3) 리라이트를 SPA 폴백(`** → /index.html`)보다 **먼저** 적용합니다. 해시 파일명인 `/assets/**`는 1년 `immutable` 캐시, `/index.html`은 `no-cache`로 배포 직후 바로 새 버전이 반영됩니다.

> **Firebase Hosting 경유 요청은 60초 제한**이 있습니다. 대량 임베딩처럼 오래 걸리는 동기화는 `max_embed`로 나눠 실행하거나, Cloud Run URL(`gcloud run services describe tech-news-search-api --region=asia-northeast3 --format='value(status.url)'`)로 직접 호출하세요 (Cloud Run 자체 제한은 600초). RAG 스트리밍이 끊기거나 한 번에 표시된다면 `VITE_API_BASE_URL=<Cloud Run URL>`로 빌드하고 Cloud Run에 `CORS_ORIGINS=https://<project>.web.app`을 등록해 직접 연결할 수 있습니다.

### 7.6 Artifact Registry 정리 정책

`latest` 태그로 재배포할 때마다 이전 이미지는 태그가 없는 상태로 남습니다. 정리 정책으로 최근 버전만 유지하세요. 이 저장소는 다른 서비스(`tech-news-summarize`)와 함께 쓰므로 **dry-run으로 먼저 확인**하세요.

```bash
cat > /tmp/ar-cleanup-policy.json <<'EOF'
[
  {"name": "keep-recent-3", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 3}},
  {"name": "delete-untagged-7d", "action": {"type": "Delete"}, "condition": {"tagState": "untagged", "olderThan": "7d"}}
]
EOF

gcloud artifacts repositories set-cleanup-policies gar-pvt-pjt-repository \
  --project="$PROJECT_ID" --location=asia-northeast3 \
  --policy=/tmp/ar-cleanup-policy.json --dry-run     # 확인 후 --no-dry-run 으로 적용
```

---

## 8. 테스트 및 빌드 검증

```bash
# 1) 백엔드 전체 테스트 (Gemini·GCS 는 Mock/Fake 로 격리 — 네트워크·과금 없음)
cd backend && ../.venv/bin/pytest -v && cd ..

# 2) 프론트엔드 타입 체크 · 단위 테스트 · 프로덕션 빌드
(cd frontend && npx tsc --noEmit && npx vitest run && npm run build)

# 3) 배포 설정 · 컨테이너 검증
docker compose config -q
docker compose build
API_PORT=18080 WEB_PORT=15173 docker compose -p tech_news_search_verify up -d
curl -s http://127.0.0.1:15173/api/v1/health
curl -s 'http://127.0.0.1:15173/api/v1/search?q=HBM&size=3'
docker compose -p tech_news_search_verify down
```

| 테스트 파일 | 검증 내용 |
| --- | --- |
| `test_normalizer.py` | 뉴스·트윗·텔레그램 정제 (반복 제목, 번역 사족, 빈 캡션, 날짜 헤더 제목, 밑줄 채널명) |
| `test_sync_service.py` | URL 병합, 과거 일자 수동 텔레그램 추가분 증분 감지, 스냅샷 업로드 |
| `test_telegram_archive.py` | 채널 이관 아카이브 날짜 헤더 파싱, 분할 조각 병합, KST 일자·시각 복원, 원본 대조, 구 채널 제외, `reindex` |
| `test_snapshot.py` | GCS 압축 스냅샷(zstd/gzip) 복원·업로드, 모드 전환 |
| `test_db_schema.py` | 스키마·이중 FTS5 트리거·1~2글자 정밀 검색 |
| `test_search_repository.py` | 한/영·동의어 검색, 3원천 2계층 필터·패싯·통계 |
| `test_rag.py` | float16 임베딩, RRF 결합, 인용 번호·실제 URL 매핑, SSE |
| `test_api.py` | 엔드포인트, CORS, 선택적 토큰 인증 |
| `test_deployment_configs.py` | Dockerfile·엔트리포인트·`cloudbuild.yml`(컨텍스트 자동 판별 실행)·`firebase.json`(리라이트 순서)·`docker-compose.yml`·`.env.example`·nginx 정합성 |

프론트엔드 Vitest는 API 클라이언트, SSE 파서, URL 쿼리스트링 동기화, 하이라이트, 마크다운 렌더링을 검증합니다.
