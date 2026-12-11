#!/usr/bin/env bash
# 운영(Cloud Run) GCS 증분 동기화 + 임베딩을 일자 구간 단위로 실행한다.
#
#   - 운영 서비스의 POST /api/v1/sync 를 Cloud Run URL 로 직접 호출한다 (Firebase Hosting 경유 60초 제한 회피).
#   - Cloud Run 요청 제한(600초)을 넘지 않도록 구간을 --chunk-days 일씩 나눠 순서대로 호출한다.
#     호출마다 신규 파일·임베딩이 있으면 서버가 GCS 스냅샷을 갱신하므로, 중간에 멈춰도 그때까지의 결과는 유지된다.
#   - 임베딩은 구간과 무관하게 DB 전체의 미임베딩 문서를 최신순으로 처리한다 (호출당 --max-embed 건).
#     마지막 호출에서 --max-embed 를 다 채웠으면 남은 건이 없을 때까지 임베딩 전용 호출을 반복한다.
#   - 서버에 RAG_CHUNK_EMBED_ON_SYNC=true 가 설정돼 있으면 문서 임베딩이 끝난 뒤 장문 청크(content_chunks)도
#     임베딩한다 (호출당 청크 --max-embed 개). 청크 임베딩을 기다리는 장문이 남아 있으면 0건이 될 때까지
#     같은 임베딩 전용 호출을 반복한다 (한 호출에서 진행이 전혀 없으면 멈춘다).
#
# 사용법: scripts/sync_prod.sh <FROM> [TO] [옵션...]     (scripts/sync_prod.sh -h 로 전체 옵션 확인)
#   scripts/sync_prod.sh 20261201 20261207
#   scripts/sync_prod.sh 2026-11-01 2026-11-30 --scope telegram --chunk-days 3
#   scripts/sync_prod.sh 20261207 --dry-run
set -euo pipefail

SCRIPT_NAME="scripts/$(basename "$0")"

CLOUD_RUN_SERVICE="${CLOUD_RUN_SERVICE:-tech-news-search-api}"
CLOUD_RUN_REGION="${CLOUD_RUN_REGION:-asia-northeast3}"
APP_TOKEN_SECRET="${APP_TOKEN_SECRET:-tns_app_access_token}"
SYNC_TOKEN_SECRET="${SYNC_TOKEN_SECRET:-tns_sync_api_token}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-620}"    # Cloud Run --timeout=600 + 여유
CONFLICT_WAIT="${CONFLICT_WAIT:-30}"         # 409(다른 동기화 진행 중) 재시도 간격(초)
CONFLICT_RETRIES="${CONFLICT_RETRIES:-10}"

usage() {
    cat <<EOF
사용법: ${SCRIPT_NAME} <FROM> [TO] [옵션...]

운영 Cloud Run(${CLOUD_RUN_SERVICE})에서 GCS 증분 동기화와 임베딩을 일자 구간 단위로 실행합니다.
FROM / TO 는 YYYYMMDD 또는 YYYY-MM-DD (TO 생략 시 FROM 하루만).

옵션:
  -s, --scope SCOPE      all 또는 news,twitter,telegram 조합 (기본: all)
  -c, --chunk-days N     API 1회 호출로 처리할 일수 (기본: 7)
  -m, --max-embed N      호출당 임베딩 최대 건수, 1~20000 (기본: 2000). 장문 청크 임베딩에도 호출당 상한으로 적용
      --no-embed         동기화만 하고 임베딩은 생략
      --no-drain         구간 처리 후 남은 임베딩(문서·장문 청크)을 반복 호출로 소진하지 않음
      --max-drain N      임베딩 소진 반복 호출 최대 횟수 (기본: 20)
      --force            지문이 같아도 다시 적재 (정제 규칙 변경 후 재처리)
  -n, --dry-run          실행 계획만 출력 (운영 API 호출·토큰 조회 없음)
  -y, --yes              실행 확인 질문 생략 (비대화식 실행 시 필요)
  -h, --help             도움말

환경변수 (모두 선택):
  PROD_API_URL                  운영 API 주소 (기본: gcloud run services describe 로 조회)
  PROD_APP_ACCESS_TOKEN         X-Access-Token (기본: Secret Manager ${APP_TOKEN_SECRET})
  PROD_SYNC_API_TOKEN           X-Sync-Token   (기본: Secret Manager ${SYNC_TOKEN_SECRET})
  GCP_PROJECT                   gcloud 대상 프로젝트 (기본: gcloud 기본 프로젝트)
  CLOUD_RUN_SERVICE / CLOUD_RUN_REGION   (기본: ${CLOUD_RUN_SERVICE} / ${CLOUD_RUN_REGION})
  REQUEST_TIMEOUT               동기화 요청 1회 제한 시간(초, 기본: ${REQUEST_TIMEOUT})

예:
  ${SCRIPT_NAME} 20261201 20261207
  ${SCRIPT_NAME} 2026-11-01 2026-11-30 --scope telegram --chunk-days 3 --max-embed 3000
  ${SCRIPT_NAME} 20261207 --dry-run
EOF
}

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] ⚠ %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() {
    printf '오류: %s\n' "$*" >&2
    exit 2
}

# YYYYMMDD / YYYY-MM-DD → YYYYMMDD (달력상 없는 날짜는 거부)
normalize_ymd() {
    local raw="${1//-/}" out
    [[ "${raw}" =~ ^[0-9]{8}$ ]] || return 1
    out="$(TZ=UTC date -d "${raw}" +%Y%m%d 2>/dev/null)" || return 1
    [[ "${out}" == "${raw}" ]] || return 1
    printf '%s' "${out}"
}

add_days() { TZ=UTC date -d "$1 + $2 days" +%Y%m%d; }

is_positive_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }

# ---------------------------------------------------------------- 인자 파싱
SCOPE="all"
CHUNK_DAYS=7
MAX_EMBED=2000
EMBED=true
DRAIN=true
MAX_DRAIN=20
FORCE=false
DRY_RUN=false
ASSUME_YES=false
POSITIONAL=()
RESUME_OPTS=()   # 실패 시 이어서 실행할 명령 안내용 (날짜 외 옵션)

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s | --scope)
            [[ $# -ge 2 ]] || die "$1 에 값이 필요합니다."
            SCOPE="$2"
            RESUME_OPTS+=("$1" "$2")
            shift 2
            ;;
        -c | --chunk-days)
            [[ $# -ge 2 ]] || die "$1 에 값이 필요합니다."
            CHUNK_DAYS="$2"
            RESUME_OPTS+=("$1" "$2")
            shift 2
            ;;
        -m | --max-embed)
            [[ $# -ge 2 ]] || die "$1 에 값이 필요합니다."
            MAX_EMBED="$2"
            RESUME_OPTS+=("$1" "$2")
            shift 2
            ;;
        --max-drain)
            [[ $# -ge 2 ]] || die "$1 에 값이 필요합니다."
            MAX_DRAIN="$2"
            RESUME_OPTS+=("$1" "$2")
            shift 2
            ;;
        --no-embed)
            EMBED=false
            RESUME_OPTS+=("$1")
            shift
            ;;
        --no-drain)
            DRAIN=false
            RESUME_OPTS+=("$1")
            shift
            ;;
        --force)
            FORCE=true
            RESUME_OPTS+=("$1")
            shift
            ;;
        -n | --dry-run)
            DRY_RUN=true
            shift
            ;;
        -y | --yes)
            ASSUME_YES=true
            RESUME_OPTS+=("$1")
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        --)
            shift
            POSITIONAL+=("$@")
            break
            ;;
        -*)
            usage >&2
            die "알 수 없는 옵션: $1"
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

if [[ ${#POSITIONAL[@]} -lt 1 || ${#POSITIONAL[@]} -gt 2 ]]; then
    usage >&2
    die "시작일(FROM)을 지정하세요. 종료일(TO)은 선택입니다."
fi

DATE_FROM="$(normalize_ymd "${POSITIONAL[0]}")" || die "잘못된 시작일: ${POSITIONAL[0]} (YYYYMMDD 또는 YYYY-MM-DD)"
DATE_TO="$(normalize_ymd "${POSITIONAL[1]:-${POSITIONAL[0]}}")" || die "잘못된 종료일: ${POSITIONAL[1]} (YYYYMMDD 또는 YYYY-MM-DD)"
[[ "${DATE_FROM}" -le "${DATE_TO}" ]] || die "시작일(${DATE_FROM})이 종료일(${DATE_TO})보다 늦습니다."

is_positive_int "${CHUNK_DAYS}" || die "--chunk-days 는 1 이상의 정수여야 합니다: ${CHUNK_DAYS}"
is_positive_int "${MAX_DRAIN}" || die "--max-drain 은 1 이상의 정수여야 합니다: ${MAX_DRAIN}"
if ! is_positive_int "${MAX_EMBED}" || [[ "${MAX_EMBED}" -gt 20000 ]]; then
    die "--max-embed 는 1~20000 사이 정수여야 합니다: ${MAX_EMBED}"
fi
SCOPE="$(printf '%s' "${SCOPE}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
[[ "${SCOPE}" =~ ^(all|(news|twitter|telegram)(,(news|twitter|telegram))*)$ ]] ||
    die "--scope 는 all 또는 news,twitter,telegram 조합이어야 합니다: ${SCOPE}"

command -v curl >/dev/null || die "curl 이 필요합니다."
command -v jq >/dev/null || die "jq 가 필요합니다 (sudo apt install jq)."

# 구간 분할
CHUNKS=()
cur="${DATE_FROM}"
while [[ "${cur}" -le "${DATE_TO}" ]]; do
    end="$(add_days "${cur}" "$((CHUNK_DAYS - 1))")"
    [[ "${end}" -le "${DATE_TO}" ]] || end="${DATE_TO}"
    CHUNKS+=("${cur}:${end}")
    cur="$(add_days "${end}" 1)"
done

# ---------------------------------------------------------------- 운영 API 주소
GCLOUD_ARGS=()
[[ -n "${GCP_PROJECT:-}" ]] && GCLOUD_ARGS+=(--project="${GCP_PROJECT}")

API_URL="${PROD_API_URL:-}"
if [[ -z "${API_URL}" ]]; then
    command -v gcloud >/dev/null || die "gcloud 가 없습니다. PROD_API_URL 을 직접 지정하세요."
    API_URL="$(gcloud run services describe "${CLOUD_RUN_SERVICE}" --region="${CLOUD_RUN_REGION}" \
        "${GCLOUD_ARGS[@]}" --format='value(status.url)')" ||
        die "Cloud Run 서비스 URL 조회 실패 (${CLOUD_RUN_SERVICE}, ${CLOUD_RUN_REGION})"
    [[ -n "${API_URL}" ]] || die "Cloud Run 서비스 URL 이 비어 있습니다."
fi
API_URL="${API_URL%/}"

# ---------------------------------------------------------------- 실행 계획
embed_desc="생략"
if ${EMBED}; then
    embed_desc="호출당 최대 ${MAX_EMBED}건"
    if ${DRAIN}; then
        embed_desc+=", 남으면 최대 ${MAX_DRAIN}회 추가 호출"
    fi
fi

echo "== 운영 동기화 계획 =="
echo "  대상     : ${API_URL}"
echo "  기간     : ${DATE_FROM} ~ ${DATE_TO} (${#CHUNKS[@]}회 호출, ${CHUNK_DAYS}일 단위)"
echo "  범위     : ${SCOPE}"
echo "  강제적재 : ${FORCE}"
echo "  임베딩   : ${embed_desc}"
if ${DRY_RUN}; then
    echo
    for chunk in "${CHUNKS[@]}"; do
        echo "  POST /api/v1/sync  {\"source\":\"gcs\",\"scope\":\"${SCOPE}\",\"date_from\":\"${chunk%%:*}\",\"date_to\":\"${chunk##*:}\",\"force\":${FORCE},\"embed\":${EMBED}$(${EMBED} && printf ',"max_embed":%s' "${MAX_EMBED}")}"
    done
    echo
    echo "(dry-run: 운영 API 를 호출하지 않았습니다)"
    exit 0
fi

if ! ${ASSUME_YES}; then
    [[ -t 0 ]] || die "비대화식 실행에는 -y/--yes 가 필요합니다."
    read -r -p "운영 환경에서 실행할까요? [y/N] " answer
    [[ "${answer}" =~ ^[Yy]([Ee][Ss])?$ ]] || {
        echo "취소했습니다."
        exit 0
    }
fi

# ---------------------------------------------------------------- 토큰 (명령행·프로세스 목록에 남지 않도록 헤더 파일로 전달)
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT
HEADER_FILE="${WORK_DIR}/headers"
RESP_FILE="${WORK_DIR}/response.json"

read_secret() {
    gcloud secrets versions access latest --secret="$1" "${GCLOUD_ARGS[@]}" ||
        die "Secret Manager 조회 실패: $1 (PROD_APP_ACCESS_TOKEN / PROD_SYNC_API_TOKEN 으로 직접 지정 가능)"
}

if [[ -v PROD_APP_ACCESS_TOKEN ]]; then
    app_token="${PROD_APP_ACCESS_TOKEN}"
else
    app_token="$(read_secret "${APP_TOKEN_SECRET}")"
fi
if [[ -v PROD_SYNC_API_TOKEN ]]; then
    sync_token="${PROD_SYNC_API_TOKEN}"
else
    sync_token="$(read_secret "${SYNC_TOKEN_SECRET}")"
fi
(
    umask 077
    : >"${HEADER_FILE}"
    [[ -n "${app_token}" ]] && printf 'X-Access-Token: %s\n' "${app_token}" >>"${HEADER_FILE}"
    [[ -n "${sync_token}" ]] && printf 'X-Sync-Token: %s\n' "${sync_token}" >>"${HEADER_FILE}"
    true
)
unset app_token sync_token

# ---------------------------------------------------------------- API 호출
health_line() {
    jq -r '"전체 \(.totals.all) (뉴스 \(.totals.news) · X \(.totals.twitter) · 텔레그램 \(.totals.telegram)) · 임베딩 \(.totals.embedded) · 마지막 동기화 \(.last_synced_at // "-")"'
}

# 콜드 스타트 시 스냅샷 다운로드·압축 해제로 첫 응답이 느릴 수 있다.
fetch_health() {
    curl -sS --fail -m 180 --retry 3 --retry-delay 5 --retry-all-errors "${API_URL}/api/v1/health"
}

# call_sync FROM TO FORCE(true|false) → 성공 시 RESP_FILE 에 응답 JSON 저장
call_sync() {
    local body http rc attempt=0
    local max_embed_json="null"
    ${EMBED} && max_embed_json="${MAX_EMBED}"
    body="$(jq -nc \
        --arg from "$1" --arg to "$2" --arg scope "${SCOPE}" \
        --argjson force "$3" --argjson embed "${EMBED}" --argjson max_embed "${max_embed_json}" \
        '{source: "gcs", scope: $scope, date_from: $from, date_to: $to,
          force: $force, embed: $embed, max_embed: $max_embed}')"

    while :; do
        rc=0
        http="$(curl -sS -m "${REQUEST_TIMEOUT}" -o "${RESP_FILE}" -w '%{http_code}' \
            -X POST "${API_URL}/api/v1/sync" \
            -H 'Content-Type: application/json' -H @"${HEADER_FILE}" \
            --data-binary "${body}")" || rc=$?
        if [[ ${rc} -ne 0 ]]; then
            warn "요청 실패 (curl exit ${rc})"
            [[ ${rc} -eq 28 ]] && warn "응답 대기 시간(${REQUEST_TIMEOUT}s) 초과 — 서버에서 작업이 계속 진행 중일 수 있습니다."
            return 1
        fi
        if [[ "${http}" == "409" && ${attempt} -lt ${CONFLICT_RETRIES} ]]; then
            attempt=$((attempt + 1))
            log "  다른 동기화가 진행 중(409) — ${CONFLICT_WAIT}초 후 재시도 (${attempt}/${CONFLICT_RETRIES})"
            sleep "${CONFLICT_WAIT}"
            continue
        fi
        if [[ "${http}" != "200" ]]; then
            warn "HTTP ${http}: $(head -c 500 "${RESP_FILE}" 2>/dev/null)"
            return 1
        fi
        return 0
    done
}

TOTAL_SCANNED=0 TOTAL_PROCESSED=0 TOTAL_INSERTED=0 TOTAL_UPDATED=0 TOTAL_EMBEDDED=0 TOTAL_ERRORS=0
TOTAL_CHUNKS=0
TOTAL_SKIPPED_RETENTION=0 RETENTION_FLOOR=""   # I5-6: 보관 기간 하한일 이전이라 넣지 않은 새 글
LAST_EMBEDDED=0
LAST_CHUNKS=0             # 마지막 호출에서 임베딩한 장문 청크 수
REMAINING_CHUNK_DOCS=0    # 마지막 호출 기준 청크 임베딩을 기다리는 장문 수 (서버 응답)

# 응답 요약 출력 + 누계 (LAST_EMBEDDED · LAST_CHUNKS · REMAINING_CHUNK_DOCS 갱신)
report_response() {
    local scanned processed inserted updated embedded n_err chunks chunk_docs_left
    # 청크 필드는 RAG_CHUNK_EMBED_ON_SYNC=true 인 서버만 채운다 (꺼져 있거나 구버전이면 0).
    IFS=$'\t' read -r scanned processed inserted updated embedded n_err chunks chunk_docs_left < <(
        jq -r '[.scanned_files, .processed_files, .inserted_count, .updated_count, .embedded_count, (.errors | length),
                (.chunk_embedded_count // 0), (.remaining_chunk_docs // 0)] | @tsv' "${RESP_FILE}"
    )
    jq -r '"  파일 \(.scanned_files)개 (처리 \(.processed_files) · 변경없음 \(.skipped_files)) · 신규 \(.inserted_count) · 갱신 \(.updated_count) · 임베딩 \(.embedded_count) · 스냅샷 \(.snapshot_action // "-") · \(.elapsed_ms / 1000 | floor)초"' "${RESP_FILE}"
    if [[ ${chunks} -gt 0 || ${chunk_docs_left} -gt 0 ]]; then
        echo "  장문 청크 임베딩 ${chunks}개 · 청크 대기 장문 ${chunk_docs_left}건"
    fi
    # 하한일 필드는 I5-6 이후 서버가 하한일이 있을 때만 채운다 (없거나 구버전이면 줄을 출력하지 않음).
    local floor skipped_retention
    IFS=$'\t' read -r skipped_retention floor < <(jq -r '[(.skipped_retention // 0), (.retention_floor // "")] | @tsv' "${RESP_FILE}")
    if [[ -n "${floor}" ]]; then
        echo "  보관 기간 밖 제외 ${skipped_retention}건 (하한일 ${floor})"
        RETENTION_FLOOR="${floor}"
        TOTAL_SKIPPED_RETENTION=$((TOTAL_SKIPPED_RETENTION + skipped_retention))
    fi
    if [[ ${n_err} -gt 0 ]]; then
        jq -r '.errors[]' "${RESP_FILE}" | sed 's/^/  ! /' >&2
    fi
    TOTAL_SCANNED=$((TOTAL_SCANNED + scanned))
    TOTAL_PROCESSED=$((TOTAL_PROCESSED + processed))
    TOTAL_INSERTED=$((TOTAL_INSERTED + inserted))
    TOTAL_UPDATED=$((TOTAL_UPDATED + updated))
    TOTAL_EMBEDDED=$((TOTAL_EMBEDDED + embedded))
    TOTAL_ERRORS=$((TOTAL_ERRORS + n_err))
    TOTAL_CHUNKS=$((TOTAL_CHUNKS + chunks))
    LAST_EMBEDDED=${embedded}
    LAST_CHUNKS=${chunks}
    REMAINING_CHUNK_DOCS=${chunk_docs_left}
}

# 남은 임베딩이 있는가: 문서는 마지막 호출이 --max-embed 를 다 채웠는지로, 장문 청크는 서버가 알려 준 대기 건수로 판단한다.
embeds_pending() {
    [[ ${LAST_EMBEDDED} -ge ${MAX_EMBED} || ${REMAINING_CHUNK_DOCS} -gt 0 ]]
}

resume_hint() {
    warn "이어서 실행: ${SCRIPT_NAME} $1 ${DATE_TO}${RESUME_OPTS[*]:+ ${RESUME_OPTS[*]}}"
    warn "Cloud Run 로그: gcloud run services logs read ${CLOUD_RUN_SERVICE} --region=${CLOUD_RUN_REGION} --limit=50"
}

STARTED_AT=${SECONDS}

log "운영 API 상태 확인 (콜드 스타트 시 1~2분 걸릴 수 있음)"
health_before="$(fetch_health)" || die "운영 API 상태 확인 실패: ${API_URL}/api/v1/health"
log "  시작 전: $(health_line <<<"${health_before}")"

idx=0
for chunk in "${CHUNKS[@]}"; do
    idx=$((idx + 1))
    c_from="${chunk%%:*}"
    c_to="${chunk##*:}"
    log "[${idx}/${#CHUNKS[@]}] ${c_from} ~ ${c_to} 동기화$(${EMBED} && echo ' + 임베딩')"
    if ! call_sync "${c_from}" "${c_to}" "${FORCE}"; then
        resume_hint "${c_from}"
        exit 3
    fi
    report_response
done

if ${EMBED} && ${DRAIN} && embeds_pending; then
    # 이미 동기화한 마지막 날짜로 강제 적재 없이 호출 → 파일은 건너뛰고 남은 임베딩(문서·장문 청크)만 처리된다.
    for ((i = 1; i <= MAX_DRAIN; i++)); do
        log "[임베딩 ${i}/${MAX_DRAIN}] 남은 임베딩 처리 (문서·장문 청크)"
        if ! call_sync "${DATE_TO}" "${DATE_TO}" false; then
            warn "구간 동기화는 모두 끝났고, 남은 임베딩 처리 중 실패했습니다."
            warn "이어서 실행: ${SCRIPT_NAME} ${DATE_TO}${RESUME_OPTS[*]:+ ${RESUME_OPTS[*]}}"
            exit 3
        fi
        report_response
        embeds_pending || break
        if [[ ${LAST_EMBEDDED} -eq 0 && ${LAST_CHUNKS} -eq 0 ]]; then
            # 청크가 남았는데 한 건도 처리되지 않았다 (임베딩 API 오류 등) → 같은 호출을 되풀이하지 않는다.
            warn "이번 호출에서 임베딩이 진행되지 않아 반복을 멈춥니다 (위 '!' 줄과 Cloud Run 로그를 확인하세요)."
            break
        fi
    done
    if [[ ${LAST_EMBEDDED} -ge ${MAX_EMBED} ]]; then
        warn "임베딩 대기 문서가 아직 남아 있을 수 있습니다. 다시 실행하거나 --max-drain 을 늘리세요."
    fi
fi
if ${EMBED} && [[ ${REMAINING_CHUNK_DOCS} -gt 0 ]]; then
    warn "청크 임베딩을 기다리는 장문이 ${REMAINING_CHUNK_DOCS}건 남았습니다. 다시 실행하면 이어서 처리합니다."
fi

health_after="$(fetch_health)" || {
    warn "완료 후 상태 확인 실패"
    health_after=""
}

elapsed=$((SECONDS - STARTED_AT))
echo
echo "== 완료 ($((elapsed / 60))분 $((elapsed % 60))초) =="
echo "  파일 ${TOTAL_SCANNED}개 스캔 · ${TOTAL_PROCESSED}개 처리 · 신규 ${TOTAL_INSERTED} · 갱신 ${TOTAL_UPDATED} · 임베딩 ${TOTAL_EMBEDDED}"
if [[ ${TOTAL_CHUNKS} -gt 0 || ${REMAINING_CHUNK_DOCS} -gt 0 ]]; then
    echo "  장문 청크 임베딩 ${TOTAL_CHUNKS}개 · 청크 대기 장문 ${REMAINING_CHUNK_DOCS}건"
fi
if [[ -n "${RETENTION_FLOOR}" ]]; then
    echo "  보관 기간 밖 제외 ${TOTAL_SKIPPED_RETENTION}건 (하한일 ${RETENTION_FLOOR})"
fi
echo "  시작 전: $(health_line <<<"${health_before}")"
[[ -n "${health_after}" ]] && echo "  완료 후: $(health_line <<<"${health_after}")"

if [[ ${TOTAL_ERRORS} -gt 0 ]]; then
    warn "응답에 오류 ${TOTAL_ERRORS}건이 있습니다 (위 '!' 줄 참고)."
    exit 1
fi
