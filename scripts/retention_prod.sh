#!/usr/bin/env bash
# 운영(Cloud Run) 검색 DB 의 보관 기간 롤링(I5-6)을 미리보기 → 확인 → 실행 순서로 부른다.
#
#   - 운영 서비스의 POST /api/v1/retention/roll 을 Cloud Run URL 로 직접 호출한다 (Firebase Hosting 60초 제한 회피).
#   - 늘 미리보기(dry_run=true)를 먼저 받고, 실행 요청에는 미리보기의 하한일·건수(expected_floor·expected_rows)를
#     함께 보낸다. 그 사이 계획이 바뀌면 서버가 409(plan_changed)로 거부하고 아무것도 지우지 않는다.
#   - 서버는 하한일 이전 달마다 보관 객체(GCS)를 찾거나 새로 올려 다시 받아 검증한 뒤에만 그 달을 지운다.
#     한 호출에 다 못 하면(has_more_months) 미리보기를 다시 받아 이어서 실행한다.
#   - -n 도 운영 API 를 읽기 전용(미리보기)으로 부른다 (sync_prod.sh -n 과 다름: 토큰 조회·API 호출이 있음).
#
# 사용법: scripts/retention_prod.sh [-n] [-y] [--floor YYYY-MM-01] [--max-months N] [--upload-snapshot]
set -euo pipefail

SCRIPT_NAME="scripts/$(basename "$0")"

CLOUD_RUN_SERVICE="${CLOUD_RUN_SERVICE:-tech-news-search-api}"
CLOUD_RUN_REGION="${CLOUD_RUN_REGION:-asia-northeast3}"
APP_TOKEN_SECRET="${APP_TOKEN_SECRET:-tns_app_access_token}"
SYNC_TOKEN_SECRET="${SYNC_TOKEN_SECRET:-tns_sync_api_token}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-620}"    # Cloud Run --timeout=600 + 여유
CONFLICT_WAIT="${CONFLICT_WAIT:-30}"         # 409(다른 동기화·롤링 진행 중) 재시도 간격(초)
CONFLICT_RETRIES="${CONFLICT_RETRIES:-10}"
MAX_ROUNDS="${MAX_ROUNDS:-10}"               # has_more_months 로 이어 가는 실행 호출 최대 횟수
LOCK_DETAIL="Another sync operation is already in progress."

usage() {
    cat <<EOF
사용법: ${SCRIPT_NAME} [옵션...]

운영 Cloud Run(${CLOUD_RUN_SERVICE})의 검색 DB 에서 보관 기간(RETENTION_MONTHS) 밖의 달을 보관 객체로 확인한 뒤 지웁니다.
늘 미리보기를 먼저 보여 주고, 실행 요청에는 미리보기의 하한일·건수를 보내 그 사이 계획이 바뀌면 서버가 거부합니다.

옵션:
  -n, --dry-run          미리보기만 (dry_run=true 한 번, 실행하지 않음).
                         -n 도 운영 API 를 읽기 전용으로 부릅니다 (토큰 조회와 API 호출이 있음, 쓰기 없음)
  -y, --yes              확인 질문 없이 실행 (비대화식 실행 시 필요)
      --floor DATE       하한일 직접 지정 YYYY-MM-01 (보관 기간으로 계산한 하한일보다 늦을 수 없음, 단계적 롤링용)
      --max-months N     실행 호출 한 번에 처리할 달 수, 1~24 (기본: 서버 기본 12)
      --upload-snapshot  첫 실행 요청에 force_snapshot_upload=true 를 보내 스냅샷을 꼭 올림. 미리보기가 할 일 없음
                         (noop)이어도 확인 뒤 실행 요청을 보내 현재 인스턴스 DB 를 스냅샷으로 올림 (지난 롤링이
                         삭제를 커밋한 뒤 스냅샷 업로드·FTS 정리에 실패해 멈췄을 때의 복구). 올리지 못하면 종료 1 또는 3.
                         -n 과 함께면 요청을 보내지 않고 무엇을 할지만 알림
  -h, --help             도움말

종료 코드:
  0  완료·미리보기·할 일 없음·취소 (--upload-snapshot 이면 스냅샷 업로드까지 성공)
  1  실행 응답이 200 stopped: 앞 달을 처리(커밋)한 뒤 다음 달에서 멈춤, 또는 삭제 뒤 스냅샷 업로드·FTS 정리 실패
     (처리한 달은 유지). --upload-snapshot 의 스냅샷이 올라가지 않음, 실행 호출 MAX_ROUNDS 회 초과도 1
  2  인자·환경 오류
  3  API 요청 실패 (HTTP 오류·연결 실패. 첫 달에서 멈춰 아무것도 지우지 않은 경우(500/502/409)도 여기. 응답의 detail 을 보여 줌)
     할 일 없음에서 보낸 --upload-snapshot 업로드 요청이 실패한 경우(502, 다른 곳에서 스냅샷이 바뀌었으면 409)도 3.
     409 면 다른 곳에서 GCS 스냅샷이 바뀐 것이고 인스턴스는 그 스냅샷을 다시 받으므로 옵션 없이 다시 실행 (검증만 하고 지움)

환경변수 (모두 선택):
  PROD_API_URL                  운영 API 주소 (기본: gcloud run services describe 로 조회)
  PROD_APP_ACCESS_TOKEN         X-Access-Token (기본: Secret Manager ${APP_TOKEN_SECRET})
  PROD_SYNC_API_TOKEN           X-Sync-Token   (기본: Secret Manager ${SYNC_TOKEN_SECRET})
  GCP_PROJECT                   gcloud 대상 프로젝트 (기본: gcloud 기본 프로젝트)
  CLOUD_RUN_SERVICE / CLOUD_RUN_REGION   (기본: ${CLOUD_RUN_SERVICE} / ${CLOUD_RUN_REGION})
  REQUEST_TIMEOUT               요청 1회 제한 시간(초, 기본: ${REQUEST_TIMEOUT})

예:
  ${SCRIPT_NAME} -n
  ${SCRIPT_NAME} --floor 2025-12-01
  ${SCRIPT_NAME} -y --max-months 3
  ${SCRIPT_NAME} --upload-snapshot -y     # 지난 실행이 스냅샷 업로드·FTS 정리에서 멈췄을 때
EOF
}

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] ⚠ %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() {
    printf '오류: %s\n' "$*" >&2
    exit 2
}

# ---------------------------------------------------------------- 인자 파싱
DRY_RUN=false
ASSUME_YES=false
FLOOR=""
MAX_MONTHS=""
FORCE_UPLOAD=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n | --dry-run)
            DRY_RUN=true
            shift
            ;;
        -y | --yes)
            ASSUME_YES=true
            shift
            ;;
        --floor)
            [[ $# -ge 2 ]] || die "$1 에 값이 필요합니다."
            FLOOR="$2"
            shift 2
            ;;
        --max-months)
            [[ $# -ge 2 ]] || die "$1 에 값이 필요합니다."
            MAX_MONTHS="$2"
            shift 2
            ;;
        --upload-snapshot)
            FORCE_UPLOAD=true
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            die "알 수 없는 인자: $1"
            ;;
    esac
done

if [[ -n "${FLOOR}" ]]; then
    [[ "${FLOOR}" =~ ^[0-9]{4}-(0[1-9]|1[0-2])-01$ ]] || die "--floor 는 YYYY-MM-01 이어야 합니다: ${FLOOR}"
fi
if [[ -n "${MAX_MONTHS}" ]]; then
    if ! [[ "${MAX_MONTHS}" =~ ^[1-9][0-9]*$ ]] || [[ "${MAX_MONTHS}" -gt 24 ]]; then
        die "--max-months 는 1~24 사이 정수여야 합니다: ${MAX_MONTHS}"
    fi
fi

command -v curl >/dev/null || die "curl 이 필요합니다."
command -v jq >/dev/null || die "jq 가 필요합니다 (sudo apt install jq)."

# ---------------------------------------------------------------- 운영 API 주소 (sync_prod.sh 와 같음)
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

# ---------------------------------------------------------------- 토큰 (명령행·프로세스 목록에 남지 않도록 헤더 파일로 전달)
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT
HEADER_FILE="${WORK_DIR}/headers"
RESP_FILE="${WORK_DIR}/response.json"
PREVIEW_FILE="${WORK_DIR}/preview.json"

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
# call_roll BODY_JSON → 성공(200) 시 RESP_FILE 에 응답 JSON. 409 잠금이면 재시도, 그 밖의 오류는 출력 후 1.
call_roll() {
    local body="$1" http rc attempt=0
    while :; do
        rc=0
        http="$(curl -sS -m "${REQUEST_TIMEOUT}" -o "${RESP_FILE}" -w '%{http_code}' \
            -X POST "${API_URL}/api/v1/retention/roll" \
            -H 'Content-Type: application/json' -H @"${HEADER_FILE}" \
            --data-binary "${body}")" || rc=$?
        if [[ ${rc} -ne 0 ]]; then
            warn "요청 실패 (curl exit ${rc})"
            [[ ${rc} -eq 28 ]] && warn "응답 대기 시간(${REQUEST_TIMEOUT}s) 초과 — 서버에서 작업이 계속 진행 중일 수 있습니다. 미리보기로 상태를 확인하세요."
            return 1
        fi
        if [[ "${http}" == "409" && ${attempt} -lt ${CONFLICT_RETRIES} ]] &&
            [[ "$(jq -r '.detail // ""' "${RESP_FILE}" 2>/dev/null)" == "${LOCK_DETAIL}" ]]; then
            attempt=$((attempt + 1))
            log "  다른 동기화·롤링이 진행 중(409) — ${CONFLICT_WAIT}초 후 재시도 (${attempt}/${CONFLICT_RETRIES})"
            sleep "${CONFLICT_WAIT}"
            continue
        fi
        if [[ "${http}" != "200" ]]; then
            warn "HTTP ${http}: $(jq -c '.detail // .' "${RESP_FILE}" 2>/dev/null || head -c 500 "${RESP_FILE}")"
            return 1
        fi
        return 0
    done
}

# request_body DRY_RUN(true|false) [EXPECTED_FLOOR EXPECTED_ROWS FORCE_UPLOAD]
request_body() {
    jq -nc \
        --argjson dry_run "$1" \
        --arg floor "${FLOOR}" --arg max_months "${MAX_MONTHS}" \
        --arg expected_floor "${2:-}" --arg expected_rows "${3:-}" --argjson force "${4:-false}" \
        '{dry_run: $dry_run}
         + (if $floor != "" then {floor: $floor} else {} end)
         + (if $max_months != "" then {max_months: ($max_months | tonumber)} else {} end)
         + (if $dry_run then {} else {expected_floor: $expected_floor, expected_rows: ($expected_rows | tonumber),
                                      force_snapshot_upload: $force} end)'
}

print_preview() {
    jq -r '
      "[미리보기] \(.today_utc) (UTC) · 보관 \(.retention_months)개월 · 하한일 \(.stored_floor // "없음") → \(.floor_after)"
        + (if .snapshot_reload_pending then " · 인스턴스 스냅샷이 낡음(실행 때 다시 받음)" else "" end),
      (if (.months | length) > 0 then
         "  달       글      임베딩  청크   처리            객체",
         (.months[] | "  \(.month)  \(.contents)\t\(.embeddings)\t\(.chunks)\t"
            + ({"verify_existing": "기존 객체 검증", "upload_new": "새 객체 올림", "conflict": "이름 충돌"}[.action])
            + (if .selection == "subset" then "(일부)" else "" end)
            + "  \(.object)"
            + (if .estimated_bytes then " (약 \(.estimated_bytes / 104857.6 | floor / 10)MB 추정)" else "" end))
       else empty end),
      "  합계 \(.total_rows)건 삭제 예정 · 새로 올릴 객체 \([.months[] | select(.action == "upload_new")] | length)개 · 스냅샷 generation \(.snapshot_generation // "-")",
      (if .malformed_dates > 0 then "  게시일 형식 밖 \(.malformed_dates)건 (대상 아님)" else empty end),
      (.warnings[] | "  ⚠ \(.)")
    ' "$1"
}

print_result() {
    jq -r '
      (.months[] | select(.deleted != null) | "  \(.month) \(if .action == "upload_new" then "올림(\(.upload_action // "-"))·검증" else "검증" end) · 삭제 \(.deleted)건 · \(.seconds)초"),
      "  FTS 정리 \(if .fts_optimized then "완료" else "없음" end) · 스냅샷 \(.snapshot_action // "올리지 않음")\(if .snapshot_generation then " generation \(.snapshot_generation)" else "" end)",
      "  \(.status) · 하한일 \(.floor_after // "없음") · 삭제 \(.deleted_count)건 · 올린 객체 \(.uploaded_objects)개 · 검증 \(.verified_objects)개 · \(.elapsed_ms / 1000 | floor)초",
      (if .has_more_months then "  남은 달: \(.remaining_months | join(", "))" else empty end),
      (if .stopped then "  ! 멈춤: \(.stopped.month) (\(.stopped.step)) \(.stopped.error)" else empty end),
      (.warnings[] | "  ⚠ \(.)")
    ' "${RESP_FILE}"
}

# stopped 응답(RESP_FILE)의 단계에 맞는 안내 한 줄
stopped_hint() {
    case "$(jq -r '.stopped.step // ""' "${RESP_FILE}")" in
        snapshot_upload | fts_optimize)
            echo "삭제·하한일은 커밋됐지만 이번 호출은 GCS 스냅샷을 올리지 못했습니다. ${SCRIPT_NAME} --upload-snapshot 으로 올리세요 (그 전에 인스턴스가 다시 시작하면 롤링 전 스냅샷으로 돌아감)."
            ;;
        *)
            echo "달 처리 중 멈췄습니다. 원인을 확인한 뒤 다시 실행하세요 (앞서 처리한 달은 유지됨)."
            ;;
    esac
}

confirm() {
    ${ASSUME_YES} && return 0
    [[ -t 0 ]] || die "비대화식 실행에는 -y/--yes 가 필요합니다."
    local answer
    read -r -p "$1 [y/N] " answer
    [[ "${answer}" =~ ^[Yy]([Ee][Ss])?$ ]]
}

STARTED_AT=${SECONDS}
log "대상: ${API_URL}"

# preview → PREVIEW_FILE (0: 계속, 10: 할 일 없음)
preview() {
    call_roll "$(request_body true)" || exit 3
    cp "${RESP_FILE}" "${PREVIEW_FILE}"
    print_preview "${PREVIEW_FILE}"
    [[ "$(jq -r '.status' "${PREVIEW_FILE}")" != "noop" ]] || return 10
    return 0
}

rc=0
preview || rc=$?
# 할 일 없음(noop)이어도 --upload-snapshot 이면 force_snapshot_upload=true 실행 요청 한 번으로 스냅샷만 올린다
# (지난 롤링의 스냅샷 업로드·FTS 정리가 실패해 GCS 스냅샷이 롤링 전 그대로일 때의 복구 경로).
UPLOAD_ONLY=false
if [[ ${rc} -eq 10 ]]; then
    if ! ${FORCE_UPLOAD}; then
        echo "할 일 없음: 지울 글이 없고 하한일도 그대로입니다."
        exit 0
    fi
    UPLOAD_ONLY=true
    echo "지울 글이 없고 하한일도 그대로입니다. --upload-snapshot: 현재 인스턴스 DB 를 GCS 스냅샷으로 올립니다."
fi
if ${DRY_RUN}; then
    if ${UPLOAD_ONLY}; then
        echo "(dry-run: 요청을 보내지 않았습니다. -n 없이 실행하면 현재 인스턴스 DB 를 스냅샷으로 올립니다 (force_snapshot_upload=true))"
    else
        if ${FORCE_UPLOAD}; then
            echo "(--upload-snapshot: 실행하면 첫 실행 요청에 force_snapshot_upload=true 를 보냅니다)"
        fi
        echo "(dry-run: 미리보기만 받았습니다. 운영 DB·보관 객체는 바뀌지 않았습니다)"
    fi
    exit 0
fi
if ${UPLOAD_ONLY}; then
    question="지울 글 없이 현재 인스턴스 DB 를 GCS 스냅샷으로 올립니다 (force_snapshot_upload=true). 계속할까요?"
else
    question="위 글을 보관 객체로 확인한 뒤 운영 DB에서 지웁니다. 계속할까요?"
fi
if ! confirm "${question}"; then
    echo "취소했습니다."
    exit 0
fi

round=0
force="${FORCE_UPLOAD}"
while :; do
    round=$((round + 1))
    expected_floor="$(jq -r '.floor_after' "${PREVIEW_FILE}")"
    expected_rows="$(jq -r '.total_rows' "${PREVIEW_FILE}")"
    suffix=""
    ${force} && suffix=" · force_snapshot_upload=true"
    log "[실행 ${round}] 하한일 ${expected_floor} · ${expected_rows}건${suffix}"
    if ! call_roll "$(request_body false "${expected_floor}" "${expected_rows}" "${force}")"; then
        warn "실행 요청이 실패했습니다. 다시 실행하면 미리보기부터 이어서 처리합니다 (지운 달은 모두 검증된 보관 객체에 있음)."
        exit 3
    fi
    sent_force="${force}"
    force=false
    print_result
    status="$(jq -r '.status' "${RESP_FILE}")"
    if [[ "${status}" == "stopped" ]]; then
        warn "$(stopped_hint)"
        exit 1
    fi
    if ${sent_force} && [[ "$(jq -r '.snapshot_action // ""' "${RESP_FILE}")" != "uploaded" ]]; then
        warn "--upload-snapshot: 스냅샷을 올리지 못했습니다 (snapshot_action: $(jq -r '.snapshot_action // "없음"' "${RESP_FILE}"))."
        exit 1
    fi
    [[ "$(jq -r '.has_more_months' "${RESP_FILE}")" == "true" ]] || break
    if [[ ${round} -ge ${MAX_ROUNDS} ]]; then
        warn "실행 호출 ${MAX_ROUNDS}회를 넘었습니다. 다시 실행하면 이어서 처리합니다."
        exit 1
    fi
    rc=0
    preview || rc=$?
    [[ ${rc} -eq 10 ]] && break
    confirm "남은 달을 이어서 처리할까요?" || {
        echo "중단했습니다. 다시 실행하면 이어서 처리합니다."
        exit 0
    }
done

elapsed=$((SECONDS - STARTED_AT))
echo
echo "== 완료 ($((elapsed / 60))분 $((elapsed % 60))초) =="
