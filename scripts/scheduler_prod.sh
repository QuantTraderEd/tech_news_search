#!/usr/bin/env bash
# 운영(Cloud Run) 예약 동기화(F4-1)를 부르는 Cloud Scheduler 작업 두 개를 만들고, 고치고, 멈추고, 지금 실행한다.
#
#   - 실행 시각의 분이 달라 작업이 둘이다 (JOB_NAMES·JOB_SCHEDULES). 요청 본문과 인증은 같다.
#   - 작업은 정한 시각마다 운영 서비스의 POST /api/v1/sync/scheduled 를 Cloud Run URL 로 부른다 (Firebase Hosting 60초
#     제한 회피). 인증은 스케줄러 계정의 OIDC 토큰이고, 이 스크립트는 앱 토큰을 읽거나 보내지 않는다.
#   - 동기화할 날짜는 서버가 정한다 (한국 시간 오늘에서 --lookback-days 일 전까지). 작업에는 고정 본문만 들어간다.
#   - 서버가 스케줄러 계정을 받아들이려면 Cloud Run 에 환경 변수 두 개가 있어야 한다. apply 는 그 값을 출력만 하고
#     Cloud Run 설정은 바꾸지 않는다.
#   - 테스트가 운영 이미지 안에서 이 스크립트를 실행하므로 외부 명령은 coreutils 와 gcloud 만 쓴다 (jq·curl 없음).
#
# 사용법: scripts/scheduler_prod.sh <status|apply|pause|resume|run> [옵션...]     (-h 로 전체 옵션 확인)
set -euo pipefail

SCRIPT_NAME="scripts/$(basename "$0")"

CLOUD_RUN_SERVICE="${CLOUD_RUN_SERVICE:-tech-news-search-api}"
CLOUD_RUN_REGION="${CLOUD_RUN_REGION:-asia-northeast3}"
JOB_NAMES=("tech-news-search-scheduler-trigger" "tech-news-search-2nd-scheduler-trigger")
JOB_SCHEDULES=("40 1,8,12,20 * * *" "0 8,14,19,22 * * *")   # JOB_NAMES 와 같은 순서
SCHEDULER_JOB="${SCHEDULER_JOB:-}"   # 비어 있으면 두 작업 모두 (run 은 첫 작업만)
SCHEDULER_LOCATION="${SCHEDULER_LOCATION:-asia-northeast3}"
SCHEDULER_SA_NAME="sa-pvt-pjt-cloudschd"   # SCHEDULER_SA 가 없을 때 쓰는 계정 이름
ENDPOINT_PATH="/api/v1/sync/scheduled"

usage() {
    cat <<USAGE
사용법: ${SCRIPT_NAME} <명령> [옵션...]

운영 Cloud Run(${CLOUD_RUN_SERVICE})의 예약 동기화를 부르는 Cloud Scheduler 작업 두 개를 관리합니다.
  ${JOB_NAMES[0]}      ${JOB_SCHEDULES[0]}
  ${JOB_NAMES[1]}  ${JOB_SCHEDULES[1]}
명령은 두 작업에 모두 적용됩니다(run 은 첫 작업만). 하나만 다루려면 SCHEDULER_JOB 에 작업 이름을 줍니다.

명령:
  status                 작업 설정·상태·마지막 실행을 출력 (읽기만)
  apply                  작업이 없으면 만들고 있으면 아래 옵션 값으로 고침. 고칠 때 멈춤 상태는 그대로 둠
  pause / resume         예약 실행을 멈춤 / 다시 켬
  run                    지금 한 번 실행 (작업에 저장된 요청 그대로, 결과는 기다리지 않음).
                         멈춘 작업은 Cloud Scheduler 가 실행을 거절하므로 resume → run → pause 순서로 함

옵션:
  -y, --yes              확인 질문 없이 실행 (비대화식 실행 시 필요)
  -h, --help             도움말

apply 옵션:
  -n, --dry-run          실행할 gcloud 명령과 본문만 출력 (작업이 있는지 읽기만 하고 바꾸지 않음)
      --paused           만들거나 고친 뒤 멈춘 상태로 둠
      --schedule CRON    일정 (기본: 위의 작업별 일정). SCHEDULER_JOB 으로 작업 하나를 고른 때만
      --time-zone TZ     일정의 시간대 (기본: Asia/Seoul)
      --lookback-days N  한국 시간 오늘에서 며칠 전 폴더부터 볼지, 0~14 (기본: 3)
      --max-embed N      실행 한 번의 임베딩 상한, 1~20000 (기본: 1000). 장문 청크에도 같은 상한을 따로 적용
      --time-budget-sec N  파일 적재와 임베딩에 쓰는 시간(초), 60~540 (기본: 420)
      --max-gap-hours N  지난 실행과의 간격이 이보다 길면 알림(시간), 0~168 (기본: 12, 0이면 끔)
      --no-notify        알림을 기록하거나 보내지 않음

종료 코드:
  0  완료·출력만·취소
  2  인자·환경 오류 (비대화식에서 -y 없음, 프로젝트나 운영 API 주소를 찾지 못함 포함)
  3  Cloud Scheduler gcloud 명령 실패 (멈춘 작업의 run 포함)

환경변수 (모두 선택):
  SCHEDULER_JOB                 다룰 작업 하나의 이름 (기본: 두 작업 모두)
  SCHEDULER_LOCATION            작업 위치 (기본: ${SCHEDULER_LOCATION})
  SCHEDULER_SA                  OIDC 토큰을 만들 서비스 계정 (기본: ${SCHEDULER_SA_NAME}@<프로젝트>.iam.gserviceaccount.com)
  PROD_API_URL                  운영 API 주소 (기본: gcloud run services describe 로 조회)
  GCP_PROJECT                   gcloud 대상 프로젝트 (기본: gcloud 기본 프로젝트)
  CLOUD_RUN_SERVICE / CLOUD_RUN_REGION   (기본: ${CLOUD_RUN_SERVICE} / ${CLOUD_RUN_REGION})

예:
  ${SCRIPT_NAME} apply -n
  ${SCRIPT_NAME} apply --paused -y
  ${SCRIPT_NAME} run -y
  ${SCRIPT_NAME} pause -y
  SCHEDULER_JOB=${JOB_NAMES[1]} ${SCRIPT_NAME} apply --schedule '5 8,14,19,22 * * *' -y
USAGE
}

warn() { printf '⚠ %s\n' "$*" >&2; }
die() {
    printf '오류: %s\n' "$*" >&2
    exit 2
}
gcloud_failed() {
    printf '오류: %s\n' "$*" >&2
    exit 3
}

# ---------------------------------------------------------------- 인자 파싱
COMMAND=""
ASSUME_YES=false
DRY_RUN=false
PAUSED=false
SCHEDULE=""   # 비어 있으면 작업별 기본 일정
TIME_ZONE="Asia/Seoul"
LOOKBACK_DAYS=3
MAX_EMBED=1000
TIME_BUDGET_SEC=420
MAX_GAP_HOURS=12
NOTIFY=true
APPLY_ONLY=()   # 받은 apply 전용 옵션 (다른 명령과 함께면 거부)

while [[ $# -gt 0 ]]; do
    case "$1" in
        -y | --yes)
            ASSUME_YES=true
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        -n | --dry-run)
            DRY_RUN=true
            APPLY_ONLY+=("$1")
            shift
            ;;
        --paused)
            PAUSED=true
            APPLY_ONLY+=("$1")
            shift
            ;;
        --no-notify)
            NOTIFY=false
            APPLY_ONLY+=("$1")
            shift
            ;;
        --schedule | --time-zone | --lookback-days | --max-embed | --time-budget-sec | --max-gap-hours)
            [[ $# -ge 2 && "$2" != -* ]] || die "$1 에 값이 필요합니다."
            case "$1" in
                --schedule)
                    [[ -n "$2" ]] || die "--schedule 은 비울 수 없습니다."
                    SCHEDULE="$2"
                    ;;
                --time-zone) TIME_ZONE="$2" ;;
                --lookback-days) LOOKBACK_DAYS="$2" ;;
                --max-embed) MAX_EMBED="$2" ;;
                --time-budget-sec) TIME_BUDGET_SEC="$2" ;;
                --max-gap-hours) MAX_GAP_HOURS="$2" ;;
            esac
            APPLY_ONLY+=("$1")
            shift 2
            ;;
        status | apply | pause | resume | run)
            [[ -z "${COMMAND}" ]] || die "명령은 하나만 지정하세요: ${COMMAND}, $1"
            COMMAND="$1"
            shift
            ;;
        *)
            usage >&2
            die "알 수 없는 인자: $1"
            ;;
    esac
done

if [[ -z "${COMMAND}" ]]; then
    usage >&2
    die "명령을 지정하세요 (status, apply, pause, resume, run)."
fi
if [[ "${COMMAND}" != "apply" && ${#APPLY_ONLY[@]} -gt 0 ]]; then
    die "${APPLY_ONLY[*]} 는 apply 에서만 쓸 수 있습니다."
fi

# require_int 옵션 값 최솟값 최댓값 (본문에 그대로 들어가므로 JSON 정수만 받는다)
require_int() {
    if ! [[ "$2" =~ ^(0|[1-9][0-9]{0,5})$ ]] || [[ "$2" -lt "$3" || "$2" -gt "$4" ]]; then
        die "$1 는 $3~$4 사이 정수여야 합니다: $2"
    fi
}
require_int --lookback-days "${LOOKBACK_DAYS}" 0 14
require_int --max-embed "${MAX_EMBED}" 1 20000
require_int --time-budget-sec "${TIME_BUDGET_SEC}" 60 540
require_int --max-gap-hours "${MAX_GAP_HOURS}" 0 168
[[ -n "${TIME_ZONE}" ]] || die "--time-zone 은 비울 수 없습니다."

# ---------------------------------------------------------------- 대상 작업
TARGETS=("${JOB_NAMES[@]}")
TARGET_SCHEDULES=("${JOB_SCHEDULES[@]}")
if [[ -n "${SCHEDULER_JOB}" ]]; then
    TARGETS=("${SCHEDULER_JOB}")
    TARGET_SCHEDULES=("")
    for i in "${!JOB_NAMES[@]}"; do
        [[ "${JOB_NAMES[i]}" == "${SCHEDULER_JOB}" ]] && TARGET_SCHEDULES=("${JOB_SCHEDULES[i]}")
    done
elif [[ "${COMMAND}" == "run" ]]; then
    TARGETS=("${JOB_NAMES[0]}")   # 둘을 함께 실행하면 하나는 동기화 잠금에 걸려 409 로 끝난다
fi
if [[ "${COMMAND}" == "apply" ]]; then
    if [[ -n "${SCHEDULE}" ]]; then
        [[ ${#TARGETS[@]} -eq 1 ]] || die "--schedule 은 작업 하나에만 씁니다. SCHEDULER_JOB 으로 작업을 고르세요: ${JOB_NAMES[*]}"
        TARGET_SCHEDULES=("${SCHEDULE}")
    fi
    [[ -n "${TARGET_SCHEDULES[0]}" ]] || die "기본 일정이 없는 작업입니다. --schedule 을 지정하세요: ${SCHEDULER_JOB}"
fi

command -v gcloud >/dev/null || die "gcloud 가 필요합니다."

confirm() {
    ${ASSUME_YES} && return 0
    [[ -t 0 ]] || die "비대화식 실행에는 -y/--yes 가 필요합니다."
    local answer
    read -r -p "$1 [y/N] " answer
    [[ "${answer}" =~ ^[Yy]([Ee][Ss])?$ ]]
}
confirm_or_exit() {
    confirm "$1" || {
        echo "취소했습니다."
        exit 0
    }
}

# set_job 작업이름: 이어지는 gcloud 명령의 대상(JOB_ARGS)을 정한다
set_job() {
    JOB_ARGS=("$1" --location="${SCHEDULER_LOCATION}")
    [[ -z "${GCP_PROJECT:-}" ]] || JOB_ARGS+=(--project="${GCP_PROJECT}")
}
# 조회하지 못하면 빈 값이다. 그때는 상태를 모르는 채로 명령을 보내 gcloud 의 오류를 그대로 보여 준다.
job_state() { gcloud scheduler jobs describe "${JOB_ARGS[@]}" --format='value(state)' --quiet 2>/dev/null || true; }

# change_state pause|resume 바뀐뒤상태 이미그상태일때문구 끝난문구
# Cloud Scheduler 는 이미 그 상태인 작업에 오류를 내므로 건너뛴다. 하나가 실패해도 나머지는 계속한다.
change_state() {
    local job failed=()
    for job in "${TARGETS[@]}"; do
        set_job "${job}"
        if [[ "$(job_state)" == "$2" ]]; then
            echo "$3: ${job}"
        elif gcloud scheduler jobs "$1" "${JOB_ARGS[@]}"; then
            echo "$4: ${job}"
        else
            failed+=("${job}")
        fi
    done
    [[ ${#failed[@]} -eq 0 ]] || gcloud_failed "$1 실패 (상태가 바뀌지 않음): ${failed[*]}"
}

# ---------------------------------------------------------------- status · pause · resume · run
# 운영 API 주소가 필요 없는 명령이라 주소를 찾기 전에 끝낸다 (Cloud Run 조회가 안 될 때도 멈출 수 있게).
case "${COMMAND}" in
    status)
        # 헤더 값은 출력하지 않는다 (손으로 토큰을 넣어 둔 작업일 수 있음).
        fields="name,state,schedule,timeZone,httpTarget.uri,httpTarget.oidcToken,attemptDeadline,retryConfig"
        fields+=",scheduleTime,lastAttemptTime,status"
        for job in "${TARGETS[@]}"; do
            set_job "${job}"
            echo "== ${job} =="
            gcloud scheduler jobs describe "${JOB_ARGS[@]}" --format="yaml(${fields})" ||
                gcloud_failed "작업 조회 실패: ${job} (${SCHEDULER_LOCATION})"
            body="$(gcloud scheduler jobs describe "${JOB_ARGS[@]}" --format='value(httpTarget.body.decode(base64))')" ||
                gcloud_failed "작업 본문 조회 실패: ${job}"
            echo "본문: ${body}"
        done
        exit 0
        ;;
    pause)
        confirm_or_exit "예약 동기화를 멈춥니다 (${TARGETS[*]}). 계속할까요?"
        change_state pause PAUSED "이미 멈춰 있습니다" "멈췄습니다"
        echo "다시 켜기: ${SCRIPT_NAME} resume"
        exit 0
        ;;
    resume)
        confirm_or_exit "예약 동기화를 다시 켭니다 (${TARGETS[*]}). 계속할까요?"
        change_state resume ENABLED "이미 켜져 있습니다" "다시 켰습니다"
        exit 0
        ;;
    run)
        job="${TARGETS[0]}"
        set_job "${job}"
        confirm_or_exit "운영 동기화를 지금 한 번 실행합니다 (${job}, 유료 임베딩 포함). 계속할까요?"
        [[ "$(job_state)" != "PAUSED" ]] ||
            gcloud_failed "멈춘 작업은 Cloud Scheduler 가 실행하지 않습니다 (${job}). resume → run → pause 순서로 하세요."
        gcloud scheduler jobs run "${JOB_ARGS[@]}" || gcloud_failed "작업을 실행하지 못했습니다: ${job}"
        echo "실행을 요청했습니다. 결과는 Cloud Run 로그의 'Scheduled sync:' 줄이나 ${SCRIPT_NAME} status 로 확인하세요."
        exit 0
        ;;
esac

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

# ---------------------------------------------------------------- 서비스 계정
if [[ -n "${SCHEDULER_SA:-}" ]]; then
    service_account="${SCHEDULER_SA}"
else
    project="${GCP_PROJECT:-}"
    if [[ -z "${project}" ]]; then
        project="$(gcloud config get-value project)" || die "gcloud 기본 프로젝트 조회 실패"
    fi
    [[ -n "${project}" ]] || die "프로젝트를 알 수 없습니다. GCP_PROJECT 나 SCHEDULER_SA 를 지정하세요."
    service_account="${SCHEDULER_SA_NAME}@${project}.iam.gserviceaccount.com"
fi

# ---------------------------------------------------------------- 실행 계획
BODY="$(printf '{"lookback_days":%s,"max_embed":%s,"time_budget_sec":%s,"notify":%s,"max_gap_hours":%s}' \
    "${LOOKBACK_DAYS}" "${MAX_EMBED}" "${TIME_BUDGET_SEC}" "${NOTIFY}" "${MAX_GAP_HOURS}")"

# plan_job 순번: 그 작업의 JOB_ARGS, APPLY_ARGS, action_label 을 정한다 (작업이 있는지 읽기만 함)
plan_job() {
    local action headers_flag describe_output
    set_job "${TARGETS[$1]}"
    # --quiet: 오류 출력을 변수로 받으므로 gcloud 가 보이지 않는 질문(API 켜기 등)으로 멈추지 않게 한다.
    if describe_output="$(gcloud scheduler jobs describe "${JOB_ARGS[@]}" --format='value(state)' --quiet 2>&1)"; then
        action="update"
        action_label="고치기"
        headers_flag="--update-headers"
    else
        action="create"
        action_label="만들기"
        headers_flag="--headers"
        if [[ "${describe_output}" != *NOT_FOUND* ]]; then
            warn "작업이 있는지 확인하지 못해 없는 것으로 봅니다: ${describe_output}"
        fi
    fi
    APPLY_ARGS=(
        scheduler jobs "${action}" http "${JOB_ARGS[@]}"
        --schedule="${TARGET_SCHEDULES[$1]}"
        --time-zone="${TIME_ZONE}"
        --uri="${API_URL}${ENDPOINT_PATH}"
        --http-method=post
        "${headers_flag}=Content-Type=application/json"
        --oidc-service-account-email="${service_account}"
        --oidc-token-audience="${API_URL}"
        --attempt-deadline=630s   # Cloud Run --timeout=600 + 여유
        --max-retry-attempts=2
        --min-backoff=120s
        --max-backoff=600s
    )
}

print_cloud_run_values() {
    echo
    echo "Cloud Run(${CLOUD_RUN_SERVICE})에 있어야 할 환경 변수 (이 스크립트는 바꾸지 않습니다):"
    echo "  SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT=${service_account}"
    echo "  SCHEDULED_SYNC_OIDC_AUDIENCE=${API_URL}"
}

# 셸에 그대로 붙여 넣을 수 있는 gcloud 명령 한 줄 (필요한 인자만 따옴표로 묶음)
print_command() {
    local arg
    printf '  gcloud'
    for arg in "$@"; do
        [[ "${arg}" =~ ^[A-Za-z0-9_@%+=:,./-]+$ ]] || arg="${arg@Q}"
        printf ' %s' "${arg}"
    done
    printf '\n'
}

echo "== 예약 동기화 작업 =="
echo "  대상     : POST ${API_URL}${ENDPOINT_PATH}"
echo "  본문     : ${BODY}"
echo "  인증     : OIDC ${service_account}"
for i in "${!TARGETS[@]}"; do
    plan_job "${i}"
    echo
    echo "  작업     : ${TARGETS[i]} (${SCHEDULER_LOCATION}) — ${action_label}"
    echo "  일정     : ${TARGET_SCHEDULES[i]} (${TIME_ZONE})"
    if ${PAUSED}; then
        echo "  상태     : ${action_label} 뒤 멈춤"
    fi
    if ${DRY_RUN}; then
        echo "  실행할 명령 (BODY.json 은 위 본문을 담은 임시 파일):"
        print_command "${APPLY_ARGS[@]}" --message-body-from-file=BODY.json
        if ${PAUSED}; then
            print_command scheduler jobs pause "${JOB_ARGS[@]}"
        fi
    fi
done

if ${DRY_RUN}; then
    print_cloud_run_values
    echo
    echo "(dry-run: 작업을 바꾸지 않았습니다)"
    exit 0
fi

echo
confirm_or_exit "위 내용으로 진행합니다. 계속할까요?"

# ---------------------------------------------------------------- 실행
BODY_FILE="$(mktemp)"
trap 'rm -f "${BODY_FILE}"' EXIT
printf '%s' "${BODY}" >"${BODY_FILE}"

for i in "${!TARGETS[@]}"; do
    plan_job "${i}"
    gcloud "${APPLY_ARGS[@]}" --message-body-from-file="${BODY_FILE}" ||
        gcloud_failed "작업 ${action_label} 실패: ${TARGETS[i]} (이 작업부터 적용하지 않았습니다)"
    # Cloud Scheduler 는 ENABLED 인 작업만 멈출 수 있다. 이미 멈춘 작업은 고쳐도 멈춘 상태로 남는다.
    if ${PAUSED} && [[ "$(job_state)" != "PAUSED" ]]; then
        gcloud scheduler jobs pause "${JOB_ARGS[@]}" ||
            gcloud_failed "${TARGETS[i]} ${action_label}는 끝났지만 멈추지 못했습니다. 멈출 때까지 예약대로 실행됩니다: ${SCRIPT_NAME} pause"
    fi
    echo "== 완료 (${action_label}): ${TARGETS[i]} =="
done

print_cloud_run_values
