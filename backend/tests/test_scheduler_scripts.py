"""F4-1 scripts/scheduler_prod.sh, executed for real against a fake gcloud (never the real one).

PATH holds only the fake gcloud and the few coreutils the script may use, so a new dependency such as jq (missing in
the runtime image where CI runs these tests) or a call to the real gcloud fails here instead of in the Cloud Build.
"""

from __future__ import annotations

import os
import re
import stat
import shutil
import subprocess
from pathlib import Path
from dataclasses import dataclass

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEDULER_SCRIPT = PROJECT_ROOT / "scripts" / "scheduler_prod.sh"
SYNC_SCRIPT = PROJECT_ROOT / "scripts" / "sync_prod.sh"

API_URL = "https://search-api.example.run.app"
JOB = "tech-news-search-scheduler-trigger"
JOB_2ND = "tech-news-search-2nd-scheduler-trigger"
SCHEDULES = {JOB: "40 1,8,12,20 * * *", JOB_2ND: "0 8,14,19,22 * * *"}
DEFAULT_BODY = '{"lookback_days":3,"max_embed":1000,"time_budget_sec":420,"notify":true,"max_gap_hours":12}'
ALLOWED_TOOLS = ("bash", "basename", "cat", "mktemp", "rm")
CHANGES = ("create", "update", "pause", "resume", "run", "delete")

# Logs one tab-separated line per call and keeps the request body, which the script deletes on exit.
FAKE_GCLOUD = r"""#!/usr/bin/env bash
line="$(printf '%s\t' "$@")"
printf '%s\n' "${line%$'\t'}" >>"${FAKE_GCLOUD_LOG}"
for arg in "$@"; do
    [[ "${arg}" == --message-body-from-file=* ]] && cat "${arg#*=}" >"${FAKE_GCLOUD_LOG}.body"
done
case "$1 $2 $3" in
    "scheduler jobs describe")
        if [[ "${FAKE_DESCRIBE_EXIT:-0}" != 0 ]]; then
            echo "ERROR: (gcloud.scheduler.jobs.describe) NOT_FOUND: Job not found." >&2
            exit "${FAKE_DESCRIBE_EXIT}"
        fi
        [[ "$4" == "${FAKE_PAUSED_JOB:-}" ]] && echo PAUSED || echo "${FAKE_JOB_STATE:-ENABLED}"
        ;;
    "scheduler jobs ${FAKE_FAILING_COMMAND:-none}")
        [[ -n "${FAKE_FAILING_JOB:-}" && "$4" != "${FAKE_FAILING_JOB}" ]] && exit 0
        echo "ERROR: PERMISSION_DENIED" >&2
        exit 1
        ;;
    "config get-value project") echo "${FAKE_CONFIG_PROJECT:-}" ;;
esac
"""


@dataclass
class Run:
    code: int
    output: str
    calls: list[list[str]]
    body: str | None  # content of the --message-body-from-file file at the time of the call

    @property
    def changes(self) -> list[list[str]]:
        return [call for call in self.calls if call[:2] == ["scheduler", "jobs"] and call[2] in CHANGES]


@pytest.fixture
def scheduler(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ALLOWED_TOOLS:
        (bin_dir / tool).symlink_to(shutil.which(tool))
    fake = bin_dir / "gcloud"
    fake.write_text(FAKE_GCLOUD, encoding="utf-8")
    fake.chmod(0o755)
    log = tmp_path / "gcloud.log"
    body = tmp_path / "gcloud.log.body"

    def run(*args: str, **env: str | None) -> Run:
        log.write_text("", encoding="utf-8")
        body.unlink(missing_ok=True)
        full_env: dict[str, str | None] = {
            "PATH": str(bin_dir),
            "LANG": "C.UTF-8",
            "TMPDIR": str(tmp_path),
            "FAKE_GCLOUD_LOG": str(log),
            "PROD_API_URL": API_URL,
            "GCP_PROJECT": "example-project",
            **env,
        }
        done = subprocess.run(
            [str(SCHEDULER_SCRIPT), *args],
            env={key: value for key, value in full_env.items() if value is not None},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            timeout=30,
        )
        calls = [line.split("\t") for line in log.read_text(encoding="utf-8").splitlines()]
        return Run(done.returncode, done.stdout, calls, body.read_text(encoding="utf-8") if body.exists() else None)

    return run


def _block(text: str, start: str, end: str) -> str:
    match = re.search(re.escape(start) + r".*?" + re.escape(end), text, re.S)
    assert match, f"block {start!r} .. {end!r} not found"
    return match.group(0)


def test_scheduler_script_is_executable_and_parses() -> None:
    mode = stat.S_IMODE(SCHEDULER_SCRIPT.stat().st_mode)
    assert mode & 0o111 == 0o111, oct(mode)
    text = SCHEDULER_SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in text
    assert subprocess.run(["bash", "-n", str(SCHEDULER_SCRIPT)], capture_output=True, timeout=30).returncode == 0


def test_scheduler_script_finds_the_api_url_like_sync_prod() -> None:
    text = SCHEDULER_SCRIPT.read_text(encoding="utf-8")
    sync = SYNC_SCRIPT.read_text(encoding="utf-8")
    start, end = "GCLOUD_ARGS=()", 'API_URL="${API_URL%/}"'
    assert _block(text, start, end) == _block(sync, start, end)
    for name in ("CLOUD_RUN_SERVICE", "CLOUD_RUN_REGION"):
        line = re.search(rf"^{name}=.*$", sync, re.M).group(0)
        assert re.search(rf"^{re.escape(line)}$", text, re.M), name


def test_scheduler_script_never_reads_or_sends_app_tokens() -> None:
    text = SCHEDULER_SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("X-Access-Token", "X-Sync-Token", "secrets versions access"):
        assert forbidden not in text
    # No bucket, project or token value is written in the script.
    assert not re.search(r"gs://|ya29\.|AIza", text)


@pytest.mark.parametrize("describe_exit", ["0", "1"])
def test_apply_dry_run_prints_the_plan_and_changes_nothing(scheduler, describe_exit: str) -> None:
    result = scheduler("apply", "-n", "--paused", FAKE_DESCRIBE_EXIT=describe_exit)
    assert result.code == 0, result.output
    for expected in (
        *SCHEDULES,
        *SCHEDULES.values(),
        "Asia/Seoul",
        f"{API_URL}/api/v1/sync/scheduled",
        DEFAULT_BODY,
        "scheduler jobs update http" if describe_exit == "0" else "scheduler jobs create http",
        "SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT=sa-pvt-pjt-cloudschd@example-project.iam.gserviceaccount.com",
        f"SCHEDULED_SYNC_OIDC_AUDIENCE={API_URL}",
    ):
        assert expected in result.output
    assert result.changes == []


def test_apply_creates_both_jobs_with_oidc_when_missing(scheduler) -> None:
    result = scheduler("apply", "-y", FAKE_DESCRIBE_EXIT="1")
    assert result.code == 0, result.output
    assert [call[:5] for call in result.changes] == [["scheduler", "jobs", "create", "http", job] for job in SCHEDULES]
    for create, schedule in zip(result.changes, SCHEDULES.values(), strict=True):
        for expected in (
            "--location=asia-northeast3",
            "--project=example-project",
            f"--schedule={schedule}",
            "--time-zone=Asia/Seoul",
            f"--uri={API_URL}/api/v1/sync/scheduled",
            "--oidc-service-account-email=sa-pvt-pjt-cloudschd@example-project.iam.gserviceaccount.com",
            f"--oidc-token-audience={API_URL}",
            "--headers=Content-Type=application/json",
            "--attempt-deadline=630s",
            "--max-retry-attempts=2",
            "--min-backoff=120s",
            "--max-backoff=600s",
        ):
            assert expected in create
        assert any(arg.startswith("--message-body-from-file=") for arg in create)
    assert result.body == DEFAULT_BODY
    assert f"SCHEDULED_SYNC_OIDC_AUDIENCE={API_URL}" in result.output


def test_apply_updates_existing_jobs(scheduler) -> None:
    result = scheduler("apply", "-y")
    assert result.code == 0, result.output
    assert [call[:5] for call in result.changes] == [["scheduler", "jobs", "update", "http", job] for job in SCHEDULES]
    for update in result.changes:
        assert "--update-headers=Content-Type=application/json" in update
        assert not any(arg.startswith("--headers") for arg in update)
    assert result.body == DEFAULT_BODY


@pytest.mark.parametrize("job", [JOB, JOB_2ND])
def test_scheduler_job_limits_apply_to_one_job(scheduler, job: str) -> None:
    result = scheduler("apply", "-y", SCHEDULER_JOB=job)
    assert result.code == 0, result.output
    (update,) = result.changes
    assert update[4] == job and f"--schedule={SCHEDULES[job]}" in update

    result = scheduler("apply", "-y", "--schedule", "5 9 * * *", SCHEDULER_JOB=job)
    assert result.code == 0, result.output
    (update,) = result.changes
    assert update[4] == job and "--schedule=5 9 * * *" in update


def test_schedule_needs_one_job_and_an_unknown_job_needs_a_schedule(scheduler) -> None:
    result = scheduler("apply", "-y", "--schedule", "5 9 * * *")  # would give both jobs the same times
    assert (result.code, result.calls) == (2, []), result.output
    assert "SCHEDULER_JOB" in result.output
    result = scheduler("apply", "-y", SCHEDULER_JOB="another-job")
    assert (result.code, result.calls) == (2, []), result.output
    assert "--schedule" in result.output


def test_apply_paused_pauses_after_creating(scheduler) -> None:
    result = scheduler("apply", "--paused", "-y", FAKE_DESCRIBE_EXIT="1")
    assert result.code == 0, result.output
    assert [call[2] for call in result.changes] == ["create", "pause", "create", "pause"]
    assert [call[3] for call in result.changes if call[2] == "pause"] == [JOB, JOB_2ND]
    assert "--location=asia-northeast3" in result.calls[-1]


def test_apply_paused_pauses_only_enabled_jobs_after_updating(scheduler) -> None:
    result = scheduler("apply", "--paused", "-y", FAKE_PAUSED_JOB=JOB)
    assert result.code == 0, result.output
    assert [call[2] for call in result.changes] == ["update", "update", "pause"]
    assert result.calls[-1][:4] == ["scheduler", "jobs", "pause", JOB_2ND]


def test_options_change_the_body(scheduler) -> None:
    result = scheduler("apply", "-n", "--lookback-days", "1", "--max-embed", "500", "--no-notify")
    assert result.code == 0, result.output
    assert '{"lookback_days":1,"max_embed":500,"time_budget_sec":420,"notify":false,"max_gap_hours":12}' in result.output


@pytest.mark.parametrize("command", ["apply", "pause", "resume", "run"])
def test_changes_need_yes_when_not_interactive(scheduler, command: str) -> None:
    result = scheduler(command)
    assert result.code == 2, result.output
    assert "-y/--yes" in result.output
    assert result.changes == []


@pytest.mark.parametrize(("command", "state"), [("pause", "ENABLED"), ("resume", "PAUSED")])
def test_pause_and_resume_cover_both_jobs(scheduler, command: str, state: str) -> None:
    # No URL and no project are needed: pausing must work even when Cloud Run cannot be looked up.
    result = scheduler(command, "-y", PROD_API_URL=None, GCP_PROJECT=None, FAKE_JOB_STATE=state)
    assert result.code == 0, result.output
    assert result.changes == [["scheduler", "jobs", command, job, "--location=asia-northeast3"] for job in SCHEDULES]
    assert all(call[:2] == ["scheduler", "jobs"] for call in result.calls)

    result = scheduler(command, "-y", FAKE_JOB_STATE=state, SCHEDULER_JOB=JOB_2ND)
    assert [call[3] for call in result.changes] == [JOB_2ND]


@pytest.mark.parametrize(("command", "state"), [("pause", "PAUSED"), ("resume", "ENABLED")])
def test_pause_and_resume_skip_jobs_already_in_that_state(scheduler, command: str, state: str) -> None:
    result = scheduler(command, "-y", FAKE_JOB_STATE=state)  # Cloud Scheduler refuses these calls
    assert result.code == 0, result.output
    assert result.changes == []
    assert "이미" in result.output


def test_pause_goes_on_after_a_failure_and_names_the_job_still_running(scheduler) -> None:
    result = scheduler("pause", "-y", FAKE_FAILING_COMMAND="pause", FAKE_FAILING_JOB=JOB)
    assert result.code == 3, result.output
    assert [call[3] for call in result.changes] == [JOB, JOB_2ND]
    assert JOB in result.output.splitlines()[-1] and JOB_2ND not in result.output.splitlines()[-1]


@pytest.mark.parametrize("job", [None, JOB_2ND])
def test_run_starts_one_job(scheduler, job: str | None) -> None:
    result = scheduler("run", "-y", PROD_API_URL=None, GCP_PROJECT=None, SCHEDULER_JOB=job)  # two at once would be 409
    assert result.code == 0, result.output
    assert result.changes == [["scheduler", "jobs", "run", job or JOB, "--location=asia-northeast3"]]


def test_run_explains_that_a_paused_job_cannot_run(scheduler) -> None:
    result = scheduler("run", "-y", FAKE_PAUSED_JOB=JOB)
    assert result.code == 3, result.output
    assert result.changes == []
    assert "resume" in result.output and "pause" in result.output


def test_status_only_reads_both_jobs(scheduler) -> None:
    result = scheduler("status")
    assert result.code == 0, result.output
    assert {call[3] for call in result.calls} == set(SCHEDULES)
    assert all(call[:3] == ["scheduler", "jobs", "describe"] for call in result.calls)


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("destroy",),
        ("apply", "--lookback-days", "15"),
        ("apply", "--max-embed", "0"),
        ("apply", "--max-embed", "18446744073709551617"),  # wraps to 1 in bash arithmetic
        ("apply", "--lookback-days", "03"),  # not a JSON number
        ("apply", "--time-budget-sec", "600"),
        ("apply", "--max-gap-hours", "169"),
        ("apply", "--schedule"),
        ("apply", "--schedule", ""),
        ("pause", "-n"),  # must not pause for real
        ("run", "--max-embed", "5"),  # run sends the stored body
    ],
)
def test_bad_arguments_exit_2(scheduler, args: tuple[str, ...]) -> None:
    result = scheduler(*args, *(["-y"] if args else []))
    assert result.code == 2, result.output
    assert result.calls == []


def test_service_account_and_project_sources(scheduler) -> None:
    result = scheduler("apply", "-n", GCP_PROJECT=None, FAKE_CONFIG_PROJECT="config-project")
    assert result.code == 0, result.output
    assert "sa-pvt-pjt-cloudschd@config-project.iam.gserviceaccount.com" in result.output

    result = scheduler("apply", "-n", GCP_PROJECT=None)
    assert result.code == 2, result.output

    result = scheduler("apply", "-n", GCP_PROJECT=None, SCHEDULER_SA="other@example.iam.gserviceaccount.com")
    assert result.code == 0, result.output
    assert "SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT=other@example.iam.gserviceaccount.com" in result.output


@pytest.mark.parametrize(
    ("args", "failing", "describe_exit"),
    [
        (("status",), "none", "1"),
        (("apply", "-y"), "create", "1"),
        (("apply", "-y"), "update", "0"),
        (("apply", "--paused", "-y"), "pause", "1"),
        (("run", "-y"), "run", "0"),
    ],
)
def test_gcloud_failures_exit_3(scheduler, args: tuple[str, ...], failing: str, describe_exit: str) -> None:
    result = scheduler(*args, FAKE_FAILING_COMMAND=failing, FAKE_DESCRIBE_EXIT=describe_exit)
    assert result.code == 3, result.output
    if failing == "pause":
        assert "예약대로 실행" in result.output  # the new job is live: the operator has to know


def test_temporary_files_are_removed(scheduler, tmp_path: Path) -> None:
    before = set(os.listdir(tmp_path))
    assert scheduler("apply", "-y").code == 0
    assert set(os.listdir(tmp_path)) - before <= {"gcloud.log", "gcloud.log.body"}
