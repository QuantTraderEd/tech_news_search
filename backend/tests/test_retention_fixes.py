"""I5-6 fixes after the independent verification (doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md, section 14).

- F-1: scripts/retention_prod.sh --upload-snapshot sends a force_snapshot_upload execution even after a noop preview.
- F-2: an FTS optimize failure after a committed month keeps the report (200 stopped, step fts_optimize), skips the
  snapshot upload of that call, and the force_snapshot_upload recovery uploads it without retrying the optimize.
- F-3: the script's help / README state the real exit codes (first-month stop is an HTTP error -> 3).
- F-4: retention_cli roll --max-months below 1 is an argument error before any DB is opened.
- F-5: a failure injected after the verification is reported at step after_verify.

The script checks are static (the production image has no jq, so running the script here would add a skip); its
behaviour was checked against the local app with the verification tools (plan section 14). No real GCS or Gemini.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.db import retention, retention_cli
from app.db.archive import compress_archive
from app.db.snapshot import decompress_file, write_snapshot_marker
from tests.test_archive import GEN, SNAP_BLOB, export_file, make_db
from tests.test_retention import (
    FLOOR,
    SNAP,
    RollEnv,
    assert_invariants,
    ids_of,
    row_digests,
    standard_env,
)
from tests.test_retention_api import Api
from tests.test_retention_api import fixed_today as fixed_today  # noqa: F401 - autouse fixture (today = TODAY)
from tests.test_retention_cli import CLI_DOCS, Env
from tests.test_retention_cli import TODAY as CLI_TODAY
from tests.test_retention_scripts import RETENTION_SCRIPT, _function

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Env:
    """The same local DB and I5-5 style copy folder as tests/test_retention_cli.py's env fixture."""
    db = tmp_path / "local" / "news_search.db"
    db.parent.mkdir()
    make_db(db, CLI_DOCS)
    write_snapshot_marker(db, gcs_uri=f"gs://test-bucket/{SNAP_BLOB}", generation=GEN, action="downloaded")
    seed_src = tmp_path / "data_archive"
    for month in ("2025-10", "2025-11"):
        raw = tmp_path / f"{month}.sqlite"
        export_file(db, month, raw)
        (seed_src / month).mkdir(parents=True)
        compress_archive(raw, seed_src / month / f"part-{GEN}.sqlite.zst")
        raw.unlink()
    return Env(tmp_path, db, seed_src, tmp_path / "archive", capsys)


def _gcs_snapshot(env: RollEnv) -> dict[str, Any]:
    """The GCS snapshot as uploaded: its generation, document count and stored floor (bytes from the fake bucket)."""
    blob = env.bucket.objects[SNAP]
    work = env.tmp / "gcs_snapshot"
    work.mkdir(exist_ok=True)
    zst, raw = work / "snap.zst", work / "snap.db"
    zst.write_bytes(blob.data)
    raw.unlink(missing_ok=True)
    decompress_file(zst, raw, "zstd")
    conn = sqlite3.connect(raw)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        floor = None
        if "retention_state" in tables:
            row = conn.execute("SELECT floor_date FROM retention_state").fetchone()
            floor = None if row is None else row[0]
        count = conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0]
    finally:
        conn.close()
    return {"generation": blob.generation, "contents": count, "floor": floor}


def _failing_optimize(calls: list[str]) -> Any:
    """optimize_fts that writes (opens a transaction) and then fails, like a disk / WAL error in the middle."""

    def optimize(conn: sqlite3.Connection) -> None:
        calls.append("optimize")
        conn.execute("INSERT INTO contents_fts(contents_fts) VALUES ('optimize')")
        raise sqlite3.OperationalError("database or disk is full (injected)")

    return optimize


# ---------------------------------------------------------------------------------------------
# F-2: FTS optimize failure after a commit
# ---------------------------------------------------------------------------------------------


def test_f2_fts_failure_keeps_the_report_skips_the_upload_and_force_upload_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = standard_env(tmp_path)
    g = env.generation
    before = _gcs_snapshot(env)
    calls: list[str] = []
    monkeypatch.setattr(retention, "optimize_fts", _failing_optimize(calls))
    uploads: list[str] = []

    def upload() -> Any:
        uploads.append("upload")
        return env.manager.upload_snapshot(run_optimize=False)

    plan = env.plan()
    conn = env.conn()
    try:
        report = retention.execute_roll(
            conn, env.store, plan, work_parent=env.db.parent, source_blob=SNAP, upload_snapshot=upload
        )
        assert not conn.in_transaction, "the failed optimize must be rolled back"
    finally:
        conn.close()
    assert calls == ["optimize"] and uploads == []
    assert report.status == "stopped" and report.stopped is not None
    assert (report.stopped["step"], report.stopped["month"]) == ("fts_optimize", "")
    assert "OperationalError" in report.stopped["error"]
    assert (report.deleted_count, report.floor_after, report.committed, report.fts_optimized) == (7, FLOOR, True, False)
    assert [(o.month, o.deleted) for o in report.outcomes.values()] == [("2025-10", 2), ("2025-11", 3), ("2025-12", 2)]
    assert report.snapshot_action == retention.SNAPSHOT_SKIPPED_FTS_FAILURE and report.snapshot_generation is None
    assert any("--upload-snapshot" in w and "force_snapshot_upload" in w for w in report.warnings)
    assert env.stored_floor() == FLOOR and env.generation == g
    assert _gcs_snapshot(env) == before  # this call uploaded nothing
    assert_invariants(env)  # R12: consistent, nothing below the floor, every deleted row in a verified object

    # The recovery: the plan is a noop now; force_snapshot_upload uploads it and does not retry the optimize.
    again_plan = env.plan()
    assert again_plan.is_noop
    recovered = env.execute(again_plan, upload_snapshot=upload, force_snapshot_upload=True)
    assert (recovered.status, recovered.snapshot_action, recovered.snapshot_generation) == ("noop", "uploaded", g + 1)
    assert calls == ["optimize"] and uploads == ["upload"]
    after = _gcs_snapshot(env)
    assert (after["generation"], after["floor"]) == (g + 1, FLOOR)
    assert after["contents"] == before["contents"] - 7
    assert_invariants(env)


def test_f2_fts_failure_through_the_api_is_200_stopped_and_the_forced_upload_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    g = env.generation
    before = _gcs_snapshot(env)

    def hook(step: str, month: str | None) -> None:
        if step == "fts_optimize":
            raise RuntimeError("injected fts_optimize failure")

    shown = api.preview()
    monkeypatch.setattr(retention, "_before_step", hook)
    resp = api.post(dry_run=False, expected_floor=shown["floor_after"], expected_rows=shown["total_rows"])
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "stopped" and body["stopped"]["step"] == "fts_optimize"
    assert (body["deleted_count"], body["floor_after"], body["fts_optimized"]) == (7, FLOOR, False)
    assert [m["deleted"] for m in body["months"]] == [2, 3, 2]
    assert body["snapshot_action"] == "skipped_fts_failure" and body["snapshot_generation"] is None
    assert any("--upload-snapshot" in w for w in body["warnings"])
    assert sorted(set(api.invalidated)) == ["rag", "repository"]
    assert _gcs_snapshot(env) == before
    assert_invariants(env)

    # What scripts/retention_prod.sh --upload-snapshot sends after the noop preview.
    monkeypatch.setattr(retention, "_before_step", lambda s, m: None)
    shown = api.preview()
    assert (shown["status"], shown["total_rows"], shown["floor_after"]) == ("noop", 0, FLOOR)
    resp = api.post(dry_run=False, expected_floor=FLOOR, expected_rows=0, force_snapshot_upload=True)
    assert resp.status_code == 200, resp.text
    forced = resp.json()
    assert (forced["status"], forced["snapshot_action"], forced["snapshot_generation"]) == ("noop", "uploaded", g + 1)
    after = _gcs_snapshot(env)
    assert (after["generation"], after["floor"], after["contents"]) == (g + 1, FLOOR, before["contents"] - 7)
    assert_invariants(env)


def test_f2_a_month_stop_then_fts_failure_keeps_the_month_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = standard_env(tmp_path)
    n_ids = ids_of(env, "u:n1", "u:n2", "u:n3")

    def hook(step: str, month: str | None) -> None:
        if (step, month) in (("after_verify", "2025-11"), ("fts_optimize", None)):
            raise RuntimeError(f"injected {step}")

    monkeypatch.setattr(retention, "_before_step", hook)
    uploads: list[str] = []
    report = env.roll(upload_snapshot=lambda: uploads.append("upload"))
    assert report.status == "stopped" and report.stopped is not None and report.stopped["month"] == "2025-11"
    assert report.deleted_count == 2 and uploads == [] and report.snapshot_action == "skipped_fts_failure"
    assert any("FTS" in w for w in report.warnings)
    assert all(i in row_digests(env.db, env.cfg) for i in n_ids)
    assert env.stored_floor() == "2025-11-01"
    assert_invariants(env)


def test_f2_local_cli_path_reports_the_fts_failure_without_a_snapshot_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = standard_env(tmp_path)
    monkeypatch.setattr(retention, "optimize_fts", _failing_optimize([]))
    report = env.roll(upload_snapshot=None)  # retention_cli never uploads a snapshot
    assert report.status == "stopped" and report.stopped["step"] == "fts_optimize"
    assert report.snapshot_action is None and report.deleted_count == 7 and env.stored_floor() == FLOOR
    assert any("FTS" in w for w in report.warnings)
    assert_invariants(env)


def test_f2_no_delete_no_optimize_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """deleted_count == 0 (floor only, or a forced upload on a noop) never reaches the optimize."""
    env = standard_env(tmp_path)
    env.roll()
    calls: list[str] = []
    monkeypatch.setattr(retention, "optimize_fts", _failing_optimize(calls))
    forced = env.roll(force_snapshot_upload=True)
    assert (forced.status, forced.snapshot_action, forced.stopped, calls) == ("noop", "uploaded", None, [])


# ---------------------------------------------------------------------------------------------
# F-5: step name of a failure after the verification
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("month", ["2025-10", "2025-11"])  # verify_existing, upload_new
def test_f5_failure_after_the_verification_is_reported_at_after_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, month: str
) -> None:
    env = standard_env(tmp_path)

    def hook(step: str, m: str | None) -> None:
        if (step, m) == ("after_verify", month):
            raise RuntimeError("injected")

    monkeypatch.setattr(retention, "_before_step", hook)
    report = env.roll()
    assert report.stopped is not None and (report.stopped["month"], report.stopped["step"]) == (month, "after_verify")
    assert_invariants(env)


# ---------------------------------------------------------------------------------------------
# F-4: retention_cli numeric arguments
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["0", "-1", "x"])
def test_f4_max_months_below_one_is_refused_before_the_db_is_opened(
    cli: Env, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    assert cli.run("seed", "--archive-dir", str(cli.archive), "--from", str(cli.seed_src)) == 0
    before = cli.files()
    opened: list[str] = []
    monkeypatch.setattr(retention_cli, "get_connection", lambda *a, **k: opened.append("get_connection"))
    monkeypatch.setattr(retention_cli, "init_db", lambda *a, **k: opened.append("init_db"))
    assert cli.roll("--max-months", value, "-y") == 2
    assert opened == [] and cli.files() == before
    assert "--max-months" in cli.capsys.readouterr().err


@pytest.mark.parametrize("command", ["status", "roll"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_f4_months_below_the_range_is_refused_before_the_db_is_opened(
    cli: Env, monkeypatch: pytest.MonkeyPatch, command: str, value: str
) -> None:
    before = cli.files()
    opened: list[str] = []
    monkeypatch.setattr(retention_cli, "get_connection", lambda *a, **k: opened.append("get_connection"))
    argv = [command, "--db", str(cli.db), "--today", CLI_TODAY, "--months", value]
    if command == "roll":
        argv += ["--archive-dir", str(cli.archive), "-y"]
    assert cli.run(*argv) == 2
    assert opened == [] and cli.files() == before


def test_f4_max_months_one_still_rolls_one_month(cli: Env) -> None:
    assert cli.run("seed", "--archive-dir", str(cli.archive), "--from", str(cli.seed_src)) == 0
    cli.capsys.readouterr()
    assert cli.roll("--max-months", "1", "-y", "--json") == 0
    out = cli.json_out()
    assert (out["status"], out["deleted_count"], out["remaining_months"]) == ("partial", 1, ["2025-11", "2025-12"])


# ---------------------------------------------------------------------------------------------
# F-1 / F-3: scripts/retention_prod.sh (static) and README
# ---------------------------------------------------------------------------------------------


def _main_flow(text: str) -> str:
    return text[text.index("STARTED_AT=${SECONDS}") :]


def test_f1_upload_snapshot_after_a_noop_preview_sends_a_forced_execution() -> None:
    text = RETENTION_SCRIPT.read_text(encoding="utf-8")
    flow = _main_flow(text)
    # The noop branch ends the script only without --upload-snapshot; with it the flow goes on to the execution.
    noop = flow[flow.index("if [[ ${rc} -eq 10 ]]; then") : flow.index("if ${DRY_RUN}; then")]
    assert re.search(r"if ! \$\{FORCE_UPLOAD\}; then\n\s+echo \"할 일 없음[^\n]*\n\s+exit 0\n\s+fi", noop)
    assert "UPLOAD_ONLY=true" in noop and noop.count("exit 0") == 1
    # -n with --upload-snapshot on a noop sends nothing and says what an execution would upload.
    dry = flow[flow.index("if ${DRY_RUN}; then") : flow.index("round=0")]
    assert "if ${UPLOAD_ONLY}; then" in dry and "요청을 보내지 않았습니다" in dry and "스냅샷으로 올립니다" in dry
    assert "call_roll" not in dry.split("exit 0")[0]
    # A confirmation precedes the forced execution (-y skips it), then the one execution call sends force=true.
    assert dry.index("confirm \"${question}\"") > dry.index("if ${UPLOAD_ONLY}; then")
    loop = flow[flow.index("round=0") :]
    assert 'force="${FORCE_UPLOAD}"' in loop and 'request_body false "${expected_floor}" "${expected_rows}" "${force}"' in loop
    # The forced round must end with an uploaded snapshot, else exit 1 (the answer prints action and generation).
    assert re.search(
        r'if \$\{sent_force\} && \[\[ "\$\(jq -r \'\.snapshot_action // ""\' "\$\{RESP_FILE\}"\)" != "uploaded" \]\]; then'
        r"\n[^\n]*\n\s+exit 1",
        loop,
    )
    assert loop.index('sent_force="${force}"') < loop.index("force=false") < loop.index("print_result")
    assert "스냅샷 \\(.snapshot_action" in _function(text, "print_result")
    assert "snapshot_generation" in _function(text, "print_result")


def test_f1_f3_help_and_readme_match_the_behaviour() -> None:
    text = RETENTION_SCRIPT.read_text(encoding="utf-8")
    usage = _function(text, "usage")
    upload_help = usage[usage.index("--upload-snapshot") : usage.index("-h, --help")]
    assert "noop" in upload_help and "force_snapshot_upload=true" in upload_help and "-n 과 함께면" in upload_help
    codes = usage[usage.index("종료 코드:") : usage.index("환경변수")]
    assert re.search(r"1  실행 응답이 200 stopped: 앞 달을 처리", codes)
    assert re.search(r"3  API 요청 실패 \(.*첫 달에서 멈춰 아무것도 지우지 않은 경우\(500/502/409\)도 여기", codes)
    assert "detail" in codes
    # The HTTP error line shows the response detail (never the headers file).
    call = _function(text, "call_roll")
    assert "warn \"HTTP ${http}: $(jq -c '.detail // .' \"${RESP_FILE}\"" in call and "HEADER_FILE}\" |" not in call
    # stopped at the snapshot upload / FTS optimize points to --upload-snapshot.
    assert "--upload-snapshot" in _function(text, "stopped_hint")

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("### 4.9 보관 기간 롤링") : readme.index("**로컬 CLI** (`python -m app.db.retention_cli`")]
    assert "달 처리 중 멈추면(`stopped`) 종료 코드 `1`입니다" not in section
    assert "`3` API 요청 실패(첫 달에서 멈춰 아무것도 지우지 않은 경우" in section
    assert "미리보기가 할 일 없음(`noop`)이어도" in section and "skipped_fts_failure" in section

