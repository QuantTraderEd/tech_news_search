"""I5-6 API: POST /api/v1/retention/roll (T22, T6 through the API, supplements 1·2·3) and /stats retention (T23).

The instance DB and the fake bucket come from tests/test_retention.py (standard_env); every executing test ends
with assert_invariants. "Today" is fixed through retention.utc_today; no Gemini call, no real GCS.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import ServiceUnavailable

from app.db import retention
from app.db.connection import init_db
from app.db.snapshot import SnapshotManager, snapshot_marker_path
from app.main import create_app
from tests.test_retention import (
    FLOOR,
    SNAP,
    TODAY,
    RollEnv,
    assert_invariants,
    make_env,
    roll_settings,
    standard_env,
    work_leftovers,
)

URL = "/api/v1/retention/roll"


class Api:
    def __init__(self, env: RollEnv, settings: Any = None) -> None:
        self.env = env
        self.app = create_app(settings=settings or env.cfg, storage_client=env.client)
        self.client = TestClient(self.app)  # no lifespan: the instance DB is already in place
        self.invalidated: list[str] = []
        state = self.app.state
        repo_invalidate = state.repository.invalidate_cache
        rag_invalidate = state.rag_service.invalidate_cache
        state.repository.invalidate_cache = lambda: (self.invalidated.append("repository"), repo_invalidate())[1]
        state.rag_service.invalidate_cache = lambda: (self.invalidated.append("rag"), rag_invalidate())[1]

    def post(self, **body: Any) -> Any:
        return self.client.post(URL, json=body)

    def preview(self, **body: Any) -> dict[str, Any]:
        resp = self.post(**body)
        assert resp.status_code == 200, resp.text
        return resp.json()

    def execute(self, **body: Any) -> Any:
        """Preview, then execute with the preview's values (what scripts/retention_prod.sh does)."""
        shown = self.preview(**{k: v for k, v in body.items() if k == "floor"})
        return self.post(dry_run=False, expected_floor=shown["floor_after"], expected_rows=shown["total_rows"], **body)


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retention, "utc_today", lambda: TODAY)


def _files(env: RollEnv) -> dict[str, bytes]:
    out = {}
    for p in sorted(env.db.parent.iterdir()):
        if p.is_file() and not p.name.endswith("-shm"):
            data = p.read_bytes()
            if not (p.name.endswith("-wal") and not data):
                out[p.name] = data
    return out


def _tables(db: Path) -> list[str]:
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    try:
        return sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master"))
    finally:
        conn.close()


# ---------------------------------------------------------------------------------------------
# T6 / supplement 3: the preview writes nothing
# ---------------------------------------------------------------------------------------------


def test_t6_preview_is_the_default_and_writes_nothing(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    conn = env.conn()
    for table in ("retention_state", "archive_manifest", "local_db_marks"):  # a pre-I5-6 DB
        conn.execute(f"DROP TABLE {table}")
    conn.commit()
    conn.close()
    api = Api(env)
    files, tables = _files(env), _tables(env.db)
    marker = snapshot_marker_path(env.db).read_bytes()
    uploads, downloads = len(env.bucket.upload_requests), len(env.bucket.download_calls)

    body = api.preview()
    assert body["dry_run"] is True and body["status"] == "preview" and body["roll_id"] is None
    assert (body["stored_floor"], body["computed_floor"], body["floor_after"], body["total_rows"]) == (
        None,
        FLOOR,
        FLOOR,
        7,
    )
    assert [(m["month"], m["action"]) for m in body["months"]] == [
        ("2025-10", "verify_existing"),
        ("2025-11", "upload_new"),
        ("2025-12", "upload_new"),
    ]
    g = env.generation
    assert body["months"][1]["object"] == f"2025-11/part-{g}.sqlite.zst" and body["months"][1]["estimated_bytes"] == 3 * 2400
    assert body["snapshot_generation_before"] == g and body["snapshot_reload_pending"] is False
    assert body["malformed_dates"] == 1 and body["deleted_count"] == 0

    assert _files(env) == files and _tables(env.db) == tables and "retention_state" not in tables
    assert snapshot_marker_path(env.db).read_bytes() == marker
    assert len(env.bucket.upload_requests) == uploads and len(env.bucket.download_calls) == downloads
    assert api.invalidated == [] and work_leftovers(env) == []


def test_supplement3_stale_instance_preview_reports_and_execution_reloads(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    # Another writer uploads a newer snapshot (an empty DB).
    other = tmp_path / "other.db"
    other_cfg = roll_settings(other)
    init_db(other, settings=other_cfg)
    SnapshotManager(other_cfg, storage_client=env.client).upload_snapshot(force=True, run_optimize=False)
    remote = env.client.bucket("test-bucket").get_blob(SNAP).generation
    local = env.generation
    files, marker = _files(env), snapshot_marker_path(env.db).read_bytes()
    downloads = len(env.bucket.download_calls)

    body = api.preview()
    assert body["snapshot_reload_pending"] is True and body["snapshot_reload"] == f"{local}->{remote}"
    assert body["total_rows"] == 7 and any("generation" in w for w in body["warnings"])
    assert body["months"][1]["object"].endswith(f"part-{remote}.sqlite.zst")  # named after the snapshot to come
    assert _files(env) == files and snapshot_marker_path(env.db).read_bytes() == marker
    assert len(env.bucket.download_calls) == downloads  # no re-download in a preview

    # Execution reloads first (step 1); the reloaded DB has nothing to roll -> the preview values differ -> 409.
    resp = api.post(dry_run=False, expected_floor=body["floor_after"], expected_rows=body["total_rows"])
    assert resp.status_code == 409 and resp.json()["detail"]["code"] == "plan_changed"
    assert resp.json()["detail"]["actual"] == {"floor": FLOOR, "rows": 0}
    assert env.generation == remote


# ---------------------------------------------------------------------------------------------
# T22 execution and status codes
# ---------------------------------------------------------------------------------------------


def test_t22_execute_completed_response_and_cache_invalidation(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    g = env.generation
    resp = api.execute()
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["status"], body["dry_run"], body["deleted_count"], body["uploaded_objects"], body["verified_objects"]) == (
        "completed",
        False,
        7,
        2,
        3,
    )
    assert body["floor_after"] == FLOOR and body["fts_optimized"] is True and body["roll_id"]
    assert body["snapshot_action"] == "uploaded" and body["snapshot_generation"] == g + 1
    assert [m["deleted"] for m in body["months"]] == [2, 3, 2]
    assert [m["upload_action"] for m in body["months"]] == [None, "uploaded", "uploaded"]
    assert sorted(set(api.invalidated)) == ["rag", "repository"]
    assert_invariants(env)

    # Again: nothing to do, nothing written, caches kept.
    api.invalidated.clear()
    uploads = len(env.bucket.upload_requests)
    again = api.execute()
    assert again.status_code == 200 and again.json()["status"] == "noop"
    assert len(env.bucket.upload_requests) == uploads and api.invalidated == []
    assert_invariants(env)


def test_supplement1_execution_needs_the_preview_values(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    files = _files(env)
    for body in ({"dry_run": False}, {"dry_run": False, "expected_floor": FLOOR}, {"dry_run": False, "expected_rows": 7}):
        assert api.post(**body).status_code == 422
    resp = api.post(dry_run=False, expected_floor=FLOOR, expected_rows=6)
    assert resp.status_code == 409 and resp.json()["detail"]["code"] == "plan_changed"
    resp = api.post(dry_run=False, expected_floor="2025-12-01", expected_rows=7)
    assert resp.status_code == 409
    assert env.stored_floor() is None and api.invalidated == []
    assert {k: v for k, v in _files(env).items() if k == env.db.name} == {env.db.name: files[env.db.name]}
    assert_invariants(env)


def test_supplement2_zero_rows_raise_the_floor_through_the_api(tmp_path: Path) -> None:
    env = make_env(tmp_path, [{"url": "u:j1", "date": "2026-02-05"}])
    api = Api(env)
    shown = api.preview()
    assert (shown["status"], shown["total_rows"], shown["floor_after"]) == ("preview", 0, FLOOR)
    body = api.execute().json()
    assert (body["status"], body["deleted_count"], body["floor_after"], body["snapshot_action"]) == (
        "completed",
        0,
        FLOOR,
        "uploaded",
    )
    assert api.preview()["status"] == "noop"
    assert_invariants(env)


def test_t22_floor_rules_are_422(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    assert api.post(floor="2026-02-01").status_code == 422  # later than computed
    assert api.post(floor="2026-01-15").status_code == 422  # not a first day
    assert api.post(max_months=0).status_code == 422
    assert api.post(time_budget_sec=30).status_code == 422
    staged = api.preview(floor="2025-11-01")
    assert staged["target_floor"] == "2025-11-01" and staged["total_rows"] == 2


@pytest.mark.parametrize("case", ["disabled", "local_mode", "no_bucket"])
def test_t22_service_unavailable(tmp_path: Path, case: str) -> None:
    env = standard_env(tmp_path)
    overrides = {
        "disabled": {"retention_enabled": False},
        "local_mode": {"storage_mode": "local"},
        "no_bucket": {"gcs_bucket_name": ""},
    }[case]
    api = Api(env, replace(env.cfg, **overrides))
    assert api.post().status_code == 503
    assert api.post(dry_run=False, expected_floor=FLOOR, expected_rows=7).status_code == 503
    assert env.stored_floor() is None


def test_t22_snapshot_generation_unknown_is_503(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    env.bucket.objects.pop(SNAP)  # no remote snapshot: the base generation cannot be established
    assert api.post().status_code == 503
    assert api.post(dry_run=False, expected_floor=FLOOR, expected_rows=7).status_code == 503
    assert env.stored_floor() is None


def test_t22_auth_lock_and_unfinalized_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = standard_env(tmp_path)
    api = Api(env, replace(env.cfg, app_access_token="app-token", sync_api_token="sync-token"))
    assert api.client.post(URL, json={}).status_code == 401
    assert api.client.post(URL, json={}, headers={"X-Access-Token": "app-token"}).status_code == 401
    headers = {"X-Access-Token": "app-token", "X-Sync-Token": "sync-token"}
    assert api.client.post(URL, json={}, headers=headers).status_code == 200

    class Locked:
        def locked(self) -> bool:
            return True

    real_lock = api.app.state.sync_lock
    api.app.state.sync_lock = Locked()
    assert api.client.post(URL, json={}, headers=headers).status_code == 409
    api.app.state.sync_lock = real_lock
    monkeypatch.setattr(api.app.state.sync_plan_store, "has_unfinalized", lambda key: True)
    resp = api.client.post(URL, json={}, headers=headers)
    assert resp.status_code == 409 and "finalize" in resp.json()["detail"]


def test_t22_storage_error_before_anything_is_502(tmp_path: Path) -> None:
    env = make_env(tmp_path)  # no I5-5 object: the first month is upload_new
    api = Api(env)
    shown = api.preview()
    env.bucket.upload_error = ServiceUnavailable("503 backend error")
    resp = api.post(dry_run=False, expected_floor=shown["floor_after"], expected_rows=shown["total_rows"])
    assert resp.status_code == 502 and resp.json()["detail"]["stopped"]["month"] == "2025-10"
    assert env.stored_floor() is None and api.invalidated == []
    assert_invariants(env)


def test_t22_month_failure_after_a_commit_is_200_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = standard_env(tmp_path)
    api = Api(env)

    def hook(step: str, month: str | None) -> None:
        if (step, month) == ("after_verify", "2025-11"):
            raise RuntimeError("injected")

    shown = api.preview()
    monkeypatch.setattr(retention, "_before_step", hook)
    resp = api.post(dry_run=False, expected_floor=shown["floor_after"], expected_rows=shown["total_rows"])
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "stopped" and body["stopped"]["month"] == "2025-11"
    assert body["deleted_count"] == 2 and body["floor_after"] == "2025-11-01" and body["snapshot_action"] == "uploaded"
    assert body["remaining_months"] == ["2025-11", "2025-12"] and "repository" in api.invalidated
    assert_invariants(env)
    monkeypatch.setattr(retention, "_before_step", lambda s, m: None)
    assert api.execute().json()["status"] == "completed"
    assert_invariants(env)


def test_t22_max_months_partial_then_resume(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    first = api.execute(max_months=1).json()
    assert (first["status"], first["has_more_months"], first["remaining_months"]) == (
        "partial",
        True,
        ["2025-11", "2025-12"],
    )
    assert first["floor_after"] == "2025-11-01"
    nxt = api.preview()
    assert nxt["stored_floor"] == "2025-11-01" and nxt["total_rows"] == 5
    assert api.execute().json()["status"] == "completed"
    assert_invariants(env)


def test_t22_snapshot_412_is_409_and_caches_are_invalidated(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    external = tmp_path / "ext.db"
    init_db(external, settings=roll_settings(external))

    def external_upload(name: str) -> None:
        if name == SNAP:
            env.bucket.before_upload = None
            SnapshotManager(roll_settings(external), storage_client=env.client).upload_snapshot(force=True)

    shown = api.preview()
    env.bucket.before_upload = external_upload
    resp = api.post(dry_run=False, expected_floor=shown["floor_after"], expected_rows=shown["total_rows"])
    assert resp.status_code == 409 and "스냅샷" in resp.json()["detail"]
    assert sorted(set(api.invalidated)) == ["rag", "repository"]
    assert_invariants(env)


def test_t22_conflict_on_the_first_month_is_409(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    api = Api(env)
    env.bucket.put_bytes(
        f"search_db/archive/v1/2025-10/part-{env.generation}.sqlite.zst", b"x", metadata={"content-sha256": "0" * 64}
    )
    shown = api.preview()
    assert shown["months"][0]["action"] == "conflict"
    resp = api.post(dry_run=False, expected_floor=shown["floor_after"], expected_rows=shown["total_rows"])
    assert resp.status_code == 409 and env.stored_floor() is None


# ---------------------------------------------------------------------------------------------
# T23 /stats
# ---------------------------------------------------------------------------------------------


def test_t23_stats_retention(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    api = Api(env)
    before = api.client.get("/api/v1/stats").json()
    assert before["retention"] is None
    api.execute()
    after = api.client.get("/api/v1/stats").json()
    assert after["retention"]["floor_date"] == FLOOR and after["retention"]["retention_months"] == 12
    assert after["retention"]["last_roll_at"]
    assert set(after) == set(before)
    disabled = Api(env, replace(env.cfg, retention_enabled=False))
    assert disabled.client.get("/api/v1/stats").json()["retention"] is None
