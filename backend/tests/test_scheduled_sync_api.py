"""API tests for POST /api/v1/sync/scheduled: caller check, date window, verdict, HTTP status, run log, and notices (F4-1)."""

from __future__ import annotations

import io
import os
import json
import asyncio
import logging
import datetime as dt
import urllib.error
import urllib.request
from typing import Any, Mapping
from pathlib import Path
from dataclasses import replace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import get_settings
from app.api.routes import db_files_state, mark_changes_not_uploaded
from tests.fake_gcs import FakeGcsBucket, FakeStorageClient
from app.db.snapshot import SnapshotManager, SnapshotConflictError
from app.rag.embedder import GeminiEmbedder
from app.db.connection import init_db, db_session
from app.ingestion.sync_service import SyncService, SyncPlanStore
from app.ingestion.sync_notifier import NotifyError

URL = "/api/v1/sync/scheduled"
SNAPSHOT_BLOB = "search_db/news_search.db.zst"
STATE_BLOB = "batch_state/test_scheduled_sync.json"
BROKEN_FILE = "news_data/20261223/telegram_d_ticker_20261223.json"
WEBHOOK = "https://mattermost.example.com/hooks/s3cr3t"
SCHEDULER_SA = "scheduler@example-project.iam.gserviceaccount.com"
AUDIENCE = "https://api.example.run.app"
TOKEN_HEADERS = {"X-Access-Token": "app-secret", "X-Sync-Token": "sync-secret"}
FIXED_NOW = dt.datetime.fromisoformat("2026-12-23T23:40:00+00:00")  # 2026-12-24 08:40 in Korea


class _CountingEmbedFn:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, texts: list[str], task_type: str) -> list[list[float]]:
        self.calls += 1
        return [[1.0] + [0.0] * 767 for _ in texts]


class _FakeVerifier:
    """Stands in for Google's token check: known tokens return claims, any other token fails like google-auth."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.claims: dict[str, Mapping[str, Any]] = {
            "a.b.c": {"email": SCHEDULER_SA, "email_verified": True},
            "o.t.h": {"email": "someone-else@example-project.iam.gserviceaccount.com", "email_verified": True},
        }

    def __call__(self, token: str, audience: str) -> Mapping[str, Any]:
        self.calls.append((token, audience))
        if token not in self.claims:
            raise ValueError(f"Token expired: {token}")
        return self.claims[token]


def _telegram_file(ymd: str, msg_id: int, text: str) -> list[dict[str, Any]]:
    return [
        {
            "id": msg_id,
            "date": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}T00:10:00+00:00",
            "text": text,
            "views": 100,
            "forwards": 1,
            "url": f"https://t.me/d_ticker/{msg_id}",
            "has_media": False,
            "media_type": None,
        }
    ]


def _make_app(
    tmp_path: Path,
    *,
    tokens: bool = False,
    oidc: bool = False,
    webhook: str | None = None,
    storage_mode: str = "cloud_run_snapshot",
) -> FastAPI:
    """Snapshot-mode app with one GCS file before the window (20261220) and two inside it (20261221, 20261224)."""
    cfg = replace(
        get_settings(),
        storage_mode=storage_mode,
        db_path=tmp_path / "scheduled.db",
        gcs_bucket_name="test-bucket",
        gcs_news_data_prefix="news_data",
        gcs_snapshot_blob=SNAPSHOT_BLOB,
        mcp_local_data_dir=tmp_path / "mcp_data",
        telegram_local_data_dir=tmp_path / "telegram_data",
        app_access_token=TOKEN_HEADERS["X-Access-Token"] if tokens else None,
        sync_api_token=TOKEN_HEADERS["X-Sync-Token"] if tokens else None,
        scheduled_sync_oidc_service_account=SCHEDULER_SA if oidc else None,
        scheduled_sync_oidc_audience=AUDIENCE if oidc else None,
        mattermost_webhook_url=webhook,
        scheduled_sync_state_blob=STATE_BLOB,
    )
    storage_client = FakeStorageClient()
    bucket = storage_client.bucket("test-bucket")
    bucket.put_json(
        "news_data/20261220/telegram_d_ticker_20261220.json", _telegram_file("20261220", 4000, "기간 밖의 글입니다.")
    )
    bucket.put_json(
        "news_data/20261221/etnews_it_articles.json",
        [
            {
                "title": "HBM4 공급 확대",
                "url": "https://etnews.com/20261221000001",
                "published_date": "2026-12-21",
                "content": "HBM4 양산 일정이 앞당겨지고 있다.",
            }
        ],
    )
    bucket.put_json(
        "news_data/20261224/telegram_d_ticker_20261224.json",
        _telegram_file("20261224", 4100, "AI 모델 평가 벤치마크 분석\n\n최신 추론 모델 성능 비교 정리."),
    )
    embed_fn = _CountingEmbedFn()
    app = create_app(
        settings=cfg,
        storage_client=storage_client,
        embedder=GeminiEmbedder(settings=cfg, embed_fn=embed_fn, sleep_fn=lambda _sec: None),
    )
    app.state.utcnow = lambda: FIXED_NOW
    app.state.oidc_verifier = _FakeVerifier()
    app.state.test_embed_fn = embed_fn
    return app


def _bucket(app: FastAPI) -> FakeGcsBucket:
    return app.state.storage_client.bucket("test-bucket")


def _count(app: FastAPI, table: str) -> int:
    cfg = app.state.settings
    with db_session(cfg.db_path, settings=cfg) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def _logged(caplog: pytest.LogCaptureFixture, prefix: str = "Scheduled sync:") -> list[tuple[int, str]]:
    return [(r.levelno, r.getMessage()) for r in caplog.records if r.getMessage().startswith(prefix)]


def test_scheduled_sync_runs_the_window_and_reports_ok(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        assert _bucket(app).generation_of(SNAPSHOT_BLOB) == 0
        response = client.post(URL, json={})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["reasons"] == []
    assert (body["date_from"], body["date_to"]) == ("20261221", "20261224")
    assert body["caller"] == "token"
    sync = body["sync"]
    assert sync["processed_files"] == 2
    assert sync["finalized"] is True
    assert sync["embedded_count"] == sync["inserted_count"] > 0
    assert _bucket(app).generation_of(SNAPSHOT_BLOB) == 1
    cfg = app.state.settings
    with db_session(cfg.db_path, settings=cfg) as conn:
        folders = [row[0] for row in conn.execute("SELECT base_ymd FROM synced_files ORDER BY base_ymd")]
    assert folders == ["20261221", "20261224"]


def test_scheduled_sync_second_run_writes_nothing(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        assert client.post(URL, json={}).json()["status"] == "ok"
        generation = _bucket(app).generation_of(SNAPSHOT_BLOB)
        embed_calls = app.state.test_embed_fn.calls

        second = client.post(URL, json={})

    assert second.status_code == 200
    body = second.json()
    assert body["status"] == "ok"
    assert body["sync"]["processed_files"] == 0
    assert body["sync"]["embedded_count"] == 0
    assert body["sync"]["snapshot_action"] is None
    assert _bucket(app).generation_of(SNAPSHOT_BLOB) == generation
    assert app.state.test_embed_fn.calls == embed_calls


def test_scheduled_sync_accepts_a_missing_body_and_validates_ranges(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        missing = client.post(URL)
        assert missing.status_code == 200
        assert missing.json()["date_from"] == "20261221"

        quiet = client.post(URL, json={"notify": False})
        assert quiet.status_code == 200
        assert quiet.json()["notify"] == "off"

        for bad in ({"lookback_days": 15}, {"time_budget_sec": 600}, {"max_embed": 0}):
            assert client.post(URL, json=bad).status_code == 422, bad


def test_scheduled_sync_auth_matrix(tmp_path: Path) -> None:
    app = _make_app(tmp_path, tokens=True, oidc=True)
    with TestClient(app) as client:
        rejected: list[dict[str, str]] = [
            {},
            {"X-Access-Token": "app-secret"},
            {"X-Sync-Token": "sync-secret"},
            {"Authorization": "Bearer o.t.h"},  # valid Google token of another account
            {"Authorization": "Bearer e.x.p"},  # verifier raises ValueError
        ]
        for headers in rejected:
            assert client.post(URL, json={}, headers=headers).status_code == 401, headers
        assert _count(app, "sync_history") == 0
        assert _count(app, "contents") == 0
        assert app.state.oidc_verifier.calls == [("o.t.h", AUDIENCE), ("e.x.p", AUDIENCE)]

        by_token = client.post(URL, json={}, headers=TOKEN_HEADERS)
        assert (by_token.status_code, by_token.json()["caller"]) == (200, "token")

        by_oidc = client.post(URL, json={}, headers={"Authorization": "Bearer a.b.c"})
        assert (by_oidc.status_code, by_oidc.json()["caller"]) == (200, "oidc")

        # A rejected OIDC token still falls back to the two app tokens.
        fallback = client.post(URL, json={}, headers={"Authorization": "Bearer e.x.p", **TOKEN_HEADERS})
        assert (fallback.status_code, fallback.json()["caller"]) == (200, "token")


def test_scheduled_sync_oidc_is_off_until_both_settings_exist(tmp_path: Path) -> None:
    app = _make_app(tmp_path, tokens=True, oidc=False)
    headers = {"Authorization": "Bearer a.b.c"}
    with TestClient(app) as client:
        assert client.post(URL, json={}, headers=headers).status_code == 401
        base = app.state.settings
        for partial in (
            {"scheduled_sync_oidc_service_account": SCHEDULER_SA},
            {"scheduled_sync_oidc_audience": AUDIENCE},
        ):
            app.state.settings = replace(base, **partial)
            assert client.post(URL, json={}, headers=headers).status_code == 401, partial
    assert app.state.oidc_verifier.calls == []


def test_scheduled_sync_returns_409_while_the_sync_lock_is_held(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        asyncio.run(app.state.sync_lock.acquire())
        busy = client.post(URL, json={})

        assert busy.status_code == 409
        assert _count(app, "sync_history") == 0
        assert app.state.sync_lock.locked()  # the running sync keeps its lock
        [(level, line)] = _logged(caplog)
        assert level == logging.WARNING
        assert "status=busy" in line and "window=20261221..20261224" in line and "scanned=-" in line

        app.state.sync_lock.release()
        assert client.post(URL, json={}).status_code == 200


def test_scheduled_sync_reports_partial_when_embedding_is_capped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        response = client.post(URL, json={"max_embed": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partial"
    assert "remaining_embeds" in body["reasons"]
    assert body["sync"]["embedded_count"] == 1
    [(level, line)] = _logged(caplog)
    assert level == logging.WARNING and "status=partial" in line


def test_scheduled_sync_reports_error_when_a_file_is_broken(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    app = _make_app(tmp_path)
    _bucket(app).put_bytes("news_data/20261223/telegram_d_ticker_20261223.json", b'[{"id": 1, ')
    with TestClient(app) as client:
        response = client.post(URL, json={})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "error"
    assert body["reasons"] == ["errors"]
    assert body["sync"]["processed_files"] == 2
    assert len(body["sync"]["errors"]) == 1
    assert "20261223" in body["sync"]["errors"][0]
    [(level, line)] = _logged(caplog)
    assert level == logging.ERROR and "status=error" in line and "errors=1" in line


def test_scheduled_sync_dry_run_previews_without_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_app(tmp_path)
    invalidated: list[str] = []
    monkeypatch.setattr(app.state.repository, "invalidate_cache", lambda: invalidated.append("stats"))
    monkeypatch.setattr(app.state.rag_service, "invalidate_cache", lambda: invalidated.append("vectors"))
    with TestClient(app) as client:
        response = client.post(URL, json={"dry_run": True})

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "preview"
        assert body["reasons"] == []
        assert body["sync"]["pending_files"] == 2
        assert _count(app, "contents") == 0
        assert _count(app, "sync_history") == 0
        assert app.state.test_embed_fn.calls == 0
        assert _bucket(app).generation_of(SNAPSHOT_BLOB) == 0
        [(level, line)] = _logged(caplog)
        assert level == logging.INFO and "status=preview" in line

        # Only a real run drops the stats and vector caches.
        assert invalidated == []
        assert client.post(URL, json={}).json()["status"] == "ok"
        assert invalidated == ["stats", "vectors"]


def test_scheduled_sync_logs_one_summary_line(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    app = _make_app(tmp_path, tokens=True, oidc=True)
    with TestClient(app) as client:
        ok = client.post(URL, json={}, headers={**TOKEN_HEADERS, "X-CloudScheduler-JobName": "my-job"})
        assert ok.status_code == 200
        [(level, line)] = _logged(caplog)
        assert level == logging.INFO
        assert "status=ok caller=token window=20261221..20261224" in line
        assert "processed=2" in line and "notify=none" in line
        assert line.endswith("job=my-job")

        # The header is caller-controlled: it must not add fields to the line.
        caplog.clear()
        client.post(URL, json={}, headers={**TOKEN_HEADERS, "X-CloudScheduler-JobName": "x status=error"})
        [(_level, line)] = _logged(caplog)
        assert line.endswith("job=x_status_error")

        caplog.clear()
        denied = client.post(URL, json={}, headers={"Authorization": "Bearer e.x.p"})
        assert denied.status_code == 401
        assert _logged(caplog, "Scheduled sync") == [
            (logging.WARNING, "Scheduled sync OIDC rejected: ValueError")
        ]
        assert "e.x.p" not in caplog.text
        assert "e.x.p" not in denied.text


def test_scheduled_sync_maps_snapshot_conflict_to_409(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    app = _make_app(tmp_path)
    bucket = _bucket(app)
    (tmp_path / "ext").mkdir()
    ext_cfg = replace(app.state.settings, storage_mode="local", db_path=tmp_path / "ext" / "ext.db")
    init_db(ext_cfg.db_path, settings=ext_cfg)

    def _external_upload(_name: str) -> None:
        bucket.before_upload = None  # one-shot: publish right before the instance's own upload
        SnapshotManager(ext_cfg, storage_client=app.state.storage_client).upload_snapshot(force=True)

    with TestClient(app) as client:
        bucket.before_upload = _external_upload
        conflict = client.post(URL, json={})

        assert conflict.status_code == 409
        assert bucket.generation_of(SNAPSHOT_BLOB) == 1  # the external snapshot is preserved
        [(level, line)] = _logged(caplog)
        assert level == logging.WARNING and "status=conflict" in line and "processed=-" in line

        # The scheduler's retry reloads the newer snapshot and finishes the work.
        retry = client.post(URL, json={})
        assert retry.status_code == 200
        assert retry.json()["status"] == "ok"
        assert retry.json()["sync"]["snapshot_reload"] == "0->1"


def test_scheduled_sync_logs_failed_runs_and_reraises_unexpected_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_app(tmp_path)
    seen: list[dict[str, Any]] = []

    def _explode(_self: SyncService, **kwargs: Any) -> None:
        seen.append(kwargs)
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as client:
        invalid = client.post(URL, json={"scope": "bogus"})  # ValueError from the sync: 422 like /sync
        assert invalid.status_code == 422
        [(level, line)] = _logged(caplog)
        assert level == logging.ERROR and "status=failed" in line

        caplog.clear()
        monkeypatch.setattr(SyncService, "sync_gcs", _explode)
        assert client.post(URL, json={}).status_code == 500
        [(level, line)] = _logged(caplog)
        assert level == logging.ERROR and "status=failed" in line and "elapsed_ms=-" in line
        assert not app.state.sync_lock.locked()

    assert seen == [
        {
            "date_from": "20261221",
            "date_to": "20261224",
            "scope": "all",
            "embed": True,
            "max_embed": 1000,
            "time_budget_sec": 420.0,
            "dry_run": False,
            "finalize": True,
        }
    ]


def test_scheduled_sync_finishes_a_paged_session_of_the_web_page(tmp_path: Path) -> None:
    """The route must share app.state.sync_plan_store with /sync: it holds what the pages wrote but did not upload."""
    app = _make_app(tmp_path)
    page = {"source": "gcs", "date_from": "20261221", "date_to": "20261224", "embed": True, "finalize": False}
    with TestClient(app) as client:
        assert client.post("/api/v1/sync", json=page).json()["processed_files"] == 2
        assert _bucket(app).generation_of(SNAPSHOT_BLOB) == 0

        sync = client.post(URL, json={}).json()["sync"]
    assert (sync["processed_files"], sync["snapshot_action"]) == (0, "uploaded")
    assert _bucket(app).generation_of(SNAPSHOT_BLOB) == 1


def test_scheduled_sync_releases_db_handles_around_a_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _make_app(tmp_path)
    bucket = _bucket(app)
    released: list[str] = []
    with TestClient(app) as client:
        assert client.post(URL, json={}).json()["status"] == "ok"
        monkeypatch.setattr(app.state.rag_service, "release_db_handles", lambda: released.append("released"))
        assert client.post(URL, json={}).json()["sync"]["snapshot_reload"] is None
        assert released == []

        bucket.put_bytes(SNAPSHOT_BLOB, bucket.objects[SNAPSHOT_BLOB].data)  # replaced elsewhere
        assert client.post(URL, json={}).json()["sync"]["snapshot_reload"] == "1->2"
    assert released == ["released"] * 2  # before and after the reload


# -- notices --


def _break_file(app: FastAPI) -> None:
    _bucket(app).put_bytes(BROKEN_FILE, b'[{"id": 1, ')


def _state(app: FastAPI) -> dict[str, Any]:
    return json.loads(_bucket(app).objects[STATE_BLOB].data)


def _pending(app: FastAPI) -> list[tuple[str, str]]:
    return [(notice["kind"], notice["text"]) for notice in _state(app)["pending"]]


def _raise_from_sync(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    def _explode(_self: SyncService, **_kwargs: Any) -> None:
        raise exc

    monkeypatch.setattr(SyncService, "sync_gcs", _explode)


def test_failed_run_stores_a_notice_and_the_next_run_delivers_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_app(tmp_path)
    _break_file(app)
    sent: list[str] = []
    lock_held: list[bool] = []

    def _record(text: str) -> None:
        sent.append(text)
        lock_held.append(app.state.sync_lock.locked())

    with TestClient(app) as client:
        failed = client.post(URL, json={}, headers={"X-CloudScheduler-JobName": "my-job"})
        assert failed.status_code == 200
        assert (failed.json()["status"], failed.json()["notify"]) == ("error", "stored")
        [(kind, text)] = _pending(app)
        assert kind == "failure"
        assert "2026-12-24 08:40 KST" in text and "`20261221..20261224`" in text and "`my-job`" in text
        [(_level, line)] = _logged(caplog)
        assert "status=error" in line and "notify=stored" in line

        caplog.clear()
        _bucket(app).put_json(BROKEN_FILE, _telegram_file("20261223", 4050, "고친 파일의 글입니다."))
        app.state.notice_sender = _record
        fixed = client.post(URL, json={})

    assert fixed.status_code == 200
    assert (fixed.json()["status"], fixed.json()["notify"]) == ("ok", "sent")
    assert [text.splitlines()[0] for text in sent] == [
        "#### ❌ 검색 DB 예약 동기화 실패 (2026-12-24 08:40 KST)",
        "#### ✅ 검색 DB 예약 동기화 복구 (2026-12-24 08:40 KST)",
    ]
    assert lock_held == [True, True]  # two runs must never write the state file at the same time
    assert not app.state.sync_lock.locked()
    assert _pending(app) == []
    [(_level, line)] = _logged(caplog)
    assert "status=ok" in line and "notify=sent" in line


def test_notice_delivery_failure_does_not_change_the_result(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    _break_file(app)

    def _reject(_text: str) -> None:
        raise NotifyError("HTTP 503")

    app.state.notice_sender = _reject
    with TestClient(app) as client:
        response = client.post(URL, json={})

    assert response.status_code == 200
    assert (response.json()["status"], response.json()["notify"]) == ("error", "stored")
    assert len(_pending(app)) == 1


def test_repeated_identical_failure_notifies_once(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    _break_file(app)
    with TestClient(app) as client:
        for _ in range(2):
            assert client.post(URL, json={}).json()["status"] == "error"
            assert [kind for kind, _text in _pending(app)] == ["failure"]


def test_unexpected_exception_returns_500_and_stores_a_failure_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_app(tmp_path)
    clock = iter([FIXED_NOW, FIXED_NOW + dt.timedelta(minutes=5)])
    app.state.utcnow = lambda: next(clock)
    _raise_from_sync(monkeypatch, RuntimeError("boom"))
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post(URL, json={}).status_code == 500

    [(kind, text)] = _pending(app)
    assert kind == "failure" and "RuntimeError: boom" in text
    assert _state(app)["last_run"] == {
        "started_at": "2026-12-23T23:40:00Z",
        "status": "error",
        "signature": "error|errors|RuntimeError",
    }
    assert _state(app)["pending"][0]["created_at"] == "2026-12-23T23:45:00Z"
    [(level, line)] = _logged(caplog)
    assert level == logging.ERROR and "status=failed" in line and "notify=stored" in line
    assert not app.state.sync_lock.locked()


def test_value_error_returns_422_and_stores_a_failure_notice(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        response = client.post(URL, json={"scope": "bogus\nScheduled sync: status=ok"})

    assert response.status_code == 422
    assert "bogus" in response.json()["detail"]
    [(kind, text)] = _pending(app)
    assert kind == "failure" and "ValueError: " in text and "bogus" in text
    assert _state(app)["last_run"]["signature"] == "error|errors|ValueError"
    [(level, line)] = _logged(caplog)
    assert level == logging.ERROR and "status=failed" in line and "notify=stored" in line
    # The cause gets its own line, kept to one line and apart from the per-run summary.
    [cause] = [r.getMessage() for r in caplog.records if "bogus" in r.getMessage()]
    assert "ValueError: " in cause and "\n" not in cause


@pytest.mark.parametrize(("exc", "code"), [(ValueError("bad input"), 422), (RuntimeError("boom"), 500)])
def test_notices_of_a_raised_run_are_sent_with_the_lock_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception, code: int
) -> None:
    app = _make_app(tmp_path)
    lock_held: list[bool] = []
    app.state.notice_sender = lambda _text: lock_held.append(app.state.sync_lock.locked())
    _raise_from_sync(monkeypatch, exc)
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post(URL, json={}).status_code == code
    assert lock_held == [True]
    assert not app.state.sync_lock.locked()


def test_dry_run_notify_false_and_conflicts_leave_the_state_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_app(tmp_path)
    _break_file(app)
    sent: list[str] = []
    with TestClient(app) as client:
        assert client.post(URL, json={}).json()["notify"] == "stored"
        app.state.notice_sender = sent.append  # would deliver the pending notice if notices were handled

        def _untouched() -> bool:
            reads = _bucket(app).download_calls.count(STATE_BLOB)
            return (_bucket(app).generation_of(STATE_BLOB), reads, sent) == (1, 0, [])

        assert _untouched()  # the first run found no state object, so it has no download on record
        preview = client.post(URL, json={"dry_run": True})
        assert (preview.status_code, preview.json()["notify"]) == (200, "off")
        assert _untouched()

        quiet = client.post(URL, json={"notify": False})
        assert (quiet.json()["status"], quiet.json()["notify"]) == ("error", "off")
        assert _untouched()

        for silent in ({"dry_run": True}, {"notify": False}):
            assert client.post(URL, json={"scope": "bogus", **silent}).status_code == 422
            assert _untouched(), silent

        asyncio.run(app.state.sync_lock.acquire())
        assert client.post(URL, json={}).status_code == 409
        app.state.sync_lock.release()
        assert _untouched()

        _raise_from_sync(monkeypatch, SnapshotConflictError(gcs_uri="gs://test-bucket/x", expected_generation=1))
        assert client.post(URL, json={}).status_code == 409
        assert _untouched()

    assert ["notify=off" in line for _level, line in _logged(caplog)] == [False] + [True] * 6


def test_gap_notice_after_a_long_silence(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    last_run = {"started_at": "2026-12-23T10:40:00Z", "status": "ok", "signature": "ok||-"}  # 13 hours earlier
    with TestClient(app) as client:
        for body, expected in (({}, ["gap"]), ({"max_gap_hours": 14}, []), ({"max_gap_hours": 0}, [])):
            _bucket(app).put_json(STATE_BLOB, {"version": 1, "last_run": last_run, "pending": []})
            response = client.post(URL, json=body)
            assert response.json()["status"] == "ok"
            assert response.json()["notify"] == ("stored" if expected else "none")
            assert [kind for kind, _text in _pending(app)] == expected, body


def test_local_mode_sends_directly_or_turns_notices_off(tmp_path: Path) -> None:
    app = _make_app(tmp_path, storage_mode="local")
    _break_file(app)
    assert (app.state.notice_store, app.state.notice_sender) == (None, None)
    sent: list[str] = []
    with TestClient(app) as client:
        off = client.post(URL, json={})
        assert (off.json()["status"], off.json()["notify"]) == ("error", "off")

        app.state.notice_sender = sent.append
        assert client.post(URL, json={}).json()["notify"] == "sent"
    assert len(sent) == 1
    assert STATE_BLOB not in _bucket(app).objects


def test_webhook_url_never_appears_in_logs_or_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    posted: list[str] = []
    server_up = False

    def _fake_open(_opener: Any, request: urllib.request.Request, data: Any = None, timeout: Any = None) -> io.BytesIO:
        posted.append(request.full_url)
        if not server_up:
            raise urllib.error.URLError(f"cannot reach {request.full_url}")
        return io.BytesIO(b"ok")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _fake_open)
    app = _make_app(tmp_path, webhook=WEBHOOK)
    _break_file(app)
    responses = []
    with TestClient(app, raise_server_exceptions=False) as client:
        responses.append(client.post(URL, json={}))
        assert responses[-1].json()["notify"] == "stored"
        responses.append(client.post(URL, json={"dry_run": True}))
        responses.append(client.post(URL, json={"scope": "bogus"}))
        with monkeypatch.context() as patch:
            _raise_from_sync(patch, RuntimeError("boom"))
            responses.append(client.post(URL, json={}))
        assert [r.status_code for r in responses] == [200, 200, 422, 500]
        state_while_down = json.dumps(_state(app))

        server_up = True
        _bucket(app).put_json(BROKEN_FILE, _telegram_file("20261223", 4050, "고친 파일의 글입니다."))
        responses.append(client.post(URL, json={}))
        assert (responses[-1].json()["status"], responses[-1].json()["notify"]) == ("ok", "sent")

    # One failed attempt per notified run, then the three failures and the recovery.
    assert posted == [WEBHOOK] * 7
    assert "Scheduled sync notice not sent" in caplog.text
    for text in [caplog.text, state_while_down, json.dumps(_state(app)), *(r.text for r in responses)]:
        assert WEBHOOK not in text and "s3cr3t" not in text


# -- retry after a failed run --


def _has_mark(app: FastAPI) -> bool:
    return app.state.sync_plan_store.has_unfinalized(str(app.state.settings.db_path.resolve()))


def _add_new_file(app: FastAPI) -> None:
    _bucket(app).put_json(
        "news_data/20261224/telegram_bumgore_20261224.json", _telegram_file("20261224", 5000, "새 글입니다.")
    )


def _last_history(app: FastAPI) -> dict[str, Any]:
    cfg = app.state.settings
    with db_session(cfg.db_path, settings=cfg) as conn:
        return dict(conn.execute("SELECT * FROM sync_history ORDER BY id DESC LIMIT 1").fetchone())


def test_retry_uploads_the_snapshot_a_failed_run_could_not(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    bucket = _bucket(app)
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post(URL, json={}).json()["status"] == "ok"
        _add_new_file(app)
        bucket.upload_error = ConnectionError("503")
        assert client.post(URL, json={}).status_code == 500
        bucket.upload_error = None
        assert [kind for kind, _text in _pending(app)] == ["failure"]
        assert bucket.generation_of(SNAPSHOT_BLOB) == 1
        assert _last_history(app)["processed_files"] == 1  # everything but the upload was done
        assert _has_mark(app)
        embed_calls = app.state.test_embed_fn.calls

        retry = client.post(URL, json={})
        assert (retry.status_code, retry.json()["status"]) == (200, "ok")
        assert retry.json()["sync"]["snapshot_action"] == "uploaded"
        assert retry.json()["sync"]["processed_files"] == 0
        assert bucket.generation_of(SNAPSHOT_BLOB) == 2
        assert [kind for kind, _text in _pending(app)] == ["failure", "recovery"]
        history = _last_history(app)
        assert (history["processed_files"], history["upserted_count"], history["embedded_count"]) == (0, 0, 0)
        assert app.state.test_embed_fn.calls == embed_calls
        assert not _has_mark(app)

        # The mark is used once: a run with nothing new does not upload again.
        idle = client.post(URL, json={})
        assert idle.json()["sync"]["snapshot_action"] is None
        assert bucket.generation_of(SNAPSHOT_BLOB) == 2


@pytest.mark.parametrize("failing_step", ["reload", "listing"])
def test_failed_run_that_changed_nothing_does_not_disturb_the_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    """A mark here would make the retry skip the reload, embed on the old DB, and end in a 409."""
    app = _make_app(tmp_path)
    bucket = _bucket(app)
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post(URL, json={}).json()["status"] == "ok"
        _add_new_file(app)
        with monkeypatch.context() as patch:
            if failing_step == "reload":
                bucket.put_bytes(SNAPSHOT_BLOB, bucket.objects[SNAPSHOT_BLOB].data)  # replaced elsewhere
                bucket.download_error = ConnectionError("503")
            else:

                def _unavailable(*_args: Any, **_kwargs: Any) -> None:
                    raise ConnectionError("503")

                patch.setattr("app.ingestion.sync_service.discover_gcs_files", _unavailable)
            assert client.post(URL, json={}).status_code == 500
            bucket.download_error = None
        assert not _has_mark(app)
        generation = bucket.generation_of(SNAPSHOT_BLOB)
        embed_calls = app.state.test_embed_fn.calls

        retry = client.post(URL, json={})

    assert (retry.status_code, retry.json()["status"]) == (200, "ok")
    assert retry.json()["sync"]["snapshot_reload"] == ("1->2" if failing_step == "reload" else None)
    assert retry.json()["sync"]["processed_files"] == 1
    assert app.state.test_embed_fn.calls == embed_calls + 1
    assert bucket.generation_of(SNAPSHOT_BLOB) == generation + 1


@pytest.mark.parametrize(
    ("exc", "body", "expected_code", "marked"),
    [
        (RuntimeError("boom"), {}, 500, True),
        (RuntimeError("boom"), {"dry_run": True}, 500, False),
        (ValueError("bad input"), {}, 422, False),
        (SnapshotConflictError(gcs_uri="gs://test-bucket/x", expected_generation=1), {}, 409, False),
    ],
)
def test_only_an_unexpected_error_of_a_real_run_leaves_a_mark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    body: dict[str, Any],
    expected_code: int,
    marked: bool,
) -> None:
    app = _make_app(tmp_path)

    def _write_and_explode(self: SyncService, **_kwargs: Any) -> None:
        os.utime(self.settings.db_path, ns=(1, 1))  # the DB file changed in every case
        raise exc

    monkeypatch.setattr(SyncService, "sync_gcs", _write_and_explode)
    with TestClient(app, raise_server_exceptions=False) as client:
        asyncio.run(app.state.sync_lock.acquire())
        assert client.post(URL, json=body).status_code == 409
        app.state.sync_lock.release()
        assert not _has_mark(app)

        assert client.post(URL, json=body).status_code == expected_code
        assert _has_mark(app) is marked


def test_mark_compares_the_db_and_wal_files(tmp_path: Path) -> None:
    db_path = tmp_path / "x.db"

    def marks(before: Any, path: Path = db_path) -> bool:
        store = SyncPlanStore()
        mark_changes_not_uploaded(store, path, before)
        return store.has_unfinalized(str(path.resolve()))

    missing = db_files_state(db_path)
    assert not marks(missing)
    db_path.write_bytes(b"1")
    created = db_files_state(db_path)
    assert marks(missing) and not marks(created)
    (tmp_path / "x.db-shm").write_bytes(b"1")  # changed by readers too
    assert not marks(created)
    (tmp_path / "x.db-wal").write_bytes(b"1")
    assert marks(created)

    # A stat that fails for another reason counts as a change.
    unreadable = db_path / "nested.db"  # NotADirectoryError
    assert db_files_state(unreadable) is None
    assert marks(None, unreadable) and marks(None)


def test_manual_sync_after_a_failed_upload_is_unchanged(tmp_path: Path) -> None:
    """POST /sync keeps its behavior: the same retry uploads nothing (known follow-up, not part of F4-1)."""
    app = _make_app(tmp_path)
    bucket = _bucket(app)
    body = {"source": "gcs", "embed": True}
    with TestClient(app, raise_server_exceptions=False) as client:
        bucket.upload_error = ConnectionError("503")
        assert client.post("/api/v1/sync", json=body).status_code == 500
        bucket.upload_error = None
        assert not _has_mark(app)
        again = client.post("/api/v1/sync", json=body)
    assert (again.status_code, again.json()["snapshot_action"]) == (200, None)
    assert bucket.generation_of(SNAPSHOT_BLOB) == 0
