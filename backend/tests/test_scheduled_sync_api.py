"""API tests for POST /api/v1/sync/scheduled: caller check, date window, verdict, HTTP status, and run log (F4-1)."""

from __future__ import annotations

import asyncio
import logging
import datetime as dt
from typing import Any, Mapping
from pathlib import Path
from dataclasses import replace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import get_settings
from tests.fake_gcs import FakeGcsBucket, FakeStorageClient
from app.db.snapshot import SnapshotManager
from app.rag.embedder import GeminiEmbedder
from app.db.connection import init_db, db_session
from app.ingestion.sync_service import SyncService

URL = "/api/v1/sync/scheduled"
SNAPSHOT_BLOB = "search_db/news_search.db.zst"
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


def _make_app(tmp_path: Path, *, tokens: bool = False, oidc: bool = False) -> FastAPI:
    """Snapshot-mode app with one GCS file before the window (20261220) and two inside it (20261221, 20261224)."""
    cfg = replace(
        get_settings(),
        storage_mode="cloud_run_snapshot",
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
        assert "processed=2" in line and "notify=off" in line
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
