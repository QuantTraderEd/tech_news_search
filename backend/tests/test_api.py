"""FastAPI integration tests for /api/v1 endpoints, CORS, validation, and optional token auth."""

from __future__ import annotations

import os
import json
import time
from typing import Any
from pathlib import Path
from dataclasses import replace

from fastapi.testclient import TestClient

from app.main import create_app
from app.config import get_settings
from tests.fake_gcs import FakeStorageClient
from app.db.snapshot import SnapshotManager
from app.db.connection import init_db, db_session


def _make_test_app(
    tmp_path: Path,
    *,
    app_access_token: str | None = None,
    sync_api_token: str | None = None,
    storage_mode: str = "local",
    storage_client: Any | None = None,
):
    base = get_settings()
    cfg = replace(
        base,
        storage_mode=storage_mode,  # type: ignore[arg-type]
        db_path=tmp_path / "api_test.db",
        gcs_bucket_name="test-bucket",
        gcs_snapshot_blob="search_db/news_search.db.zst",
        mcp_local_data_dir=tmp_path / "mcp_data",
        telegram_local_data_dir=tmp_path / "telegram_data",
        cors_origins=("http://localhost:5173",),
        app_access_token=app_access_token,
        sync_api_token=sync_api_token,
    )
    cfg.mcp_local_data_dir.mkdir(parents=True, exist_ok=True)
    (cfg.telegram_local_data_dir / "20261001").mkdir(parents=True, exist_ok=True)

    (cfg.mcp_local_data_dir / "zdnet_semiconductor_articles.json").write_text(
        json.dumps(
            [
                {
                    "title": "HBM4 양산 본격화HBM4 양산 본격화박수형 기자2시간 전",
                    "url": "https://zdnet.co.kr/view/?no=20261115000001",
                    "published_date": "2026-11-15",
                    "content": "엔비디아 차세대 GPU에 탑재될 HBM4 양산이 본격화된다.",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (cfg.mcp_local_data_dir / "pequityresearch_posts.json").write_text(
        json.dumps(
            {
                "data": [
                    {
                        "url": "https://x.com/pequityresearch/status/9001",
                        "id": "9001",
                        "created_at": "2026-12-03T00:01:42.000Z",
                        "text": "NVIDIA Blackwell Ultra demand remains robust across hyperscalers.",
                        "image_urls": ["https://pbs.twimg.com/media/img1.jpg"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (cfg.telegram_local_data_dir / "20261001" / "telegram_bumgore_20261001.json").write_text(
        json.dumps(
            [
                {
                    "id": 55036,
                    "date": "2026-10-01T23:15:18+00:00",
                    "text": "메모리 마켓 업데이트\n\nDRAM 가격 상승 추이가 지속되고 있습니다.",
                    "views": 4360,
                    "forwards": 54,
                    "url": "https://t.me/bumgore/55036",
                    "has_media": False,
                    "media_type": None,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return create_app(settings=cfg, storage_client=storage_client)


def test_api_endpoints_sync_search_detail_stats_and_cors(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)

    with TestClient(app) as client:
        # Root & OpenAPI schema
        assert client.get("/").status_code == 200
        assert client.get("/openapi.json").status_code == 200

        # Health before sync
        h0 = client.get("/api/v1/health")
        assert h0.status_code == 200
        assert h0.json()["totals"]["all"] == 0

        # Trigger local sync via POST /api/v1/sync
        sync_res = client.post("/api/v1/sync", json={"source": "local"})
        assert sync_res.status_code == 200
        sync_data = sync_res.json()
        assert sync_data["inserted_count"] == 3
        assert sync_data["by_source_type"] == {"news": 1, "twitter": 1, "telegram": 1}

        # Second sync skips unchanged files
        sync_res2 = client.post("/api/v1/sync", json={"source": "local"})
        assert sync_res2.status_code == 200
        assert sync_res2.json()["skipped_files"] == 3
        assert sync_res2.json()["processed_files"] == 0

        # Search across News + Twitter with Korean query ("엔비디아" -> expands to NVIDIA)
        s_res = client.get("/api/v1/search", params={"q": "엔비디아"})
        assert s_res.status_code == 200
        s_data = s_res.json()
        assert s_data["total"] == 2
        assert s_data["facets"] == {"all": 2, "news": 1, "twitter": 1, "telegram": 0}
        assert "NVIDIA" in s_data["query"]["expanded_terms"]

        # Search Telegram channel specifically
        tg_res = client.get(
            "/api/v1/search",
            params={"q": "DRAM", "source_type": "telegram", "telegram_channel": "bumgore"},
        )
        assert tg_res.status_code == 200
        assert tg_res.json()["total"] == 1
        item_id = tg_res.json()["items"][0]["id"]

        # Detail endpoint (200 & 404)
        detail_res = client.get(f"/api/v1/contents/{item_id}")
        assert detail_res.status_code == 200
        assert detail_res.json()["source_label"] == "시장이야기 by 제이슨 (@bumgore)"
        assert detail_res.json()["metadata"]["views"] == 4360
        assert client.get("/api/v1/contents/999999").status_code == 404

        # Stats endpoint
        stats_res = client.get("/api/v1/stats")
        assert stats_res.status_code == 200
        stats = stats_res.json()
        assert stats["totals"]["all"] == 3
        assert stats["news_sources"][0]["source"] == "zdnet"
        assert stats["twitter_users"][0]["source"] == "pequityresearch"
        assert stats["telegram_channels"][0]["source"] == "bumgore"

        # Invalid dates return 422
        assert client.get("/api/v1/search", params={"date_from": "2026-13-99"}).status_code == 422
        assert (
            client.get("/api/v1/search", params={"date_from": "2026-12-10", "date_to": "2026-12-01"}).status_code
            == 422
        )

        # CORS preflight allows configured frontend origin
        cors_res = client.options(
            "/api/v1/search",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert cors_res.status_code == 200
        assert cors_res.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_optional_app_and_sync_token_authentication(tmp_path: Path) -> None:
    app = _make_test_app(
        tmp_path,
        app_access_token="my-app-secret",
        sync_api_token="my-sync-secret",
    )

    with TestClient(app) as client:
        # Health remains open for Cloud Run health probes; stats stays token-protected
        health_res = client.get("/api/v1/health")
        assert health_res.status_code == 200
        assert set(health_res.json()) == {"status", "storage_mode", "totals", "last_synced_at"}
        assert client.get("/api/v1/stats").status_code == 401
        assert client.get("/api/v1/stats", headers={"X-Access-Token": "my-app-secret"}).status_code == 200

        # Search requires APP_ACCESS_TOKEN
        assert client.get("/api/v1/search").status_code == 401
        assert client.get("/api/v1/search", headers={"X-Access-Token": "wrong"}).status_code == 401
        assert client.get("/api/v1/search", headers={"X-Access-Token": "my-app-secret"}).status_code == 200
        assert (
            client.get("/api/v1/search", headers={"Authorization": "Bearer my-app-secret"}).status_code == 200
        )

        # Sync requires both APP_ACCESS_TOKEN and SYNC_API_TOKEN when both are set
        assert (
            client.post(
                "/api/v1/sync",
                json={"source": "local"},
                headers={"X-Access-Token": "my-app-secret"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/v1/sync",
                json={"source": "local"},
                headers={
                    "X-Access-Token": "my-app-secret",
                    "X-Sync-Token": "my-sync-secret",
                },
            ).status_code
            == 200
        )


def _age_db_files(db_path: Path) -> None:
    old_ns = time.time_ns() - 60 * 1_000_000_000
    for suffix in ("", "-wal"):
        target = Path(f"{db_path}{suffix}")
        if target.exists():
            os.utime(target, ns=(old_ns, old_ns))


def test_health_and_stats_cache_reflects_sync_immediately(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    db_path = tmp_path / "api_test.db"

    with TestClient(app) as client:
        _age_db_files(db_path)
        for _ in range(2):  # second round is served from the cache
            health = client.get("/api/v1/health").json()
            stats = client.get("/api/v1/stats").json()
            assert health["status"] == "ok"
            assert health["storage_mode"] == "local"
            assert health["totals"]["all"] == stats["totals"]["all"] == 0
            assert health["last_synced_at"] is stats["last_synced_at"] is None

        assert client.post("/api/v1/sync", json={"source": "local"}).status_code == 200

        health = client.get("/api/v1/health").json()
        stats = client.get("/api/v1/stats").json()
        assert health["totals"] == stats["totals"]
        assert health["totals"]["all"] == 3
        assert health["last_synced_at"] is not None
        assert health["last_synced_at"] == stats["last_synced_at"]
        assert {c["source"] for c in stats["telegram_channels"]} == {"bumgore"}


def test_sync_returns_409_when_snapshot_changes_during_sync_and_retry_reloads(tmp_path: Path) -> None:
    (tmp_path / "ext").mkdir()
    fake_gcs = FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    app = _make_test_app(tmp_path, storage_mode="cloud_run_snapshot", storage_client=fake_gcs)

    # An external writer (local developer) with one document of its own.
    ext_cfg = replace(app.state.settings, storage_mode="local", db_path=tmp_path / "ext" / "ext.db")
    init_db(ext_cfg.db_path, settings=ext_cfg)
    with db_session(ext_cfg.db_path, settings=ext_cfg, commit=True) as conn:
        conn.execute(
            """
            INSERT INTO contents (
                canonical_url, url, external_id, source_type, source, source_label, source_group,
                categories, author, published_date, published_at, title, summary, clean_content,
                original_text, image_urls, metadata, collected_ymd, created_at, updated_at
            ) VALUES ('https://etnews.com/ext', 'https://etnews.com/ext', 'ext', 'news', 'etnews', '전자신문',
                      'news', '[]', '', '2026-12-01', '2026-12-01T00:00:00+00:00', '외부 문서', NULL, '본문',
                      '', '[]', '{}', '20261201', '2026-12-08T00:00:00Z', '2026-12-08T00:00:00Z')
            """
        )

    def _external_upload(_name: str) -> None:
        bucket.before_upload = None  # one-shot: publish right before the instance's own upload
        SnapshotManager(ext_cfg, storage_client=fake_gcs).upload_snapshot(force=True)

    with TestClient(app) as client:  # lifespan bootstrap: no snapshot -> empty DB, generation 0
        bucket.before_upload = _external_upload
        conflict = client.post("/api/v1/sync", json={"source": "local"})
        assert conflict.status_code == 409
        detail = conflict.json()["detail"]
        assert "generation 0" in detail
        assert "gs://test-bucket/search_db/news_search.db.zst" in detail
        assert "다시 동기화" in detail
        assert bucket.generation_of("search_db/news_search.db.zst") == 1  # external snapshot preserved

        retry = client.post("/api/v1/sync", json={"source": "local"})
        assert retry.status_code == 200
        data = retry.json()
        assert data["snapshot_reload"] == "0->1"
        assert data["snapshot_action"] == "reloaded+uploaded"
        assert data["snapshot_generation"] == 2
        assert data["inserted_count"] == 3
        assert client.get("/api/v1/health").json()["totals"]["all"] == 4


def test_sync_dry_run_previews_without_writes_or_cache_invalidation(tmp_path: Path, monkeypatch) -> None:
    app = _make_test_app(tmp_path)

    with TestClient(app) as client:
        repo = app.state.repository
        invalidations: list[int] = []
        original_invalidate = repo.invalidate_cache

        def _counting_invalidate() -> None:
            invalidations.append(1)
            original_invalidate()

        monkeypatch.setattr(repo, "invalidate_cache", _counting_invalidate)

        preview = client.post("/api/v1/sync", json={"source": "local", "dry_run": True, "embed": True})
        assert preview.status_code == 200
        data = preview.json()
        assert data["dry_run"] is True
        assert (data["scanned_files"], data["skipped_files"], data["pending_files"]) == (3, 0, 3)
        assert (data["new_files"], data["changed_files"], data["forced_files"]) == (3, 0, 0)
        assert data["pending_by_source_type"] == {"news": 1, "twitter": 1, "telegram": 1}
        assert data["pending_embeds"] == 0
        assert (data["processed_files"], data["upserted_count"], data["embedded_count"]) == (0, 0, 0)
        assert invalidations == []

        health = client.get("/api/v1/health").json()
        assert health["totals"]["all"] == 0
        assert health["last_synced_at"] is None  # no sync_history row was written

        real = client.post("/api/v1/sync", json={"source": "local"})
        assert real.status_code == 200
        real_data = real.json()
        assert real_data["dry_run"] is False
        assert (real_data["inserted_count"], real_data["new_files"], real_data["pending_files"]) == (3, 3, 3)
        assert invalidations == [1]
        synced_at = client.get("/api/v1/health").json()["last_synced_at"]
        assert synced_at is not None

        again = client.post("/api/v1/sync", json={"dry_run": True, "force": True}).json()
        assert (again["skipped_files"], again["forced_files"], again["pending_files"]) == (0, 3, 3)
        assert again["pending_embeds"] == 3
        assert invalidations == [1]
        health_after = client.get("/api/v1/health").json()
        assert health_after["totals"]["all"] == 3
        assert health_after["last_synced_at"] == synced_at


def test_sync_dry_run_requires_tokens_and_respects_running_sync_lock(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path, sync_api_token="sync-secret")

    with TestClient(app) as client:
        assert client.post("/api/v1/sync", json={"dry_run": True}).status_code == 401
        ok = client.post("/api/v1/sync", json={"dry_run": True}, headers={"X-Sync-Token": "sync-secret"})
        assert ok.status_code == 200
        assert ok.json()["dry_run"] is True

        class _HeldLock:
            def locked(self) -> bool:
                return True

        app.state.sync_lock = _HeldLock()  # a real sync is in progress
        busy = client.post("/api/v1/sync", json={"dry_run": True}, headers={"X-Sync-Token": "sync-secret"})
        assert busy.status_code == 409


def test_sync_api_client_driven_3stage_paging_and_429_retry_after(tmp_path: Path) -> None:
    from app.rag.embedder import GeminiEmbedder

    calls = {"n": 0}
    sleeps: list[float] = []

    class _Fake429Error(Exception):
        code = 429
        details = {
            "error": {
                "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7s"}]
            }
        }

    def fake_embed_fn(texts: list[str], task_type: str) -> list[list[float]]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise _Fake429Error("RESOURCE_EXHAUSTED")
        return [[1.0] + [0.0] * 767 for _ in texts]

    app = _make_test_app(tmp_path)
    app.state.embedder = GeminiEmbedder(
        settings=app.state.settings,
        embed_fn=fake_embed_fn,
        sleep_fn=lambda sec: sleeps.append(sec),
    )

    with TestClient(app) as client:
        # Stage 1: dry_run -> returns plan_id and pending_files=3.
        plan = client.post("/api/v1/sync", json={"source": "local", "dry_run": True}).json()
        assert plan["dry_run"] is True
        assert plan["plan_id"]
        assert (plan["pending_files"], plan["has_more_files"], plan["finalized"]) == (3, True, False)

        # Stage 2: file paging (2 + 1 files), finalize=False.
        p1 = client.post(
            "/api/v1/sync",
            json={
                "source": "local",
                "max_files": 2,
                "plan_id": plan["plan_id"],
                "time_budget_sec": 30,
                "embed": False,
                "upload_snapshot": False,
                "finalize": False,
            },
        ).json()
        assert (p1["processed_files"], p1["has_more_files"], p1["remaining_files"], p1["finalized"]) == (
            2,
            True,
            1,
            False,
        )
        assert p1["next_cursor"]

        p2 = client.post(
            "/api/v1/sync",
            json={
                "source": "local",
                "max_files": 2,
                "cursor": p1["next_cursor"],
                "plan_id": p1["plan_id"],
                "time_budget_sec": 30,
                "embed": False,
                "upload_snapshot": False,
                "finalize": False,
            },
        ).json()
        assert (p2["processed_files"], p2["has_more_files"], p2["remaining_files"], p2["finalized"]) == (
            1,
            False,
            0,
            False,
        )
        assert p2["next_cursor"] is None

        # Stage 3: embedding paging (2 docs ok -> 429 retry_after_sec=8.0 -> remaining 1 doc ok).
        e1 = client.post(
            "/api/v1/sync",
            json={
                "source": "local",
                "max_files": 0,
                "plan_id": p2["plan_id"],
                "time_budget_sec": 30,
                "embed": True,
                "max_embed": 2,
                "upload_snapshot": False,
                "finalize": False,
            },
        ).json()
        assert (e1["embedded_count"], e1["has_more_embeds"], e1["remaining_embeds"], e1["retry_after_sec"]) == (
            2,
            True,
            1,
            None,
        )

        e2 = client.post(
            "/api/v1/sync",
            json={
                "source": "local",
                "max_files": 0,
                "plan_id": p2["plan_id"],
                "time_budget_sec": 30,
                "embed": True,
                "max_embed": 2,
                "upload_snapshot": False,
                "finalize": False,
            },
        ).json()
        assert sleeps == []
        assert (e2["embedded_count"], e2["has_more_embeds"], e2["retry_after_sec"], e2["errors"]) == (
            0,
            True,
            8.0,
            [],
        )

        e3 = client.post(
            "/api/v1/sync",
            json={
                "source": "local",
                "max_files": 0,
                "plan_id": p2["plan_id"],
                "time_budget_sec": 30,
                "embed": True,
                "max_embed": 2,
                "upload_snapshot": False,
                "finalize": False,
            },
        ).json()
        assert (e3["embedded_count"], e3["has_more_embeds"], e3["remaining_embeds"]) == (1, False, 0)

        # Finalize once.
        fin = client.post(
            "/api/v1/sync",
            json={
                "source": "local",
                "max_files": 0,
                "plan_id": p2["plan_id"],
                "embed": False,
                "upload_snapshot": True,
                "finalize": True,
            },
        ).json()
        assert fin["finalized"] is True

        health = client.get("/api/v1/health").json()
        assert (health["totals"]["all"], health["totals"]["embedded"]) == (3, 3)
        assert health["last_synced_at"] is not None

        with db_session(app.state.settings.db_path, settings=app.state.settings, read_only=True) as conn:
            rows = conn.execute(
                "SELECT processed_files, upserted_count, embedded_count FROM sync_history"
            ).fetchall()
        assert len(rows) == 1
        assert tuple(rows[0]) == (3, 3, 3)


class _RagDouble:
    """Stand-in for app.state.rag_service that records cache calls (optionally without release_db_handles)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def invalidate_cache(self) -> None:
        self.calls.append("invalidate_cache")


class _ReleasingRagDouble(_RagDouble):
    def release_db_handles(self) -> None:
        self.calls.append("release_db_handles")


def test_sync_reload_releases_rag_db_handles_or_falls_back_to_invalidate(tmp_path: Path) -> None:
    """DEV_PLAN_I5_8 §7.1-17: POST /sync that reloads a snapshot closes the RAG DB handles before and after."""
    (tmp_path / "ext").mkdir()
    fake_gcs = FakeStorageClient()
    app = _make_test_app(tmp_path, storage_mode="cloud_run_snapshot", storage_client=fake_gcs)
    ext_cfg = replace(app.state.settings, storage_mode="local", db_path=tmp_path / "ext" / "ext.db")
    init_db(ext_cfg.db_path, settings=ext_cfg)

    def external_upload() -> None:
        SnapshotManager(ext_cfg, storage_client=fake_gcs).upload_snapshot(force=True)

    with TestClient(app) as client:  # lifespan bootstrap: no snapshot -> empty DB, generation 0
        releasing = _ReleasingRagDouble()
        app.state.rag_service = releasing
        external_upload()  # gen 1
        first = client.post("/api/v1/sync", json={"source": "local"})
        assert first.status_code == 200
        assert first.json()["snapshot_reload"] == "0->1"
        # before + after the reload, then the usual post-sync invalidation in the endpoint's finally block
        assert releasing.calls == ["release_db_handles", "release_db_handles", "invalidate_cache"]

        legacy = _RagDouble()
        app.state.rag_service = legacy
        external_upload()  # gen 3 (the sync above uploaded gen 2)
        second = client.post("/api/v1/sync", json={"source": "local"})
        assert second.status_code == 200
        assert second.json()["snapshot_reload"] == "2->3"
        assert legacy.calls == ["invalidate_cache"] * 3

        # No reload -> no extra release.
        app.state.rag_service = releasing
        releasing.calls.clear()
        third = client.post("/api/v1/sync", json={"source": "local"})
        assert third.status_code == 200
        assert third.json()["snapshot_reload"] is None
        assert releasing.calls == ["invalidate_cache"]


def test_search_api_telegram_engagement_sort_and_validation(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    # Add two more Telegram messages to the existing fixture directory so views #1 != forwards #1.
    tg_file = tmp_path / "telegram_data" / "20261001" / "telegram_d_ticker_20261001.json"
    tg_file.write_text(
        json.dumps(
            [
                {
                    "id": 9001,
                    "date": "2026-10-01T10:00:00+00:00",
                    "text": "조회수 1위 속보\n\nDRAM 수급 타이트 이슈",
                    "views": 25000,
                    "forwards": 80,
                    "url": "https://t.me/d_ticker/9001",
                    "has_media": False,
                    "media_type": None,
                },
                {
                    "id": 9002,
                    "date": "2026-10-01T12:00:00+00:00",
                    "text": "공유수 1위 심층 정리\n\nDRAM HBM4 사이클 정리",
                    "views": 12000,
                    "forwards": 420,
                    "url": "https://t.me/d_ticker/9002",
                    "has_media": False,
                    "media_type": None,
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/sync", json={"source": "local"}).status_code == 200

        # Telegram views sort
        v_res = client.get("/api/v1/search", params={"source_type": "telegram", "sort": "views"})
        assert v_res.status_code == 200
        v_data = v_res.json()
        assert v_data["query"]["sort"] == "views"
        assert [item["metadata"]["views"] for item in v_data["items"]] == [25000, 12000, 4360]

        # Telegram forwards sort
        f_res = client.get("/api/v1/search", params={"source_type": "telegram", "sort": "forwards"})
        assert f_res.status_code == 200
        f_data = f_res.json()
        assert f_data["query"]["sort"] == "forwards"
        assert [item["metadata"]["forwards"] for item in f_data["items"]] == [420, 80, 54]

        # Non-Telegram scope falls back cleanly (empty q -> latest, non-empty q -> relevance)
        news_fallback = client.get("/api/v1/search", params={"source_type": "news", "sort": "views"})
        assert news_fallback.status_code == 200
        assert news_fallback.json()["query"]["sort"] == "latest"

        all_q_fallback = client.get(
            "/api/v1/search", params={"source_type": "all", "q": "DRAM", "sort": "forwards"}
        )
        assert all_q_fallback.status_code == 200
        assert all_q_fallback.json()["query"]["sort"] == "relevance"

        # Invalid sort parameter still rejected with 422
        bad_res = client.get("/api/v1/search", params={"source_type": "telegram", "sort": "invalid"})
        assert bad_res.status_code == 422


def test_integers_outside_sqlite_range_are_rejected_with_422(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    int64_max = 2**63 - 1
    with TestClient(app) as client:
        # In range but absent: still 404.
        for content_id in (int64_max, 0, -1, -(2**63)):
            assert client.get(f"/api/v1/contents/{content_id}").status_code == 404
            assert client.get(f"/api/v1/contents/{content_id}/similar").status_code == 404

        for content_id in (int64_max + 1, -(2**63) - 1, int("9" * 30)):
            for suffix in ("", "/similar"):
                response = client.get(f"/api/v1/contents/{content_id}{suffix}")
                assert response.status_code == 422, response.text
                assert response.json()["detail"][0]["loc"] == ["path", "content_id"]

        # page: OFFSET = (page - 1) * size must fit in SQLite INTEGER.
        max_page = int64_max // 100
        assert client.get("/api/v1/search", params={"page": max_page, "size": 100}).status_code == 200
        for page in (max_page + 1, int("9" * 20)):
            response = client.get("/api/v1/search", params={"q": "AI", "page": page})
            assert response.status_code == 422, response.text
            assert response.json()["detail"][0]["loc"] == ["query", "page"]


def test_search_api_has_images_filter_after_a_real_sync(tmp_path: Path) -> None:
    """F2-4: `has_images=true` keeps the X posts whose synced `image_urls` is not the empty list."""
    app = _make_test_app(tmp_path)
    posts = [
        {"id": "9101", "text": "NVIDIA post without the image_urls key at all."},
        {"id": "9102", "text": "NVIDIA post with an empty image list.", "image_urls": []},
        {"id": "9103", "text": "NVIDIA post whose image list holds only blanks.", "image_urls": ["", "  "]},
        {"id": "9104", "text": "NVIDIA post with a null image list.", "image_urls": None},
        {"id": "9105", "text": "NVIDIA post with two charts.", "image_urls": ["https://pbs.twimg.com/media/c1.jpg", "https://pbs.twimg.com/media/c2.jpg"]},
    ]
    for post in posts:
        post["url"] = f"https://x.com/semianalysis_/status/{post['id']}"
        post["created_at"] = f"2026-12-04T00:0{post['id'][-1]}:00.000Z"
    (tmp_path / "mcp_data" / "semianalysis__posts.json").write_text(
        json.dumps({"data": posts}, ensure_ascii=False), encoding="utf-8"
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/sync", json={"source": "local"}).status_code == 200

        with db_session(tmp_path / "api_test.db", settings=get_settings(), read_only=True) as conn:
            stored = dict(conn.execute("SELECT external_id, image_urls FROM contents WHERE source_type = 'twitter'").fetchall())
        assert {stored[key] for key in ("9101", "9102", "9103", "9104")} == {"[]"}  # the literal the filter compares
        assert len(json.loads(stored["9105"])) == 2

        off = client.get("/api/v1/search", params={"source_type": "twitter"}).json()
        assert off["total"] == 6 and off["query"]["has_images"] is False

        res = client.get("/api/v1/search", params={"source_type": "twitter", "has_images": "true"})
        assert res.status_code == 200
        on = res.json()
        assert on["query"]["has_images"] is True
        assert [(item["url"].rsplit("/", 1)[-1], item["image_count"]) for item in on["items"]] == [("9105", 2), ("9001", 1)]
        assert on["total"] == 2 and on["facets"] == {"all": 4, "news": 1, "twitter": 2, "telegram": 1}

        keyword = client.get("/api/v1/search", params={"q": "NVIDIA", "source_type": "twitter", "has_images": "1"}).json()
        assert keyword["total"] == 2 and keyword["query"]["sort"] == "relevance"

        # Other tabs are not narrowed; a malformed value is rejected like has_summary.
        news = client.get("/api/v1/search", params={"source_type": "news", "has_images": "true"}).json()
        assert news["total"] == 1 and news["facets"]["twitter"] == 2
        assert client.get("/api/v1/search", params={"has_images": "maybe"}).status_code == 422

        spec = client.get("/openapi.json").json()
        names = [param["name"] for param in spec["paths"]["/api/v1/search"]["get"]["parameters"]]
        assert names.index("has_images") == names.index("has_summary") + 1
        assert "has_images" not in spec["components"]["schemas"]["RagAskRequest"]["properties"]
