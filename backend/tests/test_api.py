"""FastAPI integration tests for /api/v1 endpoints, CORS, validation, and optional token auth."""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app


def _make_test_app(
    tmp_path: Path,
    *,
    app_access_token: str | None = None,
    sync_api_token: str | None = None,
):
    base = get_settings()
    cfg = replace(
        base,
        storage_mode="local",
        db_path=tmp_path / "api_test.db",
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

    return create_app(settings=cfg)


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
