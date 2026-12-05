"""Integration tests for 3-source sync, merge rules, and file-fingerprint incremental GCS sync."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from app.config import get_settings
from app.db.connection import db_session
from app.ingestion.sync_service import SyncService


class _FakeGcsBlob:
    def __init__(self, name: str, data: bytes, md5_hash: str) -> None:
        self.name = name
        self._data = data
        self.md5_hash = md5_hash
        self.etag = md5_hash
        self.size = len(data)
        self.downloads = 0

    def exists(self) -> bool:
        return True

    def download_as_bytes(self) -> bytes:
        self.downloads += 1
        return self._data

    def download_to_filename(self, filename: str) -> None:
        self.downloads += 1
        Path(filename).write_bytes(self._data)

    def upload_from_filename(self, filename: str) -> None:
        self._data = Path(filename).read_bytes()


class _FakeGcsBucket:
    def __init__(self) -> None:
        self.blobs: dict[str, _FakeGcsBlob] = {}

    def put_json(self, name: str, payload: object, md5_hash: str) -> _FakeGcsBlob:
        blob = _FakeGcsBlob(name, json.dumps(payload, ensure_ascii=False).encode("utf-8"), md5_hash)
        self.blobs[name] = blob
        return blob

    def list_blobs(self, prefix: str = "") -> list[_FakeGcsBlob]:
        return [b for name, b in sorted(self.blobs.items()) if name.startswith(prefix)]

    def blob(self, name: str) -> _FakeGcsBlob:
        if name not in self.blobs:
            self.blobs[name] = _FakeGcsBlob(name, b"", "empty")
        return self.blobs[name]


class _FakeStorageClient:
    def __init__(self) -> None:
        self.buckets: dict[str, _FakeGcsBucket] = {}

    def bucket(self, name: str) -> _FakeGcsBucket:
        return self.buckets.setdefault(name, _FakeGcsBucket())


def _make_settings(tmp_path: Path, *, storage_mode: str = "local"):
    base = get_settings()
    return replace(
        base,
        storage_mode=storage_mode,  # type: ignore[arg-type]
        db_path=tmp_path / "search.db",
        mcp_local_data_dir=tmp_path / "mcp_data",
        telegram_local_data_dir=tmp_path / "telegram_data",
        gcs_bucket_name="test-bucket",
        gcs_news_data_prefix="news_data",
        gcs_snapshot_blob="search_db/news_search.db.zst",
    )


def test_local_sync_merges_news_categories_summaries_and_twitter_images_translations(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    cfg.mcp_local_data_dir.mkdir(parents=True)
    (cfg.telegram_local_data_dir / "20261001").mkdir(parents=True)

    # Same ZDNet article appears in both semiconductor and computing sections + summarized_news.json
    shared_news = {
        "title": "엔비디아 차세대 칩 공개엔비디아 차세대 칩 공개남혁우 기자3시간 전",
        "url": "https://zdnet.co.kr/view/?no=20261115113033",
        "published_date": "2026-11-15",
        "content": "엔비디아가 차세대 GPU 아키텍처를 공개했다.\n글로벌 AI 인프라 수요가 급증하고 있다.\n남혁우 기자 기자 페이지 구독",
    }
    (cfg.mcp_local_data_dir / "zdnet_semiconductor_articles.json").write_text(
        json.dumps([shared_news], ensure_ascii=False), encoding="utf-8"
    )
    (cfg.mcp_local_data_dir / "zdnet_computing_articles.json").write_text(
        json.dumps([shared_news], ensure_ascii=False), encoding="utf-8"
    )
    (cfg.mcp_local_data_dir / "summarized_news.json").write_text(
        json.dumps(
            [
                {
                    "title": shared_news["title"],
                    "date": "2026-11-15",
                    "url": shared_news["url"],
                    "summary": "- 엔비디아가 차세대 GPU를 공개했습니다.",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Twitter raw posts (with image_urls) + summarized_posts_agg.json (with Korean translation & summary, no images)
    (cfg.mcp_local_data_dir / "pequityresearch_posts.json").write_text(
        json.dumps(
            {
                "data": [
                    {
                        "url": "https://x.com/pequityresearch/status/2128278467829441017",
                        "id": "2128278467829441017",
                        "created_at": "2026-12-03T00:01:42.000Z",
                        "text": "Google TPU shipments are expected to double each year till 2028.",
                        "image_urls": ["https://pbs.twimg.com/media/HYkp_FnXIAAl1xU?format=jpg&name=large"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (cfg.mcp_local_data_dir / "summarized_posts_agg.json").write_text(
        json.dumps(
            [
                {
                    "url": "https://x.com/PEQUITYRESEARCH/status/2128278467829441017",
                    "id": "2128278467829441017",
                    "created_at": "2026-12-03T00:01:42.000Z",
                    "text": "Google TPU shipments are expected to double each year till 2028.",
                    "translated_text": "다음은 자연스러운 한국어 번역입니다:\n\n---\n\n구글 TPU 출하량은 2028년까지 매년 두 배 증가할 전망이다.",
                    "title": "구글 TPU 출하량 급증 전망",
                    "summary": "* 구글 TPU 출하량이 매년 두 배로 증가할 전망입니다.",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Telegram data with 1 valid message + 1 empty photo sub-message
    (cfg.telegram_local_data_dir / "20261001" / "telegram_bumgore_20261001.json").write_text(
        json.dumps(
            [
                {
                    "id": 55036,
                    "date": "2026-10-01T23:15:18+00:00",
                    "text": "메모리 마켓 업데이트\n\nDRAM 수급은 CY28까지 타이트합니다.",
                    "views": 4360,
                    "forwards": 54,
                    "url": "https://t.me/bumgore/55036",
                    "has_media": False,
                    "media_type": None,
                },
                {
                    "id": 55037,
                    "date": "2026-10-01T23:15:19+00:00",
                    "text": "",
                    "views": 100,
                    "forwards": 1,
                    "url": "https://t.me/bumgore/55037",
                    "has_media": True,
                    "media_type": "photo",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    service = SyncService(cfg)
    first = service.sync_local()
    assert first.errors == []
    assert first.processed_files == 6
    assert first.skipped_files == 0
    assert first.inserted_count == 3
    assert first.skipped_records == 1  # Empty Telegram photo sub-message

    with db_session(cfg.db_path, settings=cfg) as conn:
        news_row = conn.execute("SELECT * FROM contents WHERE source_type = 'news'").fetchone()
        assert news_row["title"] == "엔비디아 차세대 칩 공개"
        assert news_row["author"] == "남혁우"
        assert json.loads(news_row["categories"]) == ["컴퓨팅", "반도체"] or set(
            json.loads(news_row["categories"])
        ) == {"반도체", "컴퓨팅"}
        assert news_row["summary"] == "- 엔비디아가 차세대 GPU를 공개했습니다."
        assert "글로벌 AI 인프라 수요가 급증하고 있다." in news_row["clean_content"]

        tw_row = conn.execute("SELECT * FROM contents WHERE source_type = 'twitter'").fetchone()
        assert tw_row["source"] == "pequityresearch"
        assert tw_row["source_label"] == "@pequityresearch"
        assert tw_row["title"] == "구글 TPU 출하량 급증 전망"
        assert tw_row["clean_content"] == "구글 TPU 출하량은 2028년까지 매년 두 배 증가할 전망이다."
        assert "Google TPU shipments" in tw_row["original_text"]
        assert json.loads(tw_row["image_urls"]) == [
            "https://pbs.twimg.com/media/HYkp_FnXIAAl1xU?format=jpg&name=large"
        ]

        tg_row = conn.execute("SELECT * FROM contents WHERE source_type = 'telegram'").fetchone()
        assert tg_row["source"] == "bumgore"
        assert tg_row["source_label"] == "시장이야기 by 제이슨 (@bumgore)"
        assert tg_row["title"] == "메모리 마켓 업데이트"
        assert json.loads(tg_row["metadata"])["views"] == 4360

    # Re-running sync_local without file changes skips every file.
    second = service.sync_local()
    assert second.processed_files == 0
    assert second.skipped_files == 6

    # Re-running with force=True must not clobber Korean translation with raw English from *_posts.json.
    forced = service.sync_local(force=True)
    assert forced.processed_files == 6
    with db_session(cfg.db_path, settings=cfg) as conn:
        tw_row = conn.execute("SELECT title, clean_content, image_urls FROM contents WHERE source_type = 'twitter'").fetchone()
        assert tw_row["clean_content"] == "구글 TPU 출하량은 2028년까지 매년 두 배 증가할 전망이다."
        assert len(json.loads(tw_row["image_urls"])) == 1


def test_gcs_incremental_sync_catches_late_manual_telegram_uploads_and_snapshot_upload(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, storage_mode="cloud_run_snapshot")
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    # Day 1: Automated news file uploaded to 20261020 folder
    news_blob = bucket.put_json(
        "news_data/20261020/etnews_it_articles.json",
        [
            {
                "title": "HBM4 공급 확대",
                "url": "https://etnews.com/20261020000001",
                "published_date": "2026-10-20",
                "content": "HBM4 양산 일정이 앞당겨지고 있다.",
            }
        ],
        md5_hash="hash_news_v1",
    )

    service = SyncService(cfg, storage_client=fake_gcs)
    res1 = service.sync_gcs(date_from="20261020", date_to="20261020")
    assert res1.processed_files == 1
    assert res1.inserted_count == 1
    assert res1.snapshot_action == "uploaded"
    assert news_blob.downloads == 1

    # Days later: User manually runs tech_news_telegram and uploads into ALREADY-SYNCED 20261020 folder!
    tele_blob = bucket.put_json(
        "news_data/20261020/telegram_d_ticker_20261020.json",
        [
            {
                "id": 4100,
                "date": "2026-10-20T10:00:00+00:00",
                "text": "AI 모델 평가 벤치마크 분석\n\n최신 추론 모델 성능 비교 정리.",
                "views": 5100,
                "forwards": 80,
                "url": "https://t.me/d_ticker/4100",
                "has_media": False,
                "media_type": None,
            }
        ],
        md5_hash="hash_tele_v1",
    )

    # Incremental sync must skip news_blob (0 extra downloads) and ingest tele_blob!
    res2 = service.sync_gcs(date_from="20261020", date_to="20261020")
    assert res2.skipped_files == 1
    assert res2.processed_files == 1
    assert res2.inserted_count == 1
    assert res2.by_source_type["telegram"] == 1
    assert res2.snapshot_action == "uploaded"
    assert news_blob.downloads == 1  # Never downloaded a second time!
    assert tele_blob.downloads == 1

    # Third sync with no changes skips both files and skips snapshot upload.
    res3 = service.sync_gcs(date_from="20261020", date_to="20261020")
    assert res3.skipped_files == 2
    assert res3.processed_files == 0
    assert res3.snapshot_action is None

    # Fourth sync: user re-runs telegram script for 20261020 adding a new message (new md5_hash).
    tele_blob_v2 = bucket.put_json(
        "news_data/20261020/telegram_d_ticker_20261020.json",
        [
            {
                "id": 4100,
                "date": "2026-10-20T10:00:00+00:00",
                "text": "AI 모델 평가 벤치마크 분석\n\n최신 추론 모델 성능 비교 정리.",
                "views": 5900,
                "forwards": 95,
                "url": "https://t.me/d_ticker/4100",
                "has_media": False,
                "media_type": None,
            },
            {
                "id": 4101,
                "date": "2026-10-20T14:00:00+00:00",
                "text": "DRAM 계약가 상승세 점검\n\n서버용 DDR5 수요 견조.",
                "views": 3200,
                "forwards": 40,
                "url": "https://t.me/d_ticker/4101",
                "has_media": False,
                "media_type": None,
            },
        ],
        md5_hash="hash_tele_v2",
    )

    res4 = service.sync_gcs(date_from="20261020", date_to="20261020")
    assert res4.skipped_files == 1
    assert res4.processed_files == 1
    assert res4.inserted_count == 1
    assert res4.updated_count == 1  # id=4100 views updated from 5100 -> 5900
    assert tele_blob_v2.downloads == 1

    with db_session(cfg.db_path, settings=cfg) as conn:
        total = conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0]
        assert total == 3
        views = json.loads(
            conn.execute("SELECT metadata FROM contents WHERE external_id = '4100'").fetchone()["metadata"]
        )["views"]
        assert views == 5900


def test_sync_refreshes_stale_source_labels_on_incremental_and_force_sync(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    cfg.mcp_local_data_dir.mkdir(parents=True)
    (cfg.telegram_local_data_dir / "20261001").mkdir(parents=True)

    (cfg.telegram_local_data_dir / "20261001" / "telegram_bornlupin_20261001.json").write_text(
        json.dumps(
            [
                {
                    "id": 9001,
                    "date": "2026-10-01T12:00:00+00:00",
                    "text": "반도체 업황 메모\n\nHBM 수요가 견조합니다.",
                    "views": 1200,
                    "forwards": 10,
                    "url": "https://t.me/bornlupin/9001",
                    "has_media": False,
                    "media_type": None,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    service = SyncService(cfg)
    first = service.sync_local(scope="telegram")
    assert first.inserted_count == 1

    # Simulate an older DB row ingested before TELEGRAM_CHANNEL_META was updated.
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            "UPDATE contents SET source_label = '@bornlupin' WHERE source_type = 'telegram' AND source = 'bornlupin'"
        )

    # Even when the source file fingerprint is unchanged (skipped), sync aligns stale source_label.
    second = service.sync_local(scope="telegram")
    assert second.skipped_files == 1
    assert second.processed_files == 0
    assert second.updated_count == 1
    assert second.by_source_type["telegram"] == 1

    with db_session(cfg.db_path, settings=cfg) as conn:
        label = conn.execute("SELECT source_label FROM contents WHERE source = 'bornlupin'").fetchone()["source_label"]
        assert label == "루팡 (@bornlupin)"

    # Subsequent sync without changes is a pure no-op (0 updates).
    third = service.sync_local(scope="telegram")
    assert third.skipped_files == 1
    assert third.updated_count == 0

    # Force upsert also updates source_label directly in _upsert_content.
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            "UPDATE contents SET source_label = '@bornlupin' WHERE source_type = 'telegram' AND source = 'bornlupin'"
        )
    forced = service.sync_local(scope="telegram", force=True)
    assert forced.processed_files == 1
    assert forced.updated_count == 1
    with db_session(cfg.db_path, settings=cfg) as conn:
        label = conn.execute("SELECT source_label FROM contents WHERE source = 'bornlupin'").fetchone()["source_label"]
        assert label == "루팡 (@bornlupin)"
