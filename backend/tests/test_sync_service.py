"""Integration tests for 3-source sync, merge rules, and file-fingerprint incremental GCS sync."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.config import get_settings
from app.db.connection import db_session
from app.db.snapshot import SnapshotConflictError, SnapshotManager, bootstrap_database
from app.ingestion.sync_service import SyncService
from tests.fake_gcs import FakeStorageClient

# Re-exported for tests/test_telegram_archive.py.
_FakeStorageClient = FakeStorageClient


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


# ---------------------------------------------------------------- I5-1 snapshot generation lock

SNAPSHOT_BLOB = "search_db/news_search.db.zst"


def _telegram_msg(msg_id: int, text: str) -> dict:
    return {
        "id": msg_id,
        "date": "2026-10-20T10:00:00+00:00",
        "text": text,
        "views": 100,
        "forwards": 1,
        "url": f"https://t.me/d_ticker/{msg_id}",
        "has_media": False,
        "media_type": None,
    }


def _write_local_news(cfg, name: str, url: str, title: str) -> None:
    cfg.mcp_local_data_dir.mkdir(parents=True, exist_ok=True)
    (cfg.mcp_local_data_dir / name).write_text(
        json.dumps(
            [{"title": title, "url": url, "published_date": "2026-10-19", "content": f"{title} 본문."}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _urls(cfg) -> set[str]:
    with db_session(cfg.db_path, settings=cfg) as conn:
        return {row[0] for row in conn.execute("SELECT canonical_url FROM contents")}


def test_stale_warm_instance_reloads_newer_snapshot_before_sync_and_merges(tmp_path: Path) -> None:
    for sub in ("dev", "a", "c"):
        (tmp_path / sub).mkdir()
    dev = _make_settings(tmp_path / "dev", storage_mode="local")  # developer's local DB
    inst_a = _make_settings(tmp_path / "a", storage_mode="cloud_run_snapshot")  # warm Cloud Run instance
    fake_gcs = FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    # gen=1: developer publishes the first snapshot (DEV_PLAN §4.6 force upload).
    _write_local_news(dev, "etnews_it_articles.json", "https://etnews.com/1", "HBM4 공급 확대")
    SyncService(dev).sync_local()
    assert SnapshotManager(dev, storage_client=fake_gcs).upload_snapshot(force=True).generation == 1

    # Instance A cold-starts from gen=1 and stays warm.
    boot = bootstrap_database(inst_a, storage_client=fake_gcs)
    assert (boot.action, boot.generation) == ("restored", 1)
    url_1 = next(iter(_urls(inst_a)))

    # gen=2: developer bulk-syncs locally (new document) and force-uploads again.
    _write_local_news(dev, "zdnet_semiconductor_articles.json", "https://zdnet.co.kr/view/?no=2", "DDR5 계약가 상승")
    dev_res = SyncService(dev).sync_local()
    assert dev_res.inserted_count == 1
    assert SnapshotManager(dev, storage_client=fake_gcs).upload_snapshot(force=True).generation == 2
    external_urls = _urls(dev)
    assert len(external_urls) == 2

    # A new GCS source file arrives; the stale instance A syncs it.
    bucket.put_json(
        "news_data/20261020/telegram_d_ticker_20261020.json",
        [_telegram_msg(4100, "AI 모델 평가 벤치마크 분석\n\n최신 추론 모델 성능 비교 정리.")],
        md5_hash="hash_tele_v1",
    )
    res = SyncService(inst_a, storage_client=fake_gcs).sync_gcs(date_from="20261020", date_to="20261020")

    assert res.snapshot_reload == "1->2"
    assert res.snapshot_action == "reloaded+uploaded"
    assert res.inserted_count == 1
    assert res.snapshot_generation == 3
    assert bucket.upload_calls[-1] == (SNAPSHOT_BLOB, 2)  # conditional on the reloaded base
    assert bucket.generation_of(SNAPSHOT_BLOB) == 3
    assert SnapshotManager(inst_a, storage_client=fake_gcs).local_generation() == 3

    # gen=3 keeps the developer's gen=2 documents AND the new incremental document.
    merged = external_urls | {"https://t.me/d_ticker/4100"}
    assert url_1 in merged
    assert _urls(inst_a) == merged
    inst_c = _make_settings(tmp_path / "c", storage_mode="cloud_run_snapshot")
    assert bootstrap_database(inst_c, storage_client=fake_gcs).generation == 3
    assert _urls(inst_c) == merged

    # Same container, next sync: base is already gen=3 -> no reload, conditional upload on 3.
    bucket.put_json(
        "news_data/20261020/telegram_d_ticker_20261020.json",
        [_telegram_msg(4100, "AI 모델 평가 벤치마크 분석\n\n최신 추론 모델 성능 비교 정리."),
         _telegram_msg(4101, "DRAM 계약가 상승세 점검\n\n서버용 DDR5 수요 견조.")],
        md5_hash="hash_tele_v2",
    )
    downloads_before = bucket.download_calls.count(SNAPSHOT_BLOB)
    res2 = SyncService(inst_a, storage_client=fake_gcs).sync_gcs(date_from="20261020", date_to="20261020")
    assert res2.snapshot_reload is None
    assert res2.snapshot_action == "uploaded"
    assert bucket.upload_calls[-1] == (SNAPSHOT_BLOB, 3)
    assert res2.snapshot_generation == 4
    assert bucket.download_calls.count(SNAPSHOT_BLOB) == downloads_before


def test_concurrent_external_upload_during_sync_raises_conflict_then_retry_recovers(tmp_path: Path) -> None:
    for sub in ("ext", "a"):
        (tmp_path / sub).mkdir()
    ext = _make_settings(tmp_path / "ext", storage_mode="local")
    inst_a = _make_settings(tmp_path / "a", storage_mode="cloud_run_snapshot")
    fake_gcs = FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    bootstrap_database(inst_a, storage_client=fake_gcs)  # no snapshot yet -> generation 0
    bucket.put_json(
        "news_data/20261020/telegram_d_ticker_20261020.json",
        [_telegram_msg(4100, "AI 모델 평가 벤치마크 분석\n\n최신 추론 모델 성능 비교 정리.")],
        md5_hash="hash_tele_v1",
    )

    # While A is syncing, someone else publishes a snapshot right before A's upload.
    _write_local_news(ext, "etnews_it_articles.json", "https://etnews.com/77", "외부 업로드 문서")
    SyncService(ext).sync_local()

    def _external_upload(_name: str) -> None:
        bucket.before_upload = None  # one-shot
        SnapshotManager(ext, storage_client=fake_gcs).upload_snapshot(force=True)

    bucket.before_upload = _external_upload
    with pytest.raises(SnapshotConflictError) as excinfo:
        SyncService(inst_a, storage_client=fake_gcs).sync_gcs(date_from="20261020", date_to="20261020")
    assert excinfo.value.expected_generation == 0
    assert bucket.generation_of(SNAPSHOT_BLOB) == 1  # external snapshot survives
    assert SnapshotManager(inst_a, storage_client=fake_gcs).local_generation() == 0

    # Retrying reloads the external snapshot first, re-ingests the file, and uploads gen=2.
    res = SyncService(inst_a, storage_client=fake_gcs).sync_gcs(date_from="20261020", date_to="20261020")
    assert res.snapshot_reload == "0->1"
    assert res.processed_files == 1
    assert res.snapshot_generation == 2
    assert _urls(inst_a) == {"https://etnews.com/77", "https://t.me/d_ticker/4100"}


def test_snapshot_metadata_check_failure_is_reported_and_sync_continues(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_settings(tmp_path, storage_mode="cloud_run_snapshot")
    _write_local_news(cfg, "etnews_it_articles.json", "https://etnews.com/5", "로컬 문서")

    def _boom(self) -> int:
        raise RuntimeError("GCS unavailable")

    monkeypatch.setattr(SnapshotManager, "remote_generation", _boom)
    res = SyncService(cfg, storage_client=FakeStorageClient()).sync_local(upload_snapshot=False)
    assert res.processed_files == 1
    assert res.snapshot_action is None
    assert any(err.startswith("snapshot_check: RuntimeError") for err in res.errors)


def test_local_mode_sync_never_checks_gcs_snapshot(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, storage_mode="local")
    _write_local_news(cfg, "etnews_it_articles.json", "https://etnews.com/6", "로컬 모드 문서")
    fake_gcs = FakeStorageClient()
    res = SyncService(cfg, storage_client=fake_gcs).sync_local()
    assert res.processed_files == 1
    assert res.snapshot_action is None
    assert res.snapshot_generation is None
    assert fake_gcs.buckets == {}
