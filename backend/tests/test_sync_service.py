"""Integration tests for 3-source sync, merge rules, and file-fingerprint incremental GCS sync."""

from __future__ import annotations

import os
import json
import time
import logging
import sqlite3
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

from app.config import get_settings
from tests.fake_gcs import FakeStorageClient
from app.db.snapshot import SnapshotManager, SnapshotConflictError, bootstrap_database
from app.db.connection import db_session
from app.ingestion.sync_service import SyncService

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


def test_sync_mixed_case_channel_file_relabels_fallback_rows_without_duplicates(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    cfg.mcp_local_data_dir.mkdir(parents=True)
    (cfg.telegram_local_data_dir / "20261210").mkdir(parents=True)
    (cfg.telegram_local_data_dir / "20261210" / "telegram_merITz_tech_20261210.json").write_text(
        json.dumps(
            [
                {
                    "id": 19869,
                    "date": "2026-12-10T05:40:02+00:00",
                    "text": "[메리츠증권 전기전자/IT부품 양승수, 김지오]\n\n▶ 11월 대만 TSMC 매출액 발표\n\n(자료: TSMC IR)",
                    "views": 5365,
                    "forwards": 25,
                    "url": "https://t.me/merITz_tech/19869",
                    "has_media": False,
                    "media_type": None,
                    "message_ids": [19869],
                    "photo_urls": [],
                },
                {
                    "id": 19872,
                    "date": "2026-12-10T05:40:56+00:00",
                    "text": "",
                    "views": 5934,
                    "forwards": 36,
                    "url": "https://t.me/merITz_tech/19872",
                    "has_media": True,
                    "media_type": "photo",
                    "message_ids": [19872, 19873],
                    "photo_urls": [],
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    service = SyncService(cfg)
    first = service.sync_local(scope="telegram")
    assert (first.processed_files, first.inserted_count, first.skipped_records) == (1, 1, 1)

    def _rows() -> list[tuple]:
        with db_session(cfg.db_path, settings=cfg) as conn:
            return [
                tuple(r)
                for r in conn.execute(
                    "SELECT id, source, source_label, author, canonical_url, url FROM contents "
                    "WHERE source_type = 'telegram'"
                )
            ]

    rows = _rows()
    assert len(rows) == 1
    doc_id = rows[0][0]
    assert rows[0][1:] == (
        "meritz_tech",
        "메리츠 Tech (@merITz_tech)",
        "@merITz_tech",
        "https://t.me/meritz_tech/19869",
        "https://t.me/merITz_tech/19869",
    )

    # Rows ingested before the channel was in TELEGRAM_CHANNEL_META carry the fallback label '@merITz_tech'.
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE contents SET source_label = '@merITz_tech' WHERE id = ?", (doc_id,))

    # The next sync relabels them even though the file is skipped; a forced re-read keeps the same row.
    second = service.sync_local(scope="telegram")
    assert (second.processed_files, second.updated_count) == (0, 1)
    assert _rows()[0][2] == "메리츠 Tech (@merITz_tech)"
    forced = service.sync_local(scope="telegram", force=True)
    assert (forced.processed_files, forced.inserted_count, forced.updated_count) == (1, 0, 0)
    assert [r[0] for r in _rows()] == [doc_id]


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


# ---------------------------------------------------------------------------------------------
# I4-2 (1단계): dry_run preview — classification metrics and zero side effects
# ---------------------------------------------------------------------------------------------


class _ExplodingEmbedder:
    def embed_pending(self, **_kwargs):  # pragma: no cover - must never be called
        raise AssertionError("dry run must not call the embedder")


def _row_counts(cfg) -> dict[str, int]:
    with db_session(cfg.db_path, settings=cfg, read_only=True) as conn:
        return {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("contents", "synced_files", "sync_history", "content_embeddings")
        }


def _db_file_state(cfg) -> tuple[bytes, int]:
    return cfg.db_path.read_bytes(), cfg.db_path.stat().st_mtime_ns


def _write_local_telegram(cfg, ymd: str, channel: str, messages: list[dict]) -> None:
    folder = cfg.telegram_local_data_dir / ymd
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"telegram_{channel}_{ymd}.json").write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")


def _insert_embedding(cfg, content_id: int) -> None:
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            """
            INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)
            VALUES (?, 'test-model', 768, 'hash', ?, '2026-12-08T00:00:00Z')
            """,
            (content_id, b"\x00" * 16),
        )


def test_local_dry_run_classifies_new_changed_skipped_and_forced_files_without_side_effects(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    _write_local_news(cfg, "etnews_it_articles.json", "https://etnews.com/1", "HBM4 공급 확대")
    _write_local_news(cfg, "zdnet_semiconductor_articles.json", "https://zdnet.co.kr/view/?no=1", "DDR5 계약가")
    _write_local_telegram(cfg, "20261001", "bumgore", [_telegram_msg(55036, "메모리 마켓 업데이트\n\nDRAM 수급 점검.")])
    service = SyncService(cfg, embedder=_ExplodingEmbedder())

    # 1) Empty state: no DB file yet -> everything is new, and the DB file is NOT created.
    first = service.sync_local(dry_run=True, embed=True)
    assert first.dry_run is True
    assert first.errors == []
    assert (first.scanned_files, first.skipped_files, first.pending_files) == (3, 0, 3)
    assert (first.new_files, first.changed_files, first.forced_files) == (3, 0, 0)
    assert first.pending_by_source_type == {"news": 2, "twitter": 0, "telegram": 1}
    assert first.pending_embeds == 0
    assert (first.processed_files, first.inserted_count, first.updated_count, first.embedded_count) == (0, 0, 0, 0)
    assert first.snapshot_action is None
    assert not cfg.db_path.exists()

    # 2) Real sync shares the same plan metrics.
    real = SyncService(cfg).sync_local()
    assert real.dry_run is False
    assert (real.processed_files, real.inserted_count) == (3, 3)
    assert (real.new_files, real.pending_files, real.skipped_files) == (3, 3, 0)

    # 3) One file changes (different size -> new fingerprint), one new Telegram file arrives,
    #    one document gets embedded.
    _write_local_news(cfg, "etnews_it_articles.json", "https://etnews.com/1", "HBM4 공급 확대 — 수정본 기사 제목")
    _write_local_telegram(cfg, "20261002", "d_ticker", [_telegram_msg(4100, "AI 벤치마크 분석\n\n추론 모델 비교.")])
    with db_session(cfg.db_path, settings=cfg) as conn:
        first_id = conn.execute("SELECT MIN(id) FROM contents").fetchone()[0]
    _insert_embedding(cfg, first_id)

    counts_before = _row_counts(cfg)
    file_before = _db_file_state(cfg)

    dry = service.sync_local(dry_run=True, embed=True)
    assert dry.errors == []
    assert (dry.scanned_files, dry.skipped_files, dry.pending_files) == (4, 2, 2)
    assert (dry.new_files, dry.changed_files, dry.forced_files) == (1, 1, 0)
    assert dry.pending_by_source_type == {"news": 1, "twitter": 0, "telegram": 1}
    assert dry.pending_embeds == 2  # 3 documents, 1 embedded
    assert dry.processed_files == 0

    # 4) force=True: same-fingerprint files become "forced" re-ingests, nothing is skipped.
    forced = service.sync_local(dry_run=True, force=True)
    assert (forced.scanned_files, forced.skipped_files, forced.pending_files) == (4, 0, 4)
    assert (forced.new_files, forced.changed_files, forced.forced_files) == (1, 1, 2)
    assert forced.pending_by_source_type == {"news": 2, "twitter": 0, "telegram": 2}

    # Scope/date filters apply to the preview exactly like a real run.
    tele_only = service.sync_local(dry_run=True, scope="telegram", date_from="20261002")
    assert (tele_only.scanned_files, tele_only.pending_files, tele_only.new_files) == (1, 1, 1)
    assert tele_only.pending_by_source_type == {"news": 0, "twitter": 0, "telegram": 1}

    # Zero side effects: no row changed, the main DB file is byte-identical and untouched.
    assert _row_counts(cfg) == counts_before
    assert _db_file_state(cfg) == file_before

    # The real run then processes exactly what the preview announced.
    after = SyncService(cfg).sync_local()
    assert (after.processed_files, after.new_files, after.changed_files, after.skipped_files) == (2, 1, 1, 2)
    assert after.pending_by_source_type == dry.pending_by_source_type


def test_dry_run_treats_uninitialized_db_as_empty(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    _write_local_news(cfg, "etnews_it_articles.json", "https://etnews.com/2", "빈 DB 미리보기")
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    sqlite3.connect(cfg.db_path).close()  # zero-byte / schema-less DB file
    res = SyncService(cfg).sync_local(dry_run=True)
    assert res.errors == []
    assert (res.new_files, res.pending_files, res.pending_embeds) == (1, 1, 0)
    assert cfg.db_path.stat().st_size == 0  # still schema-less: init_db was not run


def test_gcs_dry_run_lists_metadata_only_and_never_reloads_or_uploads_snapshot(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, storage_mode="cloud_run_snapshot")
    fake_gcs = FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    bucket.put_json(
        "news_data/20261020/etnews_it_articles.json",
        [{"title": "HBM4 공급 확대", "url": "https://etnews.com/20261020000001",
          "published_date": "2026-10-20", "content": "HBM4 양산 일정이 앞당겨지고 있다."}],
        md5_hash="hash_news_v1",
    )
    bucket.put_json(
        "news_data/20261020/telegram_d_ticker_20261020.json",
        [_telegram_msg(4100, "AI 모델 평가 벤치마크 분석\n\n최신 추론 모델 성능 비교 정리.")],
        md5_hash="hash_tele_v1",
    )
    service = SyncService(cfg, storage_client=fake_gcs, embedder=_ExplodingEmbedder())
    window = {"date_from": "20261020", "date_to": "20261021"}

    # No DB, no snapshot yet: pure listing, no downloads/uploads, DB file not created.
    first = service.sync_gcs(dry_run=True, embed=True, **window)
    assert first.errors == []
    assert (first.scanned_files, first.new_files, first.pending_files) == (2, 2, 2)
    assert first.pending_by_source_type == {"news": 1, "twitter": 0, "telegram": 1}
    assert first.snapshot_action is None and first.snapshot_reload is None
    assert bucket.download_calls == []
    assert bucket.upload_calls == []
    assert not cfg.db_path.exists()

    real = SyncService(cfg, storage_client=fake_gcs).sync_gcs(**window)
    assert (real.processed_files, real.snapshot_action, real.snapshot_generation) == (2, "uploaded", 1)

    # Telegram file re-uploaded with a new message, a new X file arrives, and someone publishes a
    # newer DB snapshot elsewhere (generation 1 -> 2).
    bucket.put_json(
        "news_data/20261020/telegram_d_ticker_20261020.json",
        [_telegram_msg(4100, "AI 모델 평가 벤치마크 분석\n\n최신 추론 모델 성능 비교 정리."),
         _telegram_msg(4101, "DRAM 계약가 상승세 점검\n\n서버용 DDR5 수요 견조.")],
        md5_hash="hash_tele_v2",
    )
    bucket.put_json(
        "news_data/20261021/pequityresearch_posts.json",
        {"data": [{"url": "https://x.com/pequityresearch/status/9001", "id": "9001",
                   "created_at": "2026-10-21T00:01:42.000Z", "text": "TPU shipments to double."}]},
        md5_hash="hash_x_v1",
    )
    bucket.put_bytes(SNAPSHOT_BLOB, b"newer snapshot published elsewhere")
    assert bucket.generation_of(SNAPSHOT_BLOB) == 2

    downloads_before = list(bucket.download_calls)
    uploads_before = list(bucket.upload_calls)
    counts_before = _row_counts(cfg)
    file_before = _db_file_state(cfg)
    marker_gen_before = SnapshotManager(cfg, storage_client=fake_gcs).local_generation()

    dry = service.sync_gcs(dry_run=True, embed=True, **window)
    assert dry.errors == []
    assert (dry.scanned_files, dry.skipped_files, dry.pending_files) == (3, 1, 2)
    assert (dry.new_files, dry.changed_files, dry.forced_files) == (1, 1, 0)
    assert dry.pending_by_source_type == {"news": 0, "twitter": 1, "telegram": 1}
    assert dry.pending_embeds == 2  # nothing embedded yet
    # The newer snapshot is reported, not reloaded.
    assert (dry.snapshot_action, dry.snapshot_reload, dry.snapshot_generation) == ("reload_pending", "1->2", 1)

    forced = service.sync_gcs(dry_run=True, force=True, **window)
    assert (forced.skipped_files, forced.forced_files, forced.pending_files) == (0, 1, 3)

    # Zero side effects: no blob content download (data files or snapshot), no snapshot upload,
    # no DB/marker change.
    assert bucket.download_calls == downloads_before
    assert bucket.upload_calls == uploads_before
    assert _row_counts(cfg) == counts_before
    assert _db_file_state(cfg) == file_before
    assert SnapshotManager(cfg, storage_client=fake_gcs).local_generation() == marker_gen_before == 1
    assert bucket.generation_of(SNAPSHOT_BLOB) == 2


def test_cli_dry_run_prints_preview_summary_without_creating_db(tmp_path: Path, monkeypatch, capsys) -> None:
    from app.ingestion import sync_service as sync_module

    cfg = _make_settings(tmp_path)
    _write_local_news(cfg, "etnews_it_articles.json", "https://etnews.com/3", "CLI 미리보기")
    _write_local_telegram(cfg, "20261001", "bumgore", [_telegram_msg(55036, "메모리 마켓\n\nDRAM 점검.")])
    monkeypatch.setattr(sync_module, "get_settings", lambda: cfg)

    for flag in ("--dry-run", "-n"):
        assert sync_module.main([flag, "--scope", "all"]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["dry_run"] is True
        assert summary["scanned_files"] == 2
        assert summary["pending_files"] == 2
        assert summary["new_files"] == 2
        assert summary["changed_files"] == 0
        assert summary["forced_files"] == 0
        assert summary["skipped_files"] == 0
        assert summary["pending_by_source_type"] == {"news": 1, "twitter": 0, "telegram": 1}
        assert summary["pending_embeds"] == 0
        assert summary["processed_files"] == 0
        assert summary["error_count"] == 0
        assert not cfg.db_path.exists()

    # Without the flag the CLI really syncs; the next preview then has nothing pending.
    assert sync_module.main(["--scope", "all"]) == 0
    real_summary = json.loads(capsys.readouterr().out)
    assert real_summary["dry_run"] is False
    assert real_summary["processed_files"] == 2
    assert sync_module.main(["--dry-run"]) == 0
    again = json.loads(capsys.readouterr().out)
    assert (again["skipped_files"], again["pending_files"], again["pending_embeds"]) == (2, 0, 2)


# ---------------------------------------------------------------------------------------------
# I4-2 (2·3단계): client-driven paging (plan_id, cursor, time_budget_sec, finalize)
# ---------------------------------------------------------------------------------------------


def test_gcs_paged_sync_reuses_plan_id_and_uploads_snapshot_once_on_finalize(tmp_path: Path) -> None:
    from app.ingestion.sync_service import SyncPlanStore

    cfg = _make_settings(tmp_path, storage_mode="cloud_run_snapshot")
    fake_gcs = FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    for day, msg_id in (("20261020", 1), ("20261021", 2), ("20261022", 3), ("20261023", 4), ("20261024", 5)):
        bucket.put_json(
            f"news_data/{day}/telegram_d_ticker_{day}.json",
            [_telegram_msg(msg_id, f"헤드라인 {msg_id}\n\n본문 {msg_id} 내용입니다.")],
            md5_hash=f"hash_{msg_id}",
        )

    list_calls = {"count": 0}
    orig_list_blobs = bucket.list_blobs

    def _counting_list_blobs(*, prefix: str = ""):
        list_calls["count"] += 1
        return orig_list_blobs(prefix=prefix)

    bucket.list_blobs = _counting_list_blobs  # type: ignore[method-assign]

    plan_store = SyncPlanStore()
    service = SyncService(cfg, storage_client=fake_gcs, plan_store=plan_store)
    window = {"date_from": "20261020", "date_to": "20261024"}

    # Stage 1: dry_run lists GCS once and returns plan_id.
    plan = service.sync_gcs(dry_run=True, **window)
    assert plan.plan_id is not None
    assert (plan.scanned_files, plan.pending_files, plan.has_more_files, plan.remaining_files) == (5, 5, True, 5)
    assert plan.finalized is False
    list_count_after_dry_run = list_calls["count"]
    assert list_count_after_dry_run >= 1
    assert bucket.download_calls == []
    assert bucket.upload_calls == []

    # Stage 2: 3 file pages reuse plan_id -> 0 additional list_blobs calls, 0 snapshot uploads, 0 sync_history rows.
    p1 = service.sync_gcs(max_files=2, plan_id=plan.plan_id, finalize=False, upload_snapshot=False, **window)
    assert (p1.processed_files, p1.inserted_count, p1.has_more_files, p1.remaining_files) == (2, 2, True, 3)
    assert p1.next_cursor is not None and p1.finalized is False
    assert list_calls["count"] == list_count_after_dry_run
    assert _row_counts(cfg)["sync_history"] == 0
    assert bucket.upload_calls == []

    p2 = service.sync_gcs(
        max_files=2,
        cursor=p1.next_cursor,
        plan_id=p1.plan_id,
        finalize=False,
        upload_snapshot=False,
        **window,
    )
    assert (p2.processed_files, p2.inserted_count, p2.has_more_files, p2.remaining_files) == (2, 2, True, 1)
    assert p2.next_cursor is not None and p2.next_cursor != p1.next_cursor
    assert list_calls["count"] == list_count_after_dry_run
    assert _row_counts(cfg)["sync_history"] == 0
    assert bucket.upload_calls == []

    p3 = service.sync_gcs(
        max_files=2,
        cursor=p2.next_cursor,
        plan_id=p2.plan_id,
        finalize=False,
        upload_snapshot=False,
        **window,
    )
    assert (p3.processed_files, p3.inserted_count, p3.has_more_files, p3.remaining_files) == (1, 1, False, 0)
    assert p3.next_cursor is None
    assert list_calls["count"] == list_count_after_dry_run
    assert _row_counts(cfg)["sync_history"] == 0
    assert bucket.upload_calls == []

    # Finalize once (max_files=0): skips GCS listing, writes 1 consolidated sync_history row, uploads snapshot once.
    fin = service.sync_gcs(max_files=0, plan_id=p3.plan_id, finalize=True, upload_snapshot=True, **window)
    assert fin.finalized is True
    assert fin.snapshot_action == "uploaded"
    assert fin.snapshot_generation == 1
    assert list_calls["count"] == list_count_after_dry_run
    assert bucket.upload_calls == [(SNAPSHOT_BLOB, 0)]

    with db_session(cfg.db_path, settings=cfg, read_only=True) as conn:
        history = conn.execute(
            "SELECT scanned_files, processed_files, upserted_count, embedded_count FROM sync_history"
        ).fetchall()
    assert len(history) == 1
    assert tuple(history[0]) == (5, 5, 5, 0)
    assert _row_counts(cfg)["contents"] == 5


def test_paged_sync_force_true_with_cursor_never_loops_and_survives_plan_expiry(tmp_path: Path) -> None:
    from app.ingestion.sync_service import SyncPlanStore

    cfg = _make_settings(tmp_path)
    for idx, day in enumerate(("20261001", "20261002", "20261003", "20261004"), start=1):
        _write_local_telegram(cfg, day, "d_ticker", [_telegram_msg(idx, f"제목 {idx}\n\n내용 {idx}")])

    # Initial ingest so all 4 files exist in synced_files.
    assert SyncService(cfg).sync_local().processed_files == 4

    store = SyncPlanStore()
    service = SyncService(cfg, plan_store=store)

    p1 = service.sync_local(force=True, max_files=2, finalize=False, upload_snapshot=False)
    assert (p1.processed_files, p1.has_more_files, p1.remaining_files) == (2, True, 2)
    assert p1.next_cursor is not None and p1.plan_id is not None

    # Simulate plan TTL expiration / container restart before page 2.
    store.delete_plan(p1.plan_id)

    p2 = service.sync_local(
        force=True,
        max_files=2,
        cursor=p1.next_cursor,
        plan_id=p1.plan_id,
        finalize=False,
        upload_snapshot=False,
    )
    assert (p2.processed_files, p2.has_more_files, p2.remaining_files) == (2, False, 0)
    assert p2.next_cursor is None


def test_paged_sync_stops_cleanly_on_time_budget_and_advances_cursor(tmp_path: Path, monkeypatch) -> None:
    from app.ingestion import sync_service as sync_module

    cfg = _make_settings(tmp_path)
    for idx, day in enumerate(("20261001", "20261002", "20261003", "20261004"), start=1):
        _write_local_telegram(cfg, day, "d_ticker", [_telegram_msg(idx, f"예산 테스트 {idx}\n\n본문 {idx}")])

    # Advance clock past the 5s budget right after the 1st file is attempted.
    real_perf = time.perf_counter
    ticks = iter([100.0, 106.0, 106.5, 107.0])
    monkeypatch.setattr(sync_module.time, "perf_counter", lambda: next(ticks, 107.0))

    service = SyncService(cfg)
    p1 = service.sync_local(max_files=10, time_budget_sec=5.0, finalize=False, upload_snapshot=False)
    assert (p1.processed_files, p1.has_more_files, p1.remaining_files) == (1, True, 3)
    assert p1.next_cursor is not None

    monkeypatch.setattr(sync_module.time, "perf_counter", real_perf)
    p2 = service.sync_local(
        max_files=10,
        cursor=p1.next_cursor,
        plan_id=p1.plan_id,
        time_budget_sec=30.0,
        finalize=True,
        upload_snapshot=False,
    )
    assert (p2.processed_files, p2.has_more_files, p2.remaining_files, p2.finalized) == (3, False, 0, True)
    assert _row_counts(cfg)["contents"] == 4


def test_paged_sync_invalidates_stale_plan_when_remote_snapshot_reloads(tmp_path: Path) -> None:
    from app.ingestion.sync_service import SyncPlanStore

    (tmp_path / "ext").mkdir()
    (tmp_path / "inst").mkdir()
    ext = _make_settings(tmp_path / "ext", storage_mode="local")
    inst = _make_settings(tmp_path / "inst", storage_mode="cloud_run_snapshot")
    fake_gcs = FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    # Initial snapshot gen=1 with 1 doc.
    _write_local_news(ext, "etnews_it_articles.json", "https://etnews.com/1", "초기 문서")
    SyncService(ext).sync_local()
    SnapshotManager(ext, storage_client=fake_gcs).upload_snapshot(force=True)
    assert bootstrap_database(inst, storage_client=fake_gcs).generation == 1

    bucket.put_json(
        "news_data/20261020/telegram_d_ticker_20261020.json",
        [_telegram_msg(4100, "신규 문서\n\n내용")],
        md5_hash="hash_1",
    )
    store = SyncPlanStore()
    service = SyncService(inst, storage_client=fake_gcs, plan_store=store)
    preview = service.sync_gcs(dry_run=True, date_from="20261020", date_to="20261020")
    assert preview.plan_id is not None

    # External writer publishes gen=2 containing that exact file already synced.
    bucket.put_json(
        "news_data/20261021/telegram_d_ticker_20261021.json",
        [_telegram_msg(4101, "추가 문서\n\n내용 2")],
        md5_hash="hash_2",
    )
    SyncService(ext, storage_client=fake_gcs).sync_gcs(date_from="20261020", date_to="20261020")
    SnapshotManager(ext, storage_client=fake_gcs).upload_snapshot(force=True)
    assert bucket.generation_of(SNAPSHOT_BLOB) == 2

    # Starting real paged sync with stale plan_id must reload gen=2, drop stale plan, and re-scan.
    res = service.sync_gcs(
        date_from="20261020",
        date_to="20261021",
        max_files=5,
        plan_id=preview.plan_id,
        finalize=True,
        upload_snapshot=True,
    )
    assert res.snapshot_reload == "1->2"
    assert res.snapshot_action == "reloaded+uploaded"
    assert res.snapshot_generation == 3
    assert res.processed_files == 1  # only 20261021 was missing after gen=2 reload!


# ---------------------------------------------------------------------------------------------
# I5-8: release long-lived DB handles (RAG vector cache watcher) around a snapshot reload
# ---------------------------------------------------------------------------------------------


def _publish_dev_snapshot(dev, fake_gcs, n: int) -> int:
    """Developer adds one Telegram document locally and force-uploads a new snapshot generation."""
    _write_local_telegram(dev, f"202609{n:02d}", "d_ticker", [_telegram_msg(5800 + n, f"I5-8 문서 {n}\n\n본문 {n}.")])
    assert SyncService(dev).sync_local().inserted_count == 1
    return SnapshotManager(dev, storage_client=fake_gcs).upload_snapshot(force=True).generation


def test_release_db_handles_hook_runs_only_around_a_real_reload(tmp_path: Path, monkeypatch, caplog) -> None:
    """DEV_PLAN_I5_8 §7.1-15: hook call points (same gen 0, reload 2, remote_missing 1, dry run 0, mid-page 0)."""
    from app.ingestion.sync_service import SyncPlanStore

    for sub in ("dev", "inst"):
        (tmp_path / sub).mkdir()
    dev = _make_settings(tmp_path / "dev", storage_mode="local")
    inst = _make_settings(tmp_path / "inst", storage_mode="cloud_run_snapshot")
    fake_gcs = FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    assert _publish_dev_snapshot(dev, fake_gcs, 1) == 1
    assert bootstrap_database(inst, storage_client=fake_gcs).generation == 1

    events: list[str] = []
    real_refresh = SnapshotManager.refresh_if_stale

    def spying_refresh(self):
        events.append("refresh")
        status = real_refresh(self)
        events.append(status.action)
        return status

    monkeypatch.setattr(SnapshotManager, "refresh_if_stale", spying_refresh)

    def sync(hook=lambda: events.append("hook"), plan_store=None, **kwargs):
        service = SyncService(inst, storage_client=fake_gcs, plan_store=plan_store, release_db_handles=hook)
        kwargs.setdefault("date_from", "20261001")
        kwargs.setdefault("date_to", "20261001")
        return service.sync_gcs(upload_snapshot=False, **kwargs)

    # Same generation: no reload, no hook.
    assert sync().snapshot_reload is None
    assert events == []

    # Newer snapshot: hook right before refresh_if_stale and right after the reload.
    _publish_dev_snapshot(dev, fake_gcs, 2)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        assert sync().snapshot_reload == "1->2"
    assert events == ["hook", "refresh", "reloaded", "hook"]
    messages = [r.getMessage() for r in caplog.records]
    assert "Released DB handles before snapshot reload." in messages
    assert "Released DB handles after snapshot reload." in messages

    # Dry run never reloads, so it never releases handles.
    _publish_dev_snapshot(dev, fake_gcs, 3)
    events.clear()
    assert sync(dry_run=True).snapshot_action == "reload_pending"
    assert events == []

    # A failing hook is logged and never fails the sync (the reload still happens).
    def broken_hook() -> None:
        events.append("broken")
        raise RuntimeError("cache busy")

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.ingestion.sync_service"):
        res = sync(hook=broken_hook)
    assert res.snapshot_reload == "2->3"
    assert events == ["broken", "refresh", "reloaded", "broken"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(m.startswith("Could not release DB handles before snapshot reload: RuntimeError") for m in warnings)
    assert any(m.startswith("Could not release DB handles after snapshot reload: RuntimeError") for m in warnings)

    # Remote snapshot deleted: refresh_if_stale keeps the DB (remote_missing), so only the "before" call.
    del bucket.objects[SNAPSHOT_BLOB]
    events.clear()
    assert sync().snapshot_generation == 0
    assert events == ["hook", "refresh", "remote_missing"]

    # Paged session: the first page may reload; later pages (cursor / unfinalized plan) never do.
    _publish_dev_snapshot(dev, fake_gcs, 4)
    for day, msg_id in (("20261020", 1), ("20261021", 2)):
        bucket.put_json(
            f"news_data/{day}/telegram_d_ticker_{day}.json",
            [_telegram_msg(msg_id, f"헤드라인 {msg_id}\n\n본문 {msg_id} 내용입니다.")],
            md5_hash=f"hash_i58_{msg_id}",
        )
    plan_store = SyncPlanStore()
    window = {"date_from": "20261020", "date_to": "20261021"}
    events.clear()
    first = sync(plan_store=plan_store, max_files=1, finalize=False, **window)
    assert first.next_cursor is not None
    assert events == ["hook", "refresh", "reloaded", "hook"]
    _publish_dev_snapshot(dev, fake_gcs, 5)
    events.clear()
    second = sync(plan_store=plan_store, max_files=1, finalize=False, cursor=first.next_cursor,
                  plan_id=first.plan_id, **window)
    assert second.processed_files == 1
    assert events == []


def _deleted_links_to(db_path: Path) -> list[str]:
    """Open descriptors of this process that point at an unlinked file once named db_path (or its sidecars)."""
    links = []
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith(str(db_path)) and target.endswith(" (deleted)"):
            links.append(target)
    return links


def _add_embeddings(cfg, value: float) -> int:
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        ids = [row[0] for row in conn.execute("SELECT id FROM contents ORDER BY id")]
        conn.executemany(
            "INSERT OR REPLACE INTO content_embeddings "
            "(content_id, model, dimensions, content_hash, embedding, embedded_at) "
            "VALUES (?, 'test-model', 768, 'hash', ?, '2026-12-08T00:00:00Z')",
            [(content_id, np.full(768, value, dtype=np.float16).tobytes()) for content_id in ids],
        )
    return len(ids)


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs Linux /proc/self/fd")
def test_release_db_handles_lets_the_real_vector_cache_drop_the_replaced_db(tmp_path: Path) -> None:
    """DEV_PLAN_I5_8 §7.1-16: the watcher pins the old (unlinked) DB after a reload until release_db_handles()."""
    from app.rag.service import RagService
    from app.rag.retriever import HybridRetriever
    from app.rag.vector_cache import VectorIndexCache

    for sub in ("dev", "inst"):
        (tmp_path / sub).mkdir()
    dev = _make_settings(tmp_path / "dev", storage_mode="local")
    inst = _make_settings(tmp_path / "inst", storage_mode="cloud_run_snapshot")
    fake_gcs = FakeStorageClient()
    _write_local_telegram(dev, "20260901", "d_ticker", [_telegram_msg(5900, "벡터 문서\n\n본문.")])
    SyncService(dev).sync_local()
    assert _add_embeddings(dev, 0.5) == 1
    SnapshotManager(dev, storage_client=fake_gcs).upload_snapshot(force=True)
    assert bootstrap_database(inst, storage_client=fake_gcs).generation == 1

    cache = VectorIndexCache(inst.db_path, mmap_size_bytes=268435456)
    rag = RagService(inst, retriever=HybridRetriever(inst, embedder=object(), vector_cache=cache), embedder=object())
    assert cache.get_index().size == 1  # the watcher is now open on generation 1's file
    assert _deleted_links_to(inst.db_path) == []

    # Real reload path (os.replace inside download_snapshot) without the hook: the old file stays pinned.
    _publish_dev_snapshot(dev, fake_gcs, 2)
    _add_embeddings(dev, 0.25)
    SnapshotManager(dev, storage_client=fake_gcs).upload_snapshot(force=True)  # gen 3: 2 docs, 2 vectors
    assert SnapshotManager(inst, storage_client=fake_gcs).refresh_if_stale().action == "reloaded"
    assert f"{inst.db_path} (deleted)" in _deleted_links_to(inst.db_path)

    rag.release_db_handles()
    assert _deleted_links_to(inst.db_path) == []
    assert cache.get_index().size == 2  # reopened on the new file

    # Through SyncService with the hook wired as routes.py does: nothing is pinned when the sync returns.
    _publish_dev_snapshot(dev, fake_gcs, 3)
    res = SyncService(inst, storage_client=fake_gcs, release_db_handles=rag.release_db_handles).sync_gcs(
        date_from="20261001", date_to="20261001", upload_snapshot=False
    )
    assert res.snapshot_reload is not None
    assert _deleted_links_to(inst.db_path) == []
    assert cache.get_index().size == 2  # gen 4 has 3 documents but still 2 vectors
    cache.close()


# --- I3-2: collector AI summaries of long Telegram posts ---------------------------------------

# Real collector outputs (tech_news_telegram, 2026-12-12 ~ 12-13), copied as strings.
_TG_SUMMARY_A = (
    "* TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정\n"
    "* 리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획\n"
    "* 한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황"
)
_TG_SUMMARY_B = (
    "* 미국은 2028년까지 AI 데이터센터 건설 인력을 보유하고 있으나 특정 지역에는 숙련공이 부족\n"
    "* 버지니아주는 2028년 11월 필요한 전기 기술자 1만 4000명 중 6300명을 외부에서 조달해야 하는 상황\n"
    "* 빅테크는 인력 부족을 해결하기 위해 공장에서 설비를 미리 완성하는 모듈화 방식을 도입 중"
)


def _tg_long_msg(msg_id: int, text: str, **extra) -> dict:
    msg = {
        "id": msg_id,
        "date": "2026-12-13T23:26:09+00:00",
        "text": text,
        "views": 6943,
        "forwards": 53,
        "url": f"https://t.me/bornlupin/{msg_id}",
        "has_media": True,
        "media_type": "web link",
        "message_ids": [msg_id],
        "photo_urls": [],
    }
    msg.update(extra)
    return msg


def _write_summary_sources(cfg, *, news_summary: str | None, tweet_summary: str | None) -> None:
    cfg.mcp_local_data_dir.mkdir(parents=True, exist_ok=True)
    news = {"title": "HBM4 수율 개선", "date": "2026-12-13", "url": "https://zdnet.co.kr/view/?no=777"}
    if news_summary is not None:
        news["summary"] = news_summary
    (cfg.mcp_local_data_dir / "summarized_news.json").write_text(json.dumps([news], ensure_ascii=False), "utf-8")
    tweet = {
        "url": "https://x.com/semianalysis_/status/2128278467829441099",
        "id": "2128278467829441099",
        "created_at": "2026-12-13T00:01:42.000Z",
        "text": "HBM4 yields are improving faster than expected.",
        "translated_text": "HBM4 수율이 예상보다 빠르게 개선되고 있다.",
        "title": "HBM4 수율 개선 속도",
    }
    if tweet_summary is not None:
        tweet["summary"] = tweet_summary
    (cfg.mcp_local_data_dir / "summarized_posts_agg.json").write_text(json.dumps([tweet], ensure_ascii=False), "utf-8")


def _summaries(cfg) -> dict[str, str | None]:
    with db_session(cfg.db_path, settings=cfg) as conn:
        return {
            row["canonical_url"]: row["summary"]
            for row in conn.execute("SELECT canonical_url, summary FROM contents ORDER BY canonical_url")
        }


def test_telegram_summary_follows_file_while_news_and_x_keep_existing_summary(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    long_text = "파운드리·IC 설계 단가 내년 1분기에도 인상… 반도체 시장 수요 여전\n\n가격 인상 동향"
    dc_text = "美 AI 데이터센터 인력 부족 현황\n\n버지니아주 전기 기술자 수요"
    short_text = "짧은 메모\n\nHBM 단신"
    url_a, url_b, url_c = (f"https://t.me/bornlupin/{n}" for n in (21577, 21578, 21579))
    url_news, url_x = "https://zdnet.co.kr/view/?no=777", "https://x.com/semianalysis_/status/2128278467829441099"

    # 1) First load: summary string is stored, missing key / null stay NULL.
    _write_local_telegram(
        cfg,
        "20261213",
        "bornlupin",
        [
            _tg_long_msg(21577, long_text, summary=_TG_SUMMARY_A),
            _tg_long_msg(21578, dc_text),  # no "summary" key (pre-summary collector file)
            _tg_long_msg(21579, short_text, summary=None),
        ],
    )
    _write_summary_sources(cfg, news_summary="* HBM4 수율이 개선됐습니다.", tweet_summary="* HBM4 수율 개선 가속.")
    service = SyncService(cfg)
    first = service.sync_local()
    assert first.errors == []
    assert first.inserted_count == 5
    assert _summaries(cfg) == {
        url_a: _TG_SUMMARY_A,
        url_b: None,
        url_c: None,
        url_news: "* HBM4 수율이 개선됐습니다.",
        url_x: "* HBM4 수율 개선 가속.",
    }

    # 2) Re-loading the same files (even forced) leaves every row unchanged.
    again = service.sync_local(force=True)
    assert again.errors == []
    assert (again.inserted_count, again.updated_count, again.unchanged_count) == (0, 0, 5)

    # 3) Summary changes overwrite (marker change "- " -> "* " style rewrite, newly summarized post).
    #    News / X files without a summary keep the DB summary (unchanged rule).
    rewritten_a = _TG_SUMMARY_A.replace("* ", "- ")
    _write_local_telegram(
        cfg,
        "20261213",
        "bornlupin",
        [
            _tg_long_msg(21577, long_text, summary=rewritten_a),
            _tg_long_msg(21578, dc_text, summary=_TG_SUMMARY_B),
            _tg_long_msg(21579, short_text, summary=None),
        ],
    )
    changed = service.sync_local(scope="telegram")
    assert changed.errors == []
    assert (changed.updated_count, changed.unchanged_count) == (2, 1)
    _write_summary_sources(cfg, news_summary=None, tweet_summary=None)
    assert service.sync_local().errors == []
    assert _summaries(cfg) == {
        url_a: rewritten_a,
        url_b: _TG_SUMMARY_B,
        url_c: None,
        url_news: "* HBM4 수율이 개선됐습니다.",
        url_x: "* HBM4 수율 개선 가속.",
    }

    # 4) null / missing key in the file clears the Telegram summary (post edited, or shrank below the collector threshold).
    _write_local_telegram(
        cfg,
        "20261213",
        "bornlupin",
        [
            _tg_long_msg(21577, long_text, summary=None),
            _tg_long_msg(21578, dc_text),
            _tg_long_msg(21579, short_text, summary="  "),
        ],
    )
    cleared = service.sync_local(scope="telegram")
    assert cleared.errors == []
    assert (cleared.updated_count, cleared.unchanged_count) == (2, 1)
    assert _summaries(cfg) == {
        url_a: None,
        url_b: None,
        url_c: None,
        url_news: "* HBM4 수율이 개선됐습니다.",
        url_x: "* HBM4 수율 개선 가속.",
    }


def test_telegram_summaries_feed_has_summary_filter_fts_and_reembedding(tmp_path: Path) -> None:
    from app.rag.embedder import GeminiEmbedder, compute_embedding_hash
    from app.search.repository import SearchFilters, SearchRepository

    cfg = replace(_make_settings(tmp_path), gemini_api_key=None, gemini_fallback_config_path=None, gemini_embedding_dim=8)
    long_text = "파운드리·IC 설계 단가 내년 1분기에도 인상… 반도체 시장 수요 여전\n\n가격 인상 동향"
    other_text = "美 AI 데이터센터 인력 부족 현황\n\n버지니아주 전기 기술자 수요"
    _write_local_telegram(
        cfg, "20261213", "bornlupin", [_tg_long_msg(21577, long_text), _tg_long_msg(21578, other_text)]
    )
    SyncService(cfg).sync_local()

    calls = {"texts": 0}

    def embed_fn(texts: list[str], task_type: str) -> list[list[float]]:
        calls["texts"] += len(texts)
        return [[1.0] + [0.0] * 7 for _ in texts]

    embedder = GeminiEmbedder(settings=cfg, embed_fn=embed_fn, sleep_fn=lambda _sec: None)
    assert embedder.embed_pending(batch_size=10).embedded_count == 2

    repo = SearchRepository(settings=cfg, cache_enabled=False)
    assert repo.search(SearchFilters(source_type="telegram", has_summary=True))["total"] == 0
    # "리얼텍" appears only in the summary, not in the post text.
    assert repo.search(SearchFilters(q="리얼텍", source_type="telegram"))["total"] == 0

    _write_local_telegram(
        cfg,
        "20261213",
        "bornlupin",
        [_tg_long_msg(21577, long_text, summary=_TG_SUMMARY_A), _tg_long_msg(21578, other_text)],
    )
    assert SyncService(cfg).sync_local().updated_count == 1

    filtered = repo.search(SearchFilters(source_type="telegram", has_summary=True))
    assert filtered["total"] == 1
    item = filtered["items"][0]
    assert item["url"] == "https://t.me/bornlupin/21577"
    assert item["has_summary"] is True and item["summary"] == _TG_SUMMARY_A
    hits = repo.search(SearchFilters(q="리얼텍", source_type="telegram"))
    assert [hit["url"] for hit in hits["items"]] == ["https://t.me/bornlupin/21577"]

    # The change-detection hash includes the summary, so exactly the summarized post is re-embedded once.
    with db_session(cfg.db_path, settings=cfg) as conn:
        row = conn.execute("SELECT * FROM contents WHERE external_id = '21577'").fetchone()
        stored = conn.execute(
            "SELECT content_hash FROM content_embeddings WHERE content_id = ?", (row["id"],)
        ).fetchone()[0]
    body = {k: row[k] for k in ("title", "clean_content", "original_text")}
    assert stored == compute_embedding_hash(**body, summary=None)
    assert compute_embedding_hash(**body, summary=row["summary"]) != stored
    texts_before = calls["texts"]
    second = embedder.embed_pending(batch_size=10)
    assert second.embedded_count == 1
    assert calls["texts"] - texts_before == 1
    assert embedder.embed_pending(batch_size=10).embedded_count == 0


# ---------------------------------------------------------------------------------------------
# I5-4 follow-up: post-sync FTS5 maintenance (merge / optimize / none, paging, label-only skip)
# ---------------------------------------------------------------------------------------------


def _spy_fts_maintenance(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int | None]]:
    from app.db import connection as conn_module

    calls: list[tuple[str, int | None]] = []
    real_merge = conn_module.merge_fts
    real_optimize = conn_module.optimize_fts

    def spy_merge(conn: sqlite3.Connection, *, pages: int = 256) -> None:
        calls.append(("merge", pages))
        real_merge(conn, pages=pages)

    def spy_optimize(conn: sqlite3.Connection) -> None:
        calls.append(("optimize", None))
        real_optimize(conn)

    monkeypatch.setattr(conn_module, "merge_fts", spy_merge)
    monkeypatch.setattr(conn_module, "optimize_fts", spy_optimize)
    return calls


def test_sync_finalize_uses_merge_fts_by_default_and_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = _spy_fts_maintenance(monkeypatch)
    cfg = _make_settings(tmp_path)
    _write_local_news(cfg, "etnews_it_articles.json", "https://etnews.com/fts-1", "HBM4 증분 병합 테스트")

    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        res = SyncService(cfg).sync_local()

    assert res.errors == []
    assert res.inserted_count == 1
    assert calls == [("merge", 256)]
    fts_logs = [r.getMessage() for r in caplog.records if "Sync FTS maintenance:" in r.getMessage()]
    assert len(fts_logs) == 1
    assert "mode=merge, pages=256, upserted=1, elapsed=" in fts_logs[0]

    # Custom sync_fts_merge_pages is forwarded to merge_fts and logged.
    calls.clear()
    caplog.clear()
    custom_cfg = replace(cfg, sync_fts_merge_pages=64)
    _write_local_news(custom_cfg, "zdnet_semiconductor_articles.json", "https://zdnet.co.kr/view/?no=fts-2", "DDR5 증분")
    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        res2 = SyncService(custom_cfg).sync_local()
    assert res2.inserted_count == 1
    assert calls == [("merge", 64)]
    fts_logs = [r.getMessage() for r in caplog.records if "Sync FTS maintenance:" in r.getMessage()]
    assert len(fts_logs) == 1
    assert "mode=merge, pages=64, upserted=1, elapsed=" in fts_logs[0]


@pytest.mark.parametrize(
    ("mode", "expected_calls"),
    [
        ("optimize", [("optimize", None)]),
        ("none", []),
    ],
)
def test_sync_finalize_respects_fts_maintenance_mode_optimize_and_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    expected_calls: list[tuple[str, int | None]],
) -> None:
    calls = _spy_fts_maintenance(monkeypatch)
    cfg = replace(_make_settings(tmp_path), sync_fts_maintenance_mode=mode)
    _write_local_news(cfg, "etnews_it_articles.json", f"https://etnews.com/{mode}", f"모드 {mode} 테스트")

    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        res = SyncService(cfg).sync_local()

    assert res.errors == []
    assert res.inserted_count == 1
    assert calls == expected_calls
    fts_logs = [r.getMessage() for r in caplog.records if "Sync FTS maintenance:" in r.getMessage()]
    assert len(fts_logs) == 1
    assert f"mode={mode}, upserted=1, elapsed=" in fts_logs[0]
    assert "pages=" not in fts_logs[0]


def test_paged_sync_runs_fts_maintenance_once_on_finalize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from app.ingestion.sync_service import SyncPlanStore

    calls = _spy_fts_maintenance(monkeypatch)
    cfg = _make_settings(tmp_path)
    for idx, day in enumerate(("20261001", "20261002", "20261003"), start=1):
        _write_local_telegram(cfg, day, "d_ticker", [_telegram_msg(6100 + idx, f"페이징 FTS {idx}\n\n본문 {idx}")])

    service = SyncService(cfg, plan_store=SyncPlanStore())

    p1 = service.sync_local(max_files=1, finalize=False, upload_snapshot=False)
    assert p1.processed_files == 1 and p1.has_more_files is True and p1.next_cursor is not None
    assert calls == []

    p2 = service.sync_local(
        max_files=2, cursor=p1.next_cursor, plan_id=p1.plan_id, finalize=False, upload_snapshot=False
    )
    assert p2.processed_files == 2 and p2.has_more_files is False
    assert calls == []

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        fin = service.sync_local(max_files=0, plan_id=p2.plan_id, finalize=True, upload_snapshot=False)
    assert fin.finalized is True
    assert calls == [("merge", 256)]
    fts_logs = [r.getMessage() for r in caplog.records if "Sync FTS maintenance:" in r.getMessage()]
    assert len(fts_logs) == 1
    assert "mode=merge, pages=256, upserted=3, elapsed=" in fts_logs[0]


@pytest.mark.parametrize("mode", ["merge", "optimize"])
def test_sync_label_only_update_skips_fts_maintenance_even_in_optimize_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, mode: str
) -> None:
    calls = _spy_fts_maintenance(monkeypatch)
    cfg = replace(_make_settings(tmp_path), sync_fts_maintenance_mode=mode)
    _write_local_telegram(
        cfg,
        "20261001",
        "bornlupin",
        [
            {
                "id": 9101,
                "date": "2026-10-01T12:00:00+00:00",
                "text": "표시명 갱신 테스트\n\nHBM4 수요 견조.",
                "views": 100,
                "forwards": 1,
                "url": "https://t.me/bornlupin/9101",
                "has_media": False,
                "media_type": None,
            }
        ],
    )

    service = SyncService(cfg)
    first = service.sync_local(scope="telegram")
    assert first.inserted_count == 1
    assert len(calls) == 1

    # Simulate stale source_label without any file change.
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            "UPDATE contents SET source_label = '@bornlupin' WHERE source_type = 'telegram' AND source = 'bornlupin'"
        )

    calls.clear()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        second = service.sync_local(scope="telegram")

    assert second.skipped_files == 1
    assert second.processed_files == 0
    assert second.updated_count == 1
    assert second.by_source_type["telegram"] == 1
    # Display-label-only refresh does not trigger FTS writes (I2-4), so FTS maintenance is skipped.
    assert calls == []
    assert not any("Sync FTS maintenance:" in r.getMessage() for r in caplog.records)

    with db_session(cfg.db_path, settings=cfg) as conn:
        label = conn.execute("SELECT source_label FROM contents WHERE source = 'bornlupin'").fetchone()["source_label"]
        assert label == "루팡 (@bornlupin)"
        last_upserted = conn.execute(
            "SELECT upserted_count FROM sync_history ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        assert last_upserted == 1
