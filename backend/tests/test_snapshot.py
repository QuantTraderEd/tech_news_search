"""Unit tests for GCS compressed SQLite snapshot manager and mode switching."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.config import get_settings
from app.db.connection import db_session, init_db
from app.db.pull_snapshot_cli import RemoteSnapshot, is_unchanged, marker_path
from app.db.snapshot import (
    SnapshotConflictError,
    SnapshotManager,
    bootstrap_database,
    read_snapshot_marker,
    snapshot_marker_path,
)
from tests.fake_gcs import FakeStorageClient

_FakeStorageClient = FakeStorageClient


def _make_settings(tmp_path: Path, *, storage_mode: str, snapshot_blob: str = "search_db/news_search.db.zst"):
    base = get_settings()
    return replace(
        base,
        storage_mode=storage_mode,  # type: ignore[arg-type]
        db_path=tmp_path / "news_search.db",
        gcs_bucket_name="test-bucket",
        gcs_snapshot_blob=snapshot_blob,
    )


def test_local_mode_bootstrap_skips_gcs(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, storage_mode="local")
    fake_gcs = _FakeStorageClient()

    status = bootstrap_database(cfg, storage_client=fake_gcs)
    assert status.action == "initialized_local"
    assert cfg.db_path.is_file()
    assert fake_gcs.buckets == {}

    manager = SnapshotManager(cfg, storage_client=fake_gcs)
    assert manager.download_snapshot().action == "skipped_local_mode"
    assert manager.upload_snapshot().action == "skipped_local_mode"


def test_cloud_run_mode_initializes_empty_when_no_snapshot(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, storage_mode="cloud_run_snapshot")
    fake_gcs = _FakeStorageClient()

    status = bootstrap_database(cfg, storage_client=fake_gcs)
    assert status.action == "initialized_empty"
    assert cfg.db_path.is_file()

    with db_session(cfg.db_path, settings=cfg) as conn:
        count = conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0]
        assert count == 0


@pytest.mark.parametrize(
    "snapshot_blob",
    [
        "search_db/news_search.db.zst",
        "search_db/news_search.db.gz",
    ],
)
def test_cloud_run_snapshot_round_trip(tmp_path: Path, snapshot_blob: str) -> None:
    src_dir = tmp_path / "src_instance"
    dst_dir = tmp_path / "dst_instance"
    src_dir.mkdir()
    dst_dir.mkdir()

    src_cfg = _make_settings(src_dir, storage_mode="cloud_run_snapshot", snapshot_blob=snapshot_blob)
    dst_cfg = _make_settings(dst_dir, storage_mode="cloud_run_snapshot", snapshot_blob=snapshot_blob)
    fake_gcs = _FakeStorageClient()

    # 1. Seed source DB with data across contents, embeddings, and synced_files.
    init_db(src_cfg.db_path, settings=src_cfg)
    with db_session(src_cfg.db_path, settings=src_cfg, commit=True) as conn:
        conn.execute(
            """
            INSERT INTO contents (
                canonical_url, url, external_id, source_type, source, source_label,
                source_group, categories, author, published_date, published_at,
                title, summary, clean_content, original_text, image_urls, metadata,
                collected_ymd, created_at, updated_at
            ) VALUES (
                'https://t.me/d_ticker/3941', 'https://t.me/d_ticker/3941', '3941',
                'telegram', 'd_ticker', '딘스티커 (@d_ticker)',
                'telegram', '[]', '@d_ticker', '2026-10-01', '2026-10-01T15:01:31+00:00',
                '액센츄어 AI 수주 급등', NULL,
                '액센츄어가 AI 모델 안전성 평가 사업을 본격화했습니다.', '', '[]',
                '{"views": 8429, "forwards": 101}', '20261001',
                '2026-12-04T00:00:00Z', '2026-12-04T00:00:00Z'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)
            VALUES (1, 'gemini-embedding-001', 768, 'hash1', ?, '2026-12-04T00:00:00Z')
            """,
            (b"\x01\x02" * 768,),
        )
        conn.execute(
            """
            INSERT INTO synced_files (file_key, source_type, base_ymd, fingerprint, record_count, synced_at)
            VALUES ('gcs:news_data/20261001/telegram_d_ticker_20261001.json', 'telegram', '20261001', 'etag1', 1, '2026-12-04T00:00:00Z')
            """
        )

    # 2. Upload compressed snapshot to fake GCS.
    src_manager = SnapshotManager(src_cfg, storage_client=fake_gcs)
    up_status = src_manager.upload_snapshot()
    assert up_status.action == "uploaded"
    assert up_status.raw_bytes > 0
    assert up_status.compressed_bytes > 0
    assert up_status.compressed_bytes < up_status.raw_bytes

    # Simulate stale WAL sidecar on destination before restoring.
    (dst_dir / "news_search.db-wal").write_bytes(b"stale-wal-bytes")

    # 3. Cold-start bootstrap on destination instance restores from GCS snapshot.
    down_status = bootstrap_database(dst_cfg, storage_client=fake_gcs)
    assert down_status.action == "restored"
    assert down_status.raw_bytes == up_status.raw_bytes
    assert not (dst_dir / "news_search.db-wal").exists()

    # Verify restored data and both FTS5 indexes work cleanly.
    with db_session(dst_cfg.db_path, settings=dst_cfg) as conn:
        row = conn.execute("SELECT title, source, source_label FROM contents WHERE id = 1").fetchone()
        assert row["title"] == "액센츄어 AI 수주 급등"
        assert row["source"] == "d_ticker"
        assert row["source_label"] == "딘스티커 (@d_ticker)"

        fts_hit = conn.execute(
            "SELECT COUNT(*) FROM contents_fts WHERE contents_fts MATCH '\"액센츄어\"'"
        ).fetchone()[0]
        word_hit = conn.execute(
            "SELECT COUNT(*) FROM contents_fts_word WHERE contents_fts_word MATCH '\"AI\"*'"
        ).fetchone()[0]
        assert fts_hit == 1
        assert word_hit == 1

        emb = conn.execute("SELECT dimensions, length(embedding) FROM content_embeddings WHERE content_id = 1").fetchone()
        assert emb[0] == 768
        assert emb[1] == 1536

        conn.execute("INSERT INTO contents_fts(contents_fts) VALUES ('integrity-check')")
        conn.execute("INSERT INTO contents_fts_word(contents_fts_word) VALUES ('integrity-check')")

    # Confirm no leftover temporary snapshot files in either directory.
    assert not list(src_dir.glob(".snapshot_*"))
    assert not list(dst_dir.glob(".snapshot_*"))


# ---------------------------------------------------------------- I5-1 generation lock

_BLOB = "search_db/news_search.db.zst"


def _insert_content(db_path: Path, cfg, n: int) -> None:
    init_db(db_path, settings=cfg)
    with db_session(db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            """
            INSERT INTO contents (
                canonical_url, url, external_id, source_type, source, source_label,
                source_group, categories, author, published_date, published_at,
                title, summary, clean_content, original_text, image_urls, metadata,
                collected_ymd, created_at, updated_at
            ) VALUES (?, ?, ?, 'news', 'etnews', '전자신문', 'news', '[]', '', '2026-12-01',
                      '2026-12-01T00:00:00+00:00', ?, NULL, '본문', '', '[]', '{}', '20261201',
                      '2026-12-08T00:00:00Z', '2026-12-08T00:00:00Z')
            """,
            (f"https://etnews.com/{n}", f"https://etnews.com/{n}", str(n), f"문서 {n}"),
        )


def _titles(db_path: Path, cfg) -> list[str]:
    with db_session(db_path, settings=cfg) as conn:
        return [row[0] for row in conn.execute("SELECT title FROM contents ORDER BY title")]


def test_generation_tracked_across_create_restore_and_consecutive_uploads(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    cfg_a = _make_settings(tmp_path / "a", storage_mode="cloud_run_snapshot")
    cfg_b = _make_settings(tmp_path / "b", storage_mode="cloud_run_snapshot")
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    # No snapshot yet: empty DB with an explicit generation 0 marker.
    boot = bootstrap_database(cfg_a, storage_client=fake_gcs)
    assert boot.action == "initialized_empty"
    assert boot.generation == 0
    assert read_snapshot_marker(cfg_a.db_path)["generation"] == 0

    # First upload must be "create only" (if_generation_match=0).
    _insert_content(cfg_a.db_path, cfg_a, 1)
    up1 = SnapshotManager(cfg_a, storage_client=fake_gcs).upload_snapshot()
    assert bucket.upload_calls[-1] == (_BLOB, 0)
    assert up1.generation == 1
    assert up1.previous_generation == 0

    # A *different* manager instance (as SyncService creates per request) sees the new base.
    manager = SnapshotManager(cfg_a, storage_client=fake_gcs)
    assert manager.local_generation() == 1
    up2 = manager.upload_snapshot()
    assert bucket.upload_calls[-1] == (_BLOB, 1)
    assert up2.generation == 2 == bucket.generation_of(_BLOB)
    marker = read_snapshot_marker(cfg_a.db_path)
    assert marker["generation"] == 2
    assert marker["action"] == "uploaded"
    assert marker["gcs_uri"] == "gs://test-bucket/" + _BLOB

    # Cold start of another instance records the restored generation.
    restored = bootstrap_database(cfg_b, storage_client=fake_gcs)
    assert restored.action == "restored"
    assert restored.generation == 2
    assert SnapshotManager(cfg_b, storage_client=fake_gcs).local_generation() == 2
    assert _titles(cfg_b.db_path, cfg_b) == ["문서 1"]
    assert not list((tmp_path / "b").glob(".snapshot_*"))


def test_stale_instance_upload_raises_conflict_and_keeps_newer_snapshot(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    cfg_a = _make_settings(tmp_path / "a", storage_mode="cloud_run_snapshot")
    cfg_b = _make_settings(tmp_path / "b", storage_mode="cloud_run_snapshot")
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    bootstrap_database(cfg_a, storage_client=fake_gcs)
    _insert_content(cfg_a.db_path, cfg_a, 1)
    SnapshotManager(cfg_a, storage_client=fake_gcs).upload_snapshot()  # gen 1

    bootstrap_database(cfg_b, storage_client=fake_gcs)  # B restores gen 1
    _insert_content(cfg_b.db_path, cfg_b, 2)
    SnapshotManager(cfg_b, storage_client=fake_gcs).upload_snapshot()  # gen 2
    newer_bytes = bucket.objects[_BLOB].data

    # A still holds gen 1 and tries to upload: GCS 412 -> SnapshotConflictError.
    _insert_content(cfg_a.db_path, cfg_a, 3)
    with pytest.raises(SnapshotConflictError) as excinfo:
        SnapshotManager(cfg_a, storage_client=fake_gcs).upload_snapshot()
    assert excinfo.value.expected_generation == 1
    assert excinfo.value.gcs_uri == "gs://test-bucket/" + _BLOB
    assert bucket.generation_of(_BLOB) == 2
    assert bucket.objects[_BLOB].data == newer_bytes
    assert read_snapshot_marker(cfg_a.db_path)["generation"] == 1  # marker untouched on failure
    assert not list((tmp_path / "a").glob(".snapshot_*"))

    # A DB with unknown lineage (no marker) may only create, never overwrite.
    snapshot_marker_path(cfg_a.db_path).unlink()
    with pytest.raises(SnapshotConflictError) as excinfo:
        SnapshotManager(cfg_a, storage_client=fake_gcs).upload_snapshot()
    assert excinfo.value.expected_generation == 0
    assert bucket.generation_of(_BLOB) == 2


def test_force_upload_overwrites_unconditionally_and_marker_stays_cli_compatible(tmp_path: Path) -> None:
    # DEV_PLAN_TELEGRAM_CHANNEL_ADD_GCS_SYNC §4.6: local shell runs SnapshotManager().upload_snapshot(force=True).
    cfg = _make_settings(tmp_path, storage_mode="local")
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    bucket.put_bytes(_BLOB, b"older-snapshot-from-cloud-run")  # gen 1, unrelated lineage

    _insert_content(cfg.db_path, cfg, 1)
    status = SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot(force=True)
    assert status.action == "uploaded"
    assert bucket.upload_calls[-1] == (_BLOB, None)  # no if_generation_match
    assert status.generation == 2 == bucket.generation_of(_BLOB)

    # Marker is the same file pull_snapshot_cli uses, and its unchanged-check accepts it.
    assert marker_path(cfg.db_path) == snapshot_marker_path(cfg.db_path)
    data = json.loads(marker_path(cfg.db_path).read_text(encoding="utf-8"))
    assert data["generation"] == 2
    remote = RemoteSnapshot(
        gcs_uri="gs://test-bucket/" + _BLOB,
        generation=2,
        size=len(bucket.objects[_BLOB].data),
        updated=bucket.objects[_BLOB].updated,
    )
    assert is_unchanged(cfg.db_path, remote)
    assert not is_unchanged(cfg.db_path, replace(remote, generation=3))

    # Local mode without force still never touches GCS.
    assert SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot().action == "skipped_local_mode"


def test_refresh_if_stale_reloads_only_when_remote_generation_differs(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "ext").mkdir()
    cfg_a = _make_settings(tmp_path / "a", storage_mode="cloud_run_snapshot")
    cfg_ext = _make_settings(tmp_path / "ext", storage_mode="local")
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    local_cfg = _make_settings(tmp_path, storage_mode="local")
    assert SnapshotManager(local_cfg, storage_client=fake_gcs).refresh_if_stale().action == "skipped_local_mode"

    bootstrap_database(cfg_a, storage_client=fake_gcs)  # gen 0 (no snapshot)
    manager = SnapshotManager(cfg_a, storage_client=fake_gcs)
    status = manager.refresh_if_stale()
    assert (status.action, status.generation) == ("up_to_date", 0)

    # External writer publishes a snapshot -> instance reloads it.
    _insert_content(cfg_ext.db_path, cfg_ext, 7)
    SnapshotManager(cfg_ext, storage_client=fake_gcs).upload_snapshot(force=True)  # gen 1
    downloads_before = len(bucket.download_calls)
    status = manager.refresh_if_stale()
    assert status.action == "reloaded"
    assert (status.previous_generation, status.generation) == (0, 1)
    assert _titles(cfg_a.db_path, cfg_a) == ["문서 7"]
    assert len(bucket.download_calls) == downloads_before + 1

    # Same generation -> no download.
    status = manager.refresh_if_stale()
    assert (status.action, status.generation) == ("up_to_date", 1)
    assert len(bucket.download_calls) == downloads_before + 1

    # Corrupt marker -> lineage unknown -> reload to re-establish it.
    snapshot_marker_path(cfg_a.db_path).write_text("{not json", encoding="utf-8")
    status = manager.refresh_if_stale()
    assert status.action == "reloaded"
    assert (status.previous_generation, status.generation) == (None, 1)

    # Snapshot deleted from GCS -> keep local DB, next upload creates it (generation 0).
    del bucket.objects[_BLOB]
    status = manager.refresh_if_stale()
    assert (status.action, status.previous_generation, status.generation) == ("remote_missing", 1, 0)
    assert _titles(cfg_a.db_path, cfg_a) == ["문서 7"]
    assert manager.upload_snapshot().generation == 2
    assert bucket.upload_calls[-1] == (_BLOB, 0)


# ---------------------------------------------------------------- I2-2 page_size compaction on upload


def _seed_embeddings(db_path: Path, cfg, n: int) -> None:
    init_db(db_path, settings=cfg)
    with db_session(db_path, settings=cfg, commit=True) as conn:
        for i in range(n):
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, external_id, source_type, source, source_label,
                    source_group, categories, author, published_date, published_at,
                    title, summary, clean_content, original_text, image_urls, metadata,
                    collected_ymd, created_at, updated_at
                ) VALUES (?, ?, ?, 'news', 'etnews', '전자신문', 'news', '[]', '', '2026-12-01',
                          '2026-12-01T00:00:00+00:00', ?, NULL, '하이닉스 HBM 본문', '', '[]', '{}', '20261201',
                          '2026-12-08T00:00:00Z', '2026-12-08T00:00:00Z')
                """,
                (f"https://etnews.com/{i}", f"https://etnews.com/{i}", str(i), f"문서 {i}"),
            )
        ids = [row[0] for row in conn.execute("SELECT id FROM contents ORDER BY id DESC")]
        for content_id in ids:  # newest-first backfill -> fragmented 4 KiB leaves
            conn.execute(
                "INSERT INTO content_embeddings VALUES (?, 'gemini-embedding-001', 768, ?, ?, '2026-12-08T00:00:00Z')",
                (content_id, f"h{content_id}", bytes([content_id % 256]) * 1536),
            )


def _page_size_of(db_path: Path) -> int:
    import sqlite3

    conn = sqlite3.connect(db_path)
    try:
        return int(conn.execute("PRAGMA page_size").fetchone()[0])
    finally:
        conn.close()


def test_upload_auto_compacts_legacy_page_size_snapshot_without_touching_live_db(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "dst").mkdir()
    legacy_cfg = replace(_make_settings(tmp_path / "src", storage_mode="cloud_run_snapshot"), sqlite_page_size=4096)
    _seed_embeddings(legacy_cfg.db_path, legacy_cfg, 400)
    assert _page_size_of(legacy_cfg.db_path) == 4096
    fake_gcs = _FakeStorageClient()

    # Same 4 KiB DB, but the deployment now targets 16 KiB pages (default compact_page_size=None = auto).
    src_cfg = replace(legacy_cfg, sqlite_page_size=16384)
    status = SnapshotManager(src_cfg, storage_client=fake_gcs).upload_snapshot(run_optimize=False)
    assert status.action == "uploaded"
    assert status.compacted is True and status.page_size == 16384

    # Legacy deployments (SQLITE_PAGE_SIZE=4096) keep the byte-for-byte backup path.
    plain = SnapshotManager(legacy_cfg, storage_client=_FakeStorageClient()).upload_snapshot(
        force=True, run_optimize=False
    )
    assert plain.compacted is False and plain.page_size == 4096
    assert status.raw_bytes < plain.raw_bytes  # defragmented staging copy is smaller than the backup copy
    assert _page_size_of(legacy_cfg.db_path) == 4096  # live DB is never rewritten by an upload
    assert not list((tmp_path / "src").glob(".snapshot_*"))

    # A fresh instance restores the 16 KiB snapshot into WAL mode with all data intact.
    dst_cfg = replace(_make_settings(tmp_path / "dst", storage_mode="cloud_run_snapshot"), sqlite_page_size=16384)
    restored = bootstrap_database(dst_cfg, storage_client=fake_gcs)
    assert restored.action == "restored" and restored.generation == status.generation
    assert _page_size_of(dst_cfg.db_path) == 16384
    with db_session(dst_cfg.db_path, settings=dst_cfg) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("SELECT COUNT(*) FROM content_embeddings").fetchone()[0] == 400
        assert conn.execute("SELECT SUM(LENGTH(embedding)) FROM content_embeddings").fetchone()[0] == 400 * 1536
        assert conn.execute("SELECT COUNT(*) FROM contents_fts WHERE contents_fts MATCH '\"하이닉스\"'").fetchone()[0] == 400
        conn.execute("INSERT INTO contents_fts(contents_fts, rank) VALUES ('integrity-check', 1)")
        conn.execute("INSERT INTO contents_fts_word(contents_fts_word, rank) VALUES ('integrity-check', 1)")

    # Once the live DB already has the target page size, auto mode takes the plain backup path again.
    again = SnapshotManager(dst_cfg, storage_client=fake_gcs).upload_snapshot(run_optimize=False)
    assert again.compacted is False and again.page_size == 16384
    assert again.generation is not None and again.generation > status.generation


def test_upload_compact_page_size_explicit_true_and_false(tmp_path: Path) -> None:
    cfg = replace(_make_settings(tmp_path, storage_mode="cloud_run_snapshot"), sqlite_page_size=4096)
    _seed_embeddings(cfg.db_path, cfg, 50)

    forced_compact = SnapshotManager(cfg, storage_client=_FakeStorageClient()).upload_snapshot(
        force=True, compact_page_size=True
    )
    assert forced_compact.compacted is True and forced_compact.page_size == 4096

    target_cfg = replace(cfg, sqlite_page_size=8192)
    legacy = SnapshotManager(target_cfg, storage_client=_FakeStorageClient()).upload_snapshot(
        force=True, compact_page_size=False
    )
    assert legacy.compacted is False and legacy.page_size == 4096
    assert read_snapshot_marker(cfg.db_path)["generation"] == legacy.generation
