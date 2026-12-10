"""Unit tests for GCS compressed SQLite snapshot manager and mode switching."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import logging
import os
import platform
import random
import re
import sqlite3
import struct
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import google_crc32c
import pytest
import zstandard as zstd

import app.db.snapshot as snapshot_mod
from app.config import get_settings
from app.db.connection import db_session, get_connection, init_db
from app.db.pull_snapshot_cli import RemoteSnapshot, is_unchanged, marker_path
from app.db.snapshot import (
    SnapshotConflictError,
    SnapshotDownloadError,
    SnapshotManager,
    SnapshotStreamError,
    bootstrap_database,
    compress_database_pages,
    compress_file,
    dbpage_supported,
    decompress_file,
    read_snapshot_marker,
    snapshot_marker_path,
    sqlite_dbpage_available,
)
from tests.fake_gcs import FakeStorageClient, split_chunks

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
    assert status.method == "stream"  # I5-8 §7.1-13: the reload went through the streamed restore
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


# ---------------------------------------------------------------- I5-4 upload without a staging copy (sqlite_dbpage)

_PAGE_SIZE = 16384
# Bytes of the 100-byte page-1 header that a backup-API copy rewrites when its destination commits: file change
# counter (24..27), schema cookie (40..43, set to the destination's old cookie + 1), version-valid-for (92..95),
# SQLITE_VERSION_NUMBER (96..99). Everything else must match.
_BACKUP_HEADER_COUNTERS = frozenset(range(24, 28)) | frozenset(range(40, 44)) | frozenset(range(92, 100))


def _dbpage_required() -> bool:
    return os.environ.get("REQUIRE_SQLITE_DBPAGE", "").strip().lower() in {"1", "true", "yes", "on"}


@pytest.fixture
def require_dbpage() -> None:
    """Skip where SQLite lacks sqlite_dbpage (Ubuntu's 3.45 .venv), but fail under REQUIRE_SQLITE_DBPAGE=1 (CI)."""
    if sqlite_dbpage_available():
        return
    message = f"SQLite {sqlite3.sqlite_version} has no sqlite_dbpage (SQLITE_ENABLE_DBPAGE_VTAB)"
    if _dbpage_required():
        pytest.fail(f"{message}, but REQUIRE_SQLITE_DBPAGE=1 (runtime image must support it)")
    pytest.skip(message)


def _i54_settings(tmp_path: Path, *, snapshot_blob: str = _BLOB, **overrides):
    # Short busy timeout: tests that deliberately block the upload's TRUNCATE checkpoint would otherwise wait 5 s.
    cfg = _make_settings(tmp_path, storage_mode="cloud_run_snapshot", snapshot_blob=snapshot_blob)
    return replace(cfg, sqlite_busy_timeout_ms=100, **overrides)


def _insert_row(conn: sqlite3.Connection, n: int) -> None:
    conn.execute(
        """
        INSERT INTO contents (
            canonical_url, url, external_id, source_type, source, source_label,
            source_group, categories, author, published_date, published_at,
            title, summary, clean_content, original_text, image_urls, metadata,
            collected_ymd, created_at, updated_at
        ) VALUES (?, ?, ?, 'news', 'etnews', '전자신문', 'news', '[]', '', '2026-12-01',
                  '2026-12-01T00:00:00+00:00', ?, NULL, '삼성전자 파운드리 본문', '', '[]', '{}', '20261201',
                  '2026-12-08T00:00:00Z', '2026-12-08T00:00:00Z')
        """,
        (f"https://etnews.com/x{n}", f"https://etnews.com/x{n}", f"x{n}", f"추가 {n}"),
    )


def _seed_i54(cfg, n: int = 300) -> None:
    _seed_embeddings(cfg.db_path, cfg, n)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            """
            INSERT INTO synced_files (file_key, source_type, base_ymd, fingerprint, record_count, synced_at)
            VALUES ('gcs:news_data/20261201/etnews.json', 'news', '20261201', 'etag1', ?, '2026-12-08T00:00:00Z')
            """,
            (n,),
        )


def _restore_uploaded(bucket, blob_name: str, out_dir: Path, name: str) -> Path:
    """Decompress the object currently stored in the fake bucket with the production decompress_file()."""
    out_dir.mkdir(parents=True, exist_ok=True)
    compressed = out_dir / f"{name}.download"
    compressed.write_bytes(bucket.objects[blob_name].data)
    restored = out_dir / f"{name}.db"
    decompress_file(compressed, restored, snapshot_mod._detect_compression(blob_name))
    compressed.unlink()
    return restored


def _db_facts(db_path: Path) -> dict[str, object]:
    conn = sqlite3.connect(db_path)
    try:
        return {
            "integrity": conn.execute("PRAGMA integrity_check").fetchone()[0],
            "contents": conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0],
            "embeddings": conn.execute("SELECT COUNT(*) FROM content_embeddings").fetchone()[0],
            "synced_files": conn.execute("SELECT COUNT(*) FROM synced_files").fetchone()[0],
            "fts_hits": conn.execute(
                "SELECT COUNT(*) FROM contents_fts WHERE contents_fts MATCH '\"하이닉스\"'"
            ).fetchone()[0],
            "titles": {row[0] for row in conn.execute("SELECT title FROM contents")},
        }
    finally:
        conn.close()


def _stage_files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.glob(".snapshot_stage_*"))


def test_runtime_sqlite_has_dbpage_when_required(tmp_path: Path) -> None:
    """Runtime image guard (CI sets REQUIRE_SQLITE_DBPAGE=1): losing sqlite_dbpage must stop the build."""
    db = tmp_path / "probe.db"
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE t (x)")
        assert dbpage_supported(conn) == sqlite_dbpage_available()
    finally:
        conn.close()
    if _dbpage_required():
        assert sqlite_dbpage_available(), f"SQLite {sqlite3.sqlite_version} lacks sqlite_dbpage"


@pytest.mark.parametrize("enabled", [True, False], ids=["dbpage", "switch-off"])
def test_upload_staging_copy_exists_only_for_backup_method(tmp_path: Path, enabled: bool, request) -> None:
    if enabled:
        request.getfixturevalue("require_dbpage")
    cfg = _i54_settings(tmp_path, snapshot_direct_compress_enabled=enabled)
    _seed_i54(cfg)
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    at_upload: list[list[str]] = []
    bucket.before_upload = lambda _name: at_upload.append(sorted(p.name for p in tmp_path.glob(".snapshot_*")))

    status = SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot()

    assert status.action == "uploaded"
    assert status.method == ("dbpage" if enabled else "backup")
    (names,) = at_upload
    assert any(name.startswith(".snapshot_upload_") for name in names)
    assert any(name.startswith(".snapshot_stage_") for name in names) is (not enabled)
    assert not list(tmp_path.glob(".snapshot_*"))


@pytest.mark.parametrize(
    "snapshot_blob",
    ["search_db/news_search.db.zst", "search_db/news_search.db.gz", "search_db/news_search.db"],
    ids=["zstd", "gzip", "none"],
)
def test_dbpage_round_trip_is_byte_identical_to_live_db(
    tmp_path: Path, snapshot_blob: str, require_dbpage: None
) -> None:
    (tmp_path / "src").mkdir()
    cfg = _i54_settings(tmp_path / "src", snapshot_blob=snapshot_blob)
    _seed_i54(cfg)
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")

    status = SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot()  # run_optimize=True as in production
    assert (status.action, status.method, status.compacted) == ("uploaded", "dbpage", False)
    assert status.page_size == _PAGE_SIZE
    assert status.compressed_bytes == len(bucket.objects[snapshot_blob].data)
    if snapshot_blob.endswith((".zst", ".gz")):
        assert status.compressed_bytes < status.raw_bytes

    restored = _restore_uploaded(bucket, snapshot_blob, tmp_path / "out", "restored")
    live_bytes = cfg.db_path.read_bytes()  # every connection is closed: reading the file here is harmless
    assert status.raw_bytes == len(live_bytes)
    assert restored.read_bytes() == live_bytes

    facts = _db_facts(restored)
    assert facts == _db_facts(cfg.db_path)
    assert facts["integrity"] == "ok"
    assert (facts["contents"], facts["embeddings"], facts["synced_files"], facts["fts_hits"]) == (300, 300, 1, 300)
    assert not list((tmp_path / "src").glob(".snapshot_*"))


def test_dbpage_output_matches_backup_method_except_header_counters(tmp_path: Path, require_dbpage: None) -> None:
    cfg = _i54_settings(tmp_path / "src")
    (tmp_path / "src").mkdir()
    _seed_i54(cfg)
    out = tmp_path / "out"

    restored: dict[str, Path] = {}
    for enabled in (True, False):
        fake_gcs = _FakeStorageClient()
        manager = SnapshotManager(replace(cfg, snapshot_direct_compress_enabled=enabled), storage_client=fake_gcs)
        status = manager.upload_snapshot(force=True, run_optimize=False)
        restored[status.method] = _restore_uploaded(fake_gcs.bucket("test-bucket"), _BLOB, out, status.method)

    dbpage, backup = restored["dbpage"].read_bytes(), restored["backup"].read_bytes()
    assert len(dbpage) == len(backup)
    assert dbpage[_PAGE_SIZE:] == backup[_PAGE_SIZE:]  # page 2 onward
    assert dbpage[100:_PAGE_SIZE] == backup[100:_PAGE_SIZE]  # page 1 past the header
    header_diff = {i for i in range(100) if dbpage[i] != backup[i]}
    assert header_diff <= _BACKUP_HEADER_COUNTERS, sorted(header_diff)
    assert _db_facts(restored["dbpage"]) == _db_facts(restored["backup"])


def test_dbpage_includes_commits_still_in_the_wal(tmp_path: Path, require_dbpage: None) -> None:
    cfg = _i54_settings(tmp_path)
    _seed_i54(cfg)
    wal = Path(f"{cfg.db_path}-wal")

    # A reader that started before the commit stops any checkpoint from moving it into the DB file.
    blocker = sqlite3.connect(cfg.db_path)
    try:
        blocker.execute("BEGIN")
        blocker.execute("SELECT COUNT(*) FROM contents").fetchone()
        with db_session(cfg.db_path, settings=cfg, commit=True) as writer:
            _insert_row(writer, 1)
        assert wal.stat().st_size > 0

        fake_gcs = _FakeStorageClient()
        status = SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot(run_optimize=False)
        assert status.method == "dbpage"
        assert wal.stat().st_size > 0, "the upload's TRUNCATE checkpoint must have been blocked"
    finally:
        blocker.rollback()
        blocker.close()

    facts = _db_facts(_restore_uploaded(fake_gcs.bucket("test-bucket"), _BLOB, tmp_path / "out", "restored"))
    assert facts["integrity"] == "ok"
    assert "추가 1" in facts["titles"]
    assert facts["contents"] == 301


def test_dbpage_snapshot_ignores_writes_and_checkpoints_during_compression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, require_dbpage: None
) -> None:
    cfg = _i54_settings(tmp_path)
    _seed_i54(cfg)
    writer = get_connection(cfg.db_path, settings=cfg)
    blocker = sqlite3.connect(cfg.db_path)
    try:
        page_count = int(writer.execute("PRAGMA page_count").fetchone()[0])
        # Start state: one commit left in the WAL (the blocker keeps the upload's checkpoint from moving it).
        blocker.execute("BEGIN")
        blocker.execute("SELECT COUNT(*) FROM contents").fetchone()
        _insert_row(writer, 1)
        writer.commit()

        midway: dict[str, object] = {}

        def write_and_checkpoint() -> None:
            blocker.rollback()
            for n in range(2, 42):
                _insert_row(writer, n)
            writer.execute("DELETE FROM contents WHERE title = '문서 0'")
            writer.commit()
            midway["checkpoint"] = tuple(writer.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone())
            midway["contents"] = writer.execute("SELECT COUNT(*) FROM contents").fetchone()[0]

        real_sink = snapshot_mod._open_compressed_sink

        @contextmanager
        def sink_with_hook(dst_path: Path, compression: str):
            with real_sink(dst_path, compression) as sink:
                writes = 0

                class _Hooked:
                    def write(self, data: bytes) -> int:
                        nonlocal writes
                        writes += 1
                        if writes == page_count // 2:
                            write_and_checkpoint()
                        return sink.write(data)

                yield _Hooked()

        monkeypatch.setattr(snapshot_mod, "_open_compressed_sink", sink_with_hook)
        fake_gcs = _FakeStorageClient()
        status = SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot(run_optimize=False)
    finally:
        blocker.close()
        writer.close()

    assert status.method == "dbpage"
    busy, _log, backfilled = midway["checkpoint"]
    assert backfilled > 0, "the mid-stream checkpoint must have rewritten pages of the DB file under the stream"
    assert midway["contents"] == 300 + 41 - 1

    facts = _db_facts(_restore_uploaded(fake_gcs.bucket("test-bucket"), _BLOB, tmp_path / "out", "restored"))
    assert facts["integrity"] == "ok"
    assert facts["contents"] == 301  # state when the read transaction started
    assert "추가 1" in facts["titles"] and "문서 0" in facts["titles"]
    assert not any(f"추가 {n}" in facts["titles"] for n in range(2, 42))
    assert not list(tmp_path.glob(".snapshot_*"))


@pytest.mark.parametrize(
    "fake_pages_sql",
    [
        f"SELECT 1, zeroblob({_PAGE_SIZE}) UNION ALL SELECT 3, zeroblob({_PAGE_SIZE})",  # gap in page numbers
        f"SELECT 1, zeroblob({_PAGE_SIZE})",  # fewer pages than page_count
        "SELECT 1, zeroblob(10)",  # wrong page length
        "SELECT 1, NULL",
    ],
    ids=["gap", "short", "length", "null"],
)
def test_stream_validation_failure_uploads_nothing_and_leaves_no_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_pages_sql: str
) -> None:
    # Runs without sqlite_dbpage too: the page query is replaced by a fake page stream.
    cfg = _i54_settings(tmp_path)
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    bootstrap_database(cfg, storage_client=fake_gcs)  # empty DB, marker generation 0
    _seed_i54(cfg, 50)
    marker_before = read_snapshot_marker(cfg.db_path)
    monkeypatch.setattr(snapshot_mod, "dbpage_supported", lambda _conn: True)
    monkeypatch.setattr(snapshot_mod, "_DBPAGE_SQL", fake_pages_sql)

    with pytest.raises(SnapshotStreamError):
        SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot(run_optimize=False)

    assert bucket.upload_calls == [] and _BLOB not in bucket.objects
    assert not list(tmp_path.glob(".snapshot_*"))
    assert read_snapshot_marker(cfg.db_path) == marker_before
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:  # the live DB is not left locked
        conn.execute("BEGIN IMMEDIATE")
        _insert_row(conn, 1)


@pytest.mark.parametrize(
    "where",
    ["pgno <> 2", "pgno < 3"],
    ids=["skips-page-2", "stops-early"],
)
def test_stream_validation_catches_real_dbpage_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str, require_dbpage: None
) -> None:
    cfg = _i54_settings(tmp_path)
    _seed_i54(cfg, 50)
    fake_gcs = _FakeStorageClient()
    monkeypatch.setattr(
        snapshot_mod, "_DBPAGE_SQL", f"SELECT pgno, data FROM sqlite_dbpage('main') WHERE {where} ORDER BY pgno"
    )
    with pytest.raises(SnapshotStreamError):
        SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot(run_optimize=False)
    assert fake_gcs.bucket("test-bucket").upload_calls == []
    assert not list(tmp_path.glob(".snapshot_*"))


@pytest.mark.parametrize("failure", ["validation", "write-error"])
def test_compress_database_pages_always_ends_the_read_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    cfg = _i54_settings(tmp_path)
    _seed_i54(cfg, 20)
    if failure == "validation":
        monkeypatch.setattr(snapshot_mod, "_DBPAGE_SQL", "SELECT 2, zeroblob(10)")
        expected: type[Exception] = SnapshotStreamError
    else:
        monkeypatch.setattr(snapshot_mod, "_DBPAGE_SQL", f"SELECT 1, zeroblob({_PAGE_SIZE})")

        class _FullDisk:
            def write(self, data: bytes) -> int:
                raise OSError(28, "No space left on device")

        @contextmanager
        def failing_sink(dst_path: Path, compression: str):
            yield _FullDisk()

        monkeypatch.setattr(snapshot_mod, "_open_compressed_sink", failing_sink)
        expected = OSError

    conn = get_connection(cfg.db_path, settings=cfg)
    try:
        with pytest.raises(expected):
            compress_database_pages(conn, tmp_path / "out.zst", "zstd")
        assert not conn.in_transaction
        # No read lock is left behind: a TRUNCATE checkpoint from another connection succeeds right away.
        with db_session(cfg.db_path, settings=cfg) as other:
            _insert_row(other, 1)
            other.commit()
            assert other.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    finally:
        conn.close()


class _DbpageProbeFails:
    """Connection proxy whose sqlite_dbpage queries raise the given OperationalError (everything else is real)."""

    def __init__(self, conn: sqlite3.Connection, message: str) -> None:
        self._conn = conn
        self._message = message

    def execute(self, sql: str, *args):
        if "sqlite_dbpage" in sql:
            raise sqlite3.OperationalError(self._message)
        return self._conn.execute(sql, *args)

    def __getattr__(self, name: str):
        return getattr(self._conn, name)


@pytest.mark.parametrize(
    ("message", "supported"),
    [
        ("no such table: sqlite_dbpage", False),
        ("database is locked", None),
        ("disk I/O error", None),
        ("no such table: contents", None),
    ],
    ids=["missing-vtab", "locked", "io-error", "other-missing-table"],
)
def test_dbpage_supported_only_treats_missing_vtab_as_unsupported(message: str, supported: bool | None) -> None:
    conn = sqlite3.connect(":memory:")
    try:
        probe = _DbpageProbeFails(conn, message)
        if supported is None:
            with pytest.raises(sqlite3.OperationalError, match=message):
                dbpage_supported(probe)  # type: ignore[arg-type]
        else:
            assert dbpage_supported(probe) is supported  # type: ignore[arg-type]
    finally:
        conn.close()


def test_transient_dbpage_probe_error_aborts_upload_instead_of_backup_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    cfg = _i54_settings(tmp_path)
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    bootstrap_database(cfg, storage_client=fake_gcs)  # empty DB, marker generation 0
    _seed_i54(cfg, 30)
    marker_before = read_snapshot_marker(cfg.db_path)
    real_session = snapshot_mod.db_session

    @contextmanager
    def locked_probe_session(*args, **kwargs):
        with real_session(*args, **kwargs) as conn:
            yield _DbpageProbeFails(conn, "database is locked")

    monkeypatch.setattr(snapshot_mod, "db_session", locked_probe_session)
    with caplog.at_level(logging.WARNING, logger="app.db.snapshot"):
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            SnapshotManager(cfg, storage_client=fake_gcs).upload_snapshot(run_optimize=False)

    assert bucket.upload_calls == [] and _BLOB not in bucket.objects
    assert not list(tmp_path.glob(".snapshot_*"))  # neither a staging copy nor a compressed file is left
    assert read_snapshot_marker(cfg.db_path) == marker_before
    assert not any("sqlite_dbpage" in r.getMessage() for r in caplog.records)  # no misleading fallback warning


def test_upload_method_selection_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    cfg = _i54_settings(tmp_path)
    _seed_i54(cfg, 30)

    def upload(settings, **kwargs):
        return SnapshotManager(settings, storage_client=_FakeStorageClient()).upload_snapshot(
            force=True, run_optimize=False, **kwargs
        )

    # Default: dbpage wherever SQLite supports it (runtime image), otherwise the backup copy (.venv).
    with caplog.at_level(logging.WARNING, logger="app.db.snapshot"):
        default = upload(cfg)
    assert default.method == ("dbpage" if sqlite_dbpage_available() else "backup")
    assert any("sqlite_dbpage" in r.getMessage() for r in caplog.records) is (not sqlite_dbpage_available())
    caplog.clear()

    # Switch off -> backup copy, no warning (deliberate choice).
    with caplog.at_level(logging.WARNING, logger="app.db.snapshot"):
        assert upload(replace(cfg, snapshot_direct_compress_enabled=False)).method == "backup"
    assert not caplog.records

    # Page size rewrite wins over everything: explicit, and auto when the live page size differs.
    assert upload(cfg, compact_page_size=True).method == "vacuum_into"
    assert upload(replace(cfg, sqlite_page_size=8192)).method == "vacuum_into"
    assert upload(replace(cfg, sqlite_page_size=8192), compact_page_size=False).method in {"dbpage", "backup"}

    # No sqlite_dbpage -> backup copy; WARNING only in cloud_run_snapshot mode (the memory saving is lost there).
    monkeypatch.setattr(snapshot_mod, "dbpage_supported", lambda _conn: False)
    with caplog.at_level(logging.WARNING, logger="app.db.snapshot"):
        assert upload(cfg).method == "backup"
    assert any("sqlite_dbpage" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.db.snapshot"):
        assert upload(replace(cfg, storage_mode="local")).method == "backup"
    assert not caplog.records
    assert not list(tmp_path.glob(".snapshot_*"))


def test_dbpage_query_has_no_temp_sort(tmp_path: Path, require_dbpage: None) -> None:
    cfg = _i54_settings(tmp_path)
    _seed_i54(cfg, 20)
    with db_session(cfg.db_path, settings=cfg) as conn:
        plan = " | ".join(str(row[3]) for row in conn.execute(f"EXPLAIN QUERY PLAN {snapshot_mod._DBPAGE_SQL}"))
    assert "sqlite_dbpage" in plan
    assert "TEMP B-TREE" not in plan.upper()


def test_snapshot_direct_compress_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SNAPSHOT_DIRECT_COMPRESS_ENABLED", raising=False)
    assert get_settings().snapshot_direct_compress_enabled is True
    for raw, expected in [("", True), ("true", True), ("1", True), ("ON", True), ("false", False), ("0", False),
                          ("off", False), ("No", False)]:
        monkeypatch.setenv("SNAPSHOT_DIRECT_COMPRESS_ENABLED", raw)
        assert get_settings().snapshot_direct_compress_enabled is expected, raw
    monkeypatch.setenv("SNAPSHOT_DIRECT_COMPRESS_ENABLED", "maybe")
    with pytest.raises(ValueError, match="SNAPSHOT_DIRECT_COMPRESS_ENABLED"):
        get_settings()


def test_startup_logs_sqlite_version_and_dbpage_support(tmp_path: Path, caplog) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    cfg = _make_settings(tmp_path, storage_mode="local")
    with caplog.at_level(logging.INFO, logger="app.main"):
        with TestClient(create_app(settings=cfg, storage_client=_FakeStorageClient())):
            pass
    expected = (
        f"Python {platform.python_version()}, SQLite {sqlite3.sqlite_version}, "
        f"sqlite_dbpage={sqlite_dbpage_available()}"
    )
    assert any(r.getMessage() == expected for r in caplog.records)


# ---------------------------------------------------------------- I5-8 streamed snapshot download
# Numbers in the test docstrings refer to DEV_PLAN_I5_8 §7.1 (unit test list).

_STREAM_BLOBS = {
    "zstd": "search_db/news_search.db.zst",
    "gzip": "search_db/news_search.db.gz",
    "none": "search_db/news_search.db",
}
_COMPRESSIONS = list(_STREAM_BLOBS)


def _source_db(directory: Path, n: int = 150, **overrides) -> tuple[Path, object]:
    """App-schema DB (WAL mode, embeddings + FTS) closed on return, so its bytes can be read directly."""
    directory.mkdir(parents=True, exist_ok=True)
    cfg = replace(_make_settings(directory, storage_mode="local"), **overrides)
    _seed_i54(cfg, n)
    return cfg.db_path, cfg


def _encode(db_bytes: bytes, compression: str, work: Path) -> bytes:
    """Object bytes exactly as compress_file (the upload codec settings) produces them."""
    work.mkdir(parents=True, exist_ok=True)
    raw, packed = work / "raw.db", work / "packed.obj"
    raw.write_bytes(db_bytes)
    compress_file(raw, packed, compression)
    data = packed.read_bytes()
    raw.unlink()
    packed.unlink()
    return data


def _stream_cfg(directory: Path, compression: str = "zstd", **overrides):
    directory.mkdir(parents=True, exist_ok=True)
    cfg = _make_settings(directory, storage_mode="cloud_run_snapshot", snapshot_blob=_STREAM_BLOBS[compression])
    return replace(cfg, **overrides)


def _snapshot_temp_files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.glob(".snapshot_*"))


def _live_state(cfg) -> dict[str, object]:
    """Everything a failed restore must leave untouched (all connections are closed when this runs)."""
    def read(path: Path) -> bytes | None:
        return path.read_bytes() if path.exists() else None

    db_bytes = read(cfg.db_path)
    return {
        "db_sha256": None if db_bytes is None else hashlib.sha256(db_bytes).hexdigest(),
        "marker": read(snapshot_marker_path(cfg.db_path)),
        "wal": read(Path(f"{cfg.db_path}-wal")),
        "shm": read(Path(f"{cfg.db_path}-shm")),
    }


def _restored_instance(tmp_path: Path, compression: str):
    """A cloud instance that restored generation 1, with sentinel WAL sidecars, and a newer generation 2 to fetch."""
    src_db, _ = _source_db(tmp_path / "src", 150)
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    blob_name = _STREAM_BLOBS[compression]
    bucket.put_bytes(blob_name, _encode(src_db.read_bytes(), compression, tmp_path / "enc"))
    cfg = _stream_cfg(tmp_path / "dst", compression)
    assert bootstrap_database(cfg, storage_client=fake_gcs).generation == 1
    Path(f"{cfg.db_path}-wal").write_bytes(b"wal-sentinel")
    Path(f"{cfg.db_path}-shm").write_bytes(b"shm-sentinel")

    newer_db, _ = _source_db(tmp_path / "src2", 180)
    newer = _encode(newer_db.read_bytes(), compression, tmp_path / "enc")
    bucket.put_bytes(blob_name, newer)
    return cfg, fake_gcs, bucket, blob_name, newer


def _assert_failed_restore_left_everything(cfg, before: dict[str, object], generation_before: int | None = 1) -> None:
    assert _live_state(cfg) == before
    assert _snapshot_temp_files(cfg.db_path.parent) == []
    assert SnapshotManager(cfg, storage_client=_FakeStorageClient()).local_generation() == generation_before


def _flip_byte(data: bytes, offset: int) -> bytes:
    return data[:offset] + bytes([data[offset] ^ 0xFF]) + data[offset + 1 :]


@pytest.mark.parametrize("compression", _COMPRESSIONS)
def test_stream_restore_round_trip_matches_decompress_file(
    tmp_path: Path, compression: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§7.1-1: bootstrap restores with method=stream, byte-identical to decompress_file of the same object."""
    src_cfg = _stream_cfg(tmp_path / "src", compression)
    _seed_i54(src_cfg, 150)
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    blob_name = _STREAM_BLOBS[compression]
    SnapshotManager(src_cfg, storage_client=fake_gcs).upload_snapshot()  # the real upload produces the object
    data = bucket.objects[blob_name].data
    expected = _restore_uploaded(bucket, blob_name, tmp_path / "expected", "expected").read_bytes()

    cfg = _stream_cfg(tmp_path / "dst", compression)
    Path(f"{cfg.db_path}-wal").write_bytes(b"stale-wal-bytes")
    before_init: list[bytes] = []
    real_init_db = snapshot_mod.init_db

    def recording_init_db(db_path, **kwargs):
        before_init.append(Path(db_path).read_bytes())  # restored file, no connection open on it yet
        return real_init_db(db_path, **kwargs)

    monkeypatch.setattr(snapshot_mod, "init_db", recording_init_db)
    status = bootstrap_database(cfg, storage_client=fake_gcs)

    assert (status.action, status.method) == ("restored", "stream")
    assert before_init == [expected]
    assert status.raw_bytes == len(expected) == cfg.db_path.stat().st_size
    assert status.compressed_bytes == len(data)
    assert status.generation == bucket.generation_of(blob_name) == read_snapshot_marker(cfg.db_path)["generation"]
    assert not Path(f"{cfg.db_path}-wal").exists()
    assert _snapshot_temp_files(cfg.db_path.parent) == []
    assert [call[0] for call in bucket.download_to_file_calls] == [blob_name]
    assert _db_facts(cfg.db_path)["integrity"] == "ok"
    assert _db_facts(cfg.db_path)["contents"] == 150


@pytest.mark.parametrize("enabled", [True, False], ids=["stream", "switch-off"])
def test_stream_restore_creates_no_compressed_temp_file(tmp_path: Path, enabled: bool) -> None:
    """§7.1-2: mid-download only .snapshot_db_* exists (stream); the switch-off path also has .snapshot_dl_*."""
    src_db, _ = _source_db(tmp_path / "src")
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    bucket.put_bytes(_BLOB, _encode(src_db.read_bytes(), "zstd", tmp_path / "enc"))
    cfg = _stream_cfg(tmp_path / "dst", snapshot_stream_download_enabled=enabled)
    seen: list[list[str]] = []
    bucket.during_download = lambda _name: seen.append(_snapshot_temp_files(cfg.db_path.parent))

    status = bootstrap_database(cfg, storage_client=fake_gcs)

    assert status.method == ("stream" if enabled else "file")
    (names,) = seen
    assert any(name.startswith(".snapshot_db_") for name in names)
    assert any(name.startswith(".snapshot_dl_") for name in names) is (not enabled)
    assert len(names) == (1 if enabled else 2)
    assert _snapshot_temp_files(cfg.db_path.parent) == []


def test_switch_off_uses_download_to_filename_and_restores_the_same_bytes(tmp_path: Path, caplog) -> None:
    """§7.1-3: SNAPSHOT_STREAM_DOWNLOAD_ENABLED=false -> method=file via download_to_filename, same result."""
    src_db, _ = _source_db(tmp_path / "src")
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    data = _encode(src_db.read_bytes(), "zstd", tmp_path / "enc")
    bucket.put_bytes(_BLOB, data)

    results: dict[bool, tuple[object, bytes]] = {}
    for enabled in (True, False):
        cfg = _stream_cfg(tmp_path / f"dst-{enabled}", snapshot_stream_download_enabled=enabled)
        calls_before = len(bucket.download_to_file_calls)
        with caplog.at_level(logging.INFO, logger="app.db.snapshot"):
            status = bootstrap_database(cfg, storage_client=fake_gcs)
        assert len(bucket.download_to_file_calls) == calls_before + (1 if enabled else 0)
        results[enabled] = (status, cfg.db_path.read_bytes())

    stream_status, stream_bytes = results[True]
    file_status, file_bytes = results[False]
    assert (stream_status.method, file_status.method) == ("stream", "file")
    assert file_bytes == stream_bytes
    assert (file_status.raw_bytes, file_status.compressed_bytes) == (stream_status.raw_bytes, len(data))
    assert file_status.generation == stream_status.generation == 1
    assert len(bucket.download_calls) == 2  # one download each; the file path went through download_to_filename
    messages = [r.getMessage() for r in caplog.records]
    assert any("(method=file)" in m and m.startswith("Downloading GCS snapshot") for m in messages)
    assert any("method=file, " in m and m.startswith("Restored snapshot generation") for m in messages)


def test_stream_sink_is_write_only_and_download_uses_library_defaults(tmp_path: Path) -> None:
    """§7.1-4: the sink handed to download_to_file has write() but no seek/tell/fileno; no extra kwargs."""
    src_db, _ = _source_db(tmp_path / "src", 40)
    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket("test-bucket")
    data = _encode(src_db.read_bytes(), "zstd", tmp_path / "enc")
    bucket.put_bytes(_BLOB, data)
    bootstrap_database(_stream_cfg(tmp_path / "dst"), storage_client=fake_gcs)

    ((_name, sink, kwargs),) = bucket.download_to_file_calls
    assert kwargs == {}  # checksum="auto", DEFAULT_RETRY: identical to download_to_filename
    assert hasattr(sink, "write")
    assert not any(hasattr(sink, attr) for attr in ("seek", "tell", "fileno", "read"))
    assert sink.compressed_bytes == len(data)
    assert sink.crc32c == bucket.objects[_BLOB].crc32c

    fresh = snapshot_mod._DecompressingSink(io.BytesIO(), "zstd")
    empty_crc = fresh.crc32c
    assert fresh.write(b"") == 0
    assert (fresh.compressed_bytes, fresh.raw_bytes, fresh.crc32c) == (0, 0, empty_crc)
    with pytest.raises(ValueError, match="Unsupported snapshot compression"):
        snapshot_mod._DecompressingSink(io.BytesIO(), "brotli")


_TRUNCATIONS = {
    "last-byte": lambda data: split_chunks(data[:-1]),
    "last-chunk": lambda data: split_chunks(data)[:-1],
    "half": lambda data: split_chunks(data[: len(data) // 2]),
}


@pytest.mark.parametrize("cut", list(_TRUNCATIONS))
@pytest.mark.parametrize("compression", _COMPRESSIONS)
def test_truncated_stream_fails_and_keeps_the_live_db(tmp_path: Path, compression: str, cut: str) -> None:
    """§7.1-5: a stream that ends early (no library error) is rejected; DB, sidecars, marker untouched."""
    cfg, fake_gcs, bucket, _blob_name, _newer = _restored_instance(tmp_path, compression)
    before = _live_state(cfg)
    bucket.download_chunks = _TRUNCATIONS[cut]

    with pytest.raises(SnapshotDownloadError, match="compressed bytes|incomplete"):
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()

    _assert_failed_restore_left_everything(cfg, before)


@pytest.mark.parametrize(
    ("compression", "data_end"),
    [("zstd", -1), ("zstd", None), ("gzip", -1), ("gzip", -8)],
    ids=["zstd-last-byte", "zstd-full", "gzip-last-byte", "gzip-no-trailer"],
)
def test_sink_finish_requires_the_end_of_the_compressed_stream(
    tmp_path: Path, compression: str, data_end: int | None
) -> None:
    """§7.1-5 (codec level): finish() fails unless the frame/member ended, independent of the size check."""
    src_db, _ = _source_db(tmp_path / "src", 40)
    data = _encode(src_db.read_bytes(), compression, tmp_path / "enc")[:data_end]
    sink = snapshot_mod._DecompressingSink(io.BytesIO(), compression)
    for chunk in split_chunks(data):
        sink.write(chunk)
    if data_end is None:
        sink.finish()
        assert sink.raw_bytes == src_db.stat().st_size
    else:
        with pytest.raises(SnapshotDownloadError, match="incomplete"):
            sink.finish()


@pytest.mark.parametrize("compression", _COMPRESSIONS)
def test_duplicated_chunk_fails_and_keeps_the_live_db(tmp_path: Path, compression: str) -> None:
    """§7.1-6: one chunk delivered twice (a bad resume) is rejected."""
    cfg, fake_gcs, bucket, _blob_name, _newer = _restored_instance(tmp_path, compression)
    before = _live_state(cfg)

    def duplicate_middle(data: bytes) -> list[bytes]:
        chunks = split_chunks(data)
        middle = len(chunks) // 2
        return chunks[: middle + 1] + chunks[middle:]

    bucket.download_chunks = duplicate_middle
    with pytest.raises(SnapshotDownloadError):
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()

    _assert_failed_restore_left_everything(cfg, before)


@pytest.mark.parametrize("compression", _COMPRESSIONS)
def test_flipped_byte_fails_and_keeps_the_live_db(tmp_path: Path, compression: str) -> None:
    """§7.1-7: a corrupted byte (e.g. in a resumed response the library does not verify) is rejected."""
    cfg, fake_gcs, bucket, _blob_name, newer = _restored_instance(tmp_path, compression)
    before = _live_state(cfg)
    offset = len(newer) // 2
    bucket.download_chunks = lambda data: split_chunks(_flip_byte(data, offset))

    match = "crc32c mismatch" if compression == "none" else "crc32c mismatch|decompression failed"
    with pytest.raises(SnapshotDownloadError, match=match):
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()

    _assert_failed_restore_left_everything(cfg, before)


@pytest.mark.parametrize(
    ("compression", "kind"),
    [("zstd", "garbage"), ("zstd", "two-frames"), ("gzip", "garbage"), ("gzip", "two-members")],
)
def test_bytes_after_the_end_of_the_stream_fail(tmp_path: Path, compression: str, kind: str) -> None:
    """§7.1-8: trailing bytes / a second frame or member are rejected even when the metadata matches them."""
    cfg, fake_gcs, bucket, blob_name, newer = _restored_instance(tmp_path, compression)
    before = _live_state(cfg)
    payload = newer + (b"trailing-garbage" if kind == "garbage" else newer)
    bucket.put_bytes(blob_name, payload)  # size and crc32c metadata describe the padded object

    with pytest.raises(SnapshotDownloadError, match="after the end"):
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()

    _assert_failed_restore_left_everything(cfg, before)


def _bad_sqlite_payload(kind: str, db_bytes: bytes) -> bytes:
    page_size = struct.unpack(">H", db_bytes[16:18])[0]
    if kind == "random":
        return random.Random(8).randbytes(64 * 1024)
    if kind == "missing-last-page":
        return db_bytes[:-page_size]
    if kind == "page-size-field":
        return db_bytes[:16] + struct.pack(">H", 1000) + db_bytes[18:]
    if kind == "partial-page":
        return db_bytes + b"\x00" * 100
    raise AssertionError(kind)


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        ("random", "not an SQLite database"),
        ("missing-last-page", "SQLite header"),
        ("page-size-field", "invalid SQLite page size"),
        ("partial-page", "whole number"),
    ],
)
def test_sqlite_header_check_rejects_bad_restored_files(tmp_path: Path, kind: str, match: str) -> None:
    """§7.1-9: valid compression but not a consistent SQLite file -> rejected before the swap."""
    cfg, fake_gcs, bucket, blob_name, _newer = _restored_instance(tmp_path, "zstd")
    before = _live_state(cfg)
    db_bytes = _source_db(tmp_path / "src3", 60)[0].read_bytes()
    bucket.put_bytes(blob_name, _encode(_bad_sqlite_payload(kind, db_bytes), "zstd", tmp_path / "enc"))

    with pytest.raises(SnapshotDownloadError, match=match):
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()

    _assert_failed_restore_left_everything(cfg, before)


def test_library_data_corruption_propagates_unchanged(tmp_path: Path) -> None:
    """§7.1-10: the library's own DataCorruption (raised after all bytes were written) passes through as is."""
    from google.cloud.storage.exceptions import DataCorruption

    cfg, fake_gcs, bucket, _blob_name, _newer = _restored_instance(tmp_path, "zstd")
    before = _live_state(cfg)
    bucket.download_error = DataCorruption(None, "Checksum mismatch while downloading")

    with pytest.raises(DataCorruption):
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()

    _assert_failed_restore_left_everything(cfg, before)


class _FailingDst:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    def write(self, data: bytes) -> int:
        raise self.exc

    def flush(self) -> None:  # pragma: no cover - never reached
        pass


@pytest.mark.parametrize(
    "inner",
    [
        ConnectionResetError(104, "Connection reset by peer"),
        BrokenPipeError(32, "Broken pipe"),
        OSError(errno.ENOSPC, "No space left on device"),
        zstd.ZstdError("simulated codec failure"),
    ],
    ids=["connection-reset", "broken-pipe", "enospc", "zstd-error"],
)
def test_sink_errors_are_never_retriable_by_the_library(inner: BaseException) -> None:
    """§7.1-11: every sink failure surfaces as SnapshotDownloadError, which google-cloud-storage never retries."""
    from google.cloud.storage.retry import _should_retry

    sink = snapshot_mod._DecompressingSink(_FailingDst(inner), "none")  # type: ignore[arg-type]
    with pytest.raises(SnapshotDownloadError) as excinfo:
        sink.write(b"x" * 8192)
    exc = excinfo.value
    assert exc.__cause__ is inner
    assert not _should_retry(exc)
    assert not isinstance(exc, (ConnectionError, OSError, ValueError))
    assert sink.compressed_bytes == 0  # the failed chunk is not counted (the library does not count it either)

    with pytest.raises(SnapshotDownloadError, match="already failed"):
        sink.write(b"y")
    with pytest.raises(SnapshotDownloadError):
        sink.finish()


def test_real_codec_error_is_wrapped_and_enospc_during_restore_keeps_the_live_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§7.1-11 (end to end): a real ZstdError and a full /tmp both fail cleanly."""
    from google.cloud.storage.retry import _should_retry

    sink = snapshot_mod._DecompressingSink(io.BytesIO(), "zstd")
    with pytest.raises(SnapshotDownloadError, match="decompression failed") as excinfo:
        sink.write(b"this is not a zstd frame at all" * 300)
    assert isinstance(excinfo.value.__cause__, zstd.ZstdError)
    assert not _should_retry(excinfo.value)

    cfg, fake_gcs, _bucket, _blob_name, _newer = _restored_instance(tmp_path, "zstd")
    before = _live_state(cfg)

    class _FullTmpSink(snapshot_mod._DecompressingSink):
        def _emit(self, out) -> None:
            if out:
                raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(snapshot_mod, "_DecompressingSink", _FullTmpSink)
    with pytest.raises(SnapshotDownloadError, match="No space left") as excinfo:
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()
    assert isinstance(excinfo.value.__cause__, OSError)
    _assert_failed_restore_left_everything(cfg, before)


def test_missing_crc32c_metadata_warns_but_size_is_still_checked(tmp_path: Path, caplog) -> None:
    """§7.1-12: no crc32c in the metadata -> restore with one WARNING; a short stream still fails."""
    cfg, fake_gcs, bucket, blob_name, _newer = _restored_instance(tmp_path, "zstd")
    bucket.objects[blob_name].crc32c = None

    before = _live_state(cfg)
    bucket.download_chunks = _TRUNCATIONS["last-chunk"]
    with pytest.raises(SnapshotDownloadError, match="compressed bytes"):
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()
    _assert_failed_restore_left_everything(cfg, before)

    bucket.download_chunks = None
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.db.snapshot"):
        status = SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()
    assert (status.action, status.method, status.generation) == ("restored", "stream", 2)
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and "no crc32c" in warnings[0]


def test_reload_uses_stream_and_a_failed_reload_keeps_the_previous_generation(tmp_path: Path, caplog) -> None:
    """§7.1-13: refresh_if_stale reloads with method=stream; a failed reload raises and keeps generation/DB."""
    cfg, fake_gcs, bucket, _blob_name, _newer = _restored_instance(tmp_path, "zstd")
    manager = SnapshotManager(cfg, storage_client=fake_gcs)
    before = _live_state(cfg)

    bucket.download_chunks = _TRUNCATIONS["half"]
    with pytest.raises(SnapshotDownloadError):
        manager.refresh_if_stale()
    _assert_failed_restore_left_everything(cfg, before)

    bucket.download_chunks = None
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.db.snapshot"):
        status = manager.refresh_if_stale()
    assert (status.action, status.method) == ("reloaded", "stream")
    assert (status.previous_generation, status.generation) == (1, 2)
    assert manager.local_generation() == 2
    assert _db_facts(cfg.db_path)["contents"] == 180
    restored = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Restored snapshot generation")]
    assert len(restored) == 1
    assert re.search(r"method=stream, \d+\.\ds\) to ", restored[0]), restored[0]


def test_snapshot_stream_download_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """§7.1-13 (setting): default True; false/0/off -> False; anything else is rejected."""
    monkeypatch.delenv("SNAPSHOT_STREAM_DOWNLOAD_ENABLED", raising=False)
    assert get_settings().snapshot_stream_download_enabled is True
    for raw, expected in [("", True), ("true", True), ("1", True), ("false", False), ("0", False), ("off", False),
                          ("No", False)]:
        monkeypatch.setenv("SNAPSHOT_STREAM_DOWNLOAD_ENABLED", raw)
        assert get_settings().snapshot_stream_download_enabled is expected, raw
    monkeypatch.setenv("SNAPSHOT_STREAM_DOWNLOAD_ENABLED", "maybe")
    with pytest.raises(ValueError, match="SNAPSHOT_STREAM_DOWNLOAD_ENABLED"):
        get_settings()


def test_crc32c_uses_the_c_implementation() -> None:
    """Runtime image guard: the pure-Python crc32c fallback would make a 0.5 GB checksum take minutes."""
    assert google_crc32c.implementation == "c"
    assert snapshot_mod.google_crc32c is google_crc32c


@pytest.mark.parametrize("page_size", [4096, 16384], ids=["4k", "16k"])
@pytest.mark.parametrize("method", ["dbpage", "backup", "vacuum_into"])
def test_every_upload_method_round_trips_through_the_stream_restore(
    tmp_path: Path, method: str, page_size: int, request
) -> None:
    """Real upload_snapshot objects (all three methods, WAL DB with a commit still in the WAL) pass every check."""
    if method == "dbpage":
        request.getfixturevalue("require_dbpage")
    src_cfg = replace(
        _i54_settings(tmp_path / "src"),
        sqlite_page_size=page_size,
        snapshot_direct_compress_enabled=(method == "dbpage"),
    )
    (tmp_path / "src").mkdir()
    _seed_i54(src_cfg, 200)
    assert _page_size_of(src_cfg.db_path) == page_size

    fake_gcs = _FakeStorageClient()
    blocker = sqlite3.connect(src_cfg.db_path)  # keeps one commit in the WAL during the upload
    try:
        blocker.execute("BEGIN")
        blocker.execute("SELECT COUNT(*) FROM contents").fetchone()
        with db_session(src_cfg.db_path, settings=src_cfg, commit=True) as writer:
            assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            _insert_row(writer, 1)
        up = SnapshotManager(src_cfg, storage_client=fake_gcs).upload_snapshot(
            force=True, run_optimize=False, compact_page_size=(method == "vacuum_into")
        )
    finally:
        blocker.rollback()
        blocker.close()
    assert (up.method, up.page_size) == (method, page_size)

    dst_cfg = replace(_stream_cfg(tmp_path / "dst"), sqlite_page_size=page_size)
    status = SnapshotManager(dst_cfg, storage_client=fake_gcs).download_snapshot()

    assert (status.action, status.method, status.raw_bytes) == ("restored", "stream", up.raw_bytes)
    assert _page_size_of(dst_cfg.db_path) == page_size
    facts = _db_facts(dst_cfg.db_path)
    assert facts == _db_facts(src_cfg.db_path)
    assert (facts["integrity"], facts["contents"]) == ("ok", 201)
    assert _snapshot_temp_files(tmp_path / "dst") == []


@pytest.mark.parametrize(
    ("compression", "payload", "match"),
    [
        ("zstd", b"", "zstd frame incomplete"),
        ("zstd", zstd.ZstdCompressor().compress(b""), "not an SQLite database"),
        ("gzip", b"", "gzip member incomplete"),
        ("none", b"", "not an SQLite database"),
        ("none", b"SQLite format 3\x00" + b"\x10\x00" + b"\x00" * 82, "whole number"),
    ],
    ids=["zstd-0-bytes", "zstd-empty-frame", "gzip-0-bytes", "none-0-bytes", "none-header-only"],
)
def test_empty_or_tiny_objects_fail_and_keep_the_live_db(
    tmp_path: Path, compression: str, payload: bytes, match: str
) -> None:
    """Empty / header-only objects (size and crc32c metadata match them) never replace the live DB (I5-8 test pass)."""
    cfg, fake_gcs, bucket, blob_name, _newer = _restored_instance(tmp_path, compression)
    before = _live_state(cfg)
    bucket.put_bytes(blob_name, payload)

    with pytest.raises(SnapshotDownloadError, match=match):
        SnapshotManager(cfg, storage_client=fake_gcs).download_snapshot()

    _assert_failed_restore_left_everything(cfg, before)
