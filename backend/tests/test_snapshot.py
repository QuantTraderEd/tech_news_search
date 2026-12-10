"""Unit tests for GCS compressed SQLite snapshot manager and mode switching."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

import app.db.snapshot as snapshot_mod
from app.config import get_settings
from app.db.connection import db_session, get_connection, init_db
from app.db.pull_snapshot_cli import RemoteSnapshot, is_unchanged, marker_path
from app.db.snapshot import (
    SnapshotConflictError,
    SnapshotManager,
    SnapshotStreamError,
    bootstrap_database,
    compress_database_pages,
    dbpage_supported,
    decompress_file,
    read_snapshot_marker,
    snapshot_marker_path,
    sqlite_dbpage_available,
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
    expected = f"SQLite {sqlite3.sqlite_version}, sqlite_dbpage={sqlite_dbpage_available()}"
    assert any(r.getMessage() == expected for r in caplog.records)
