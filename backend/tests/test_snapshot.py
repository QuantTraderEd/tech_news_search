"""Unit tests for GCS compressed SQLite snapshot manager and mode switching."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from app.config import get_settings
from app.db.connection import db_session, init_db
from app.db.snapshot import SnapshotManager, bootstrap_database


class _FakeBlob:
    def __init__(self, store: dict[str, bytes], name: str) -> None:
        self._store = store
        self.name = name

    def exists(self) -> bool:
        return self.name in self._store

    def download_to_filename(self, filename: str) -> None:
        if self.name not in self._store:
            raise FileNotFoundError(self.name)
        Path(filename).write_bytes(self._store[self.name])

    def upload_from_filename(self, filename: str) -> None:
        self._store[self.name] = Path(filename).read_bytes()


class _FakeBucket:
    def __init__(self, store: dict[str, bytes]) -> None:
        self._store = store

    def blob(self, name: str) -> _FakeBlob:
        return _FakeBlob(self._store, name)


class _FakeStorageClient:
    def __init__(self) -> None:
        self.buckets: dict[str, dict[str, bytes]] = {}

    def bucket(self, name: str) -> _FakeBucket:
        store = self.buckets.setdefault(name, {})
        return _FakeBucket(store)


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
