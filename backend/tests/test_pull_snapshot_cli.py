"""Tests for pulling the production GCS DB snapshot into the local SQLite DB."""

from __future__ import annotations

import re
import stat
import logging
import sqlite3
import datetime as dt
from pathlib import Path
from dataclasses import replace

import pytest

from app.config import get_settings
from tests.fake_gcs import crc32c_b64, split_chunks
from app.db.snapshot import compress_file
from app.db.connection import init_db, db_session
from app.db.pull_snapshot_cli import (
    PullError,
    main,
    marker_path,
    quick_check,
    pull_snapshot,
    read_db_stats,
    backup_database,
    find_open_handles,
)

BLOB = "search_db/news_search.db.zst"


class _FakeBlob:
    def __init__(self, bucket: "_FakeBucket", name: str) -> None:
        self._bucket = bucket
        self.name = name

    @property
    def generation(self) -> int | None:
        return self._bucket.generations.get(self.name)

    @property
    def size(self) -> int | None:
        data = self._bucket.store.get(self.name)
        return None if data is None else len(data)

    @property
    def updated(self) -> dt.datetime:
        return dt.datetime(2026, 12, 8, 0, 49, tzinfo=dt.timezone.utc)

    @property
    def crc32c(self) -> str | None:
        data = self._bucket.store.get(self.name)
        return None if data is None else crc32c_b64(data)

    def exists(self) -> bool:
        return self.name in self._bucket.store

    def download_to_filename(self, filename: str) -> None:
        self._bucket.downloads += 1
        Path(filename).write_bytes(self._bucket.store[self.name])

    def download_to_file(self, file_obj, **_kwargs) -> None:  # I5-8 streamed restore (8 KiB chunks like the client)
        self._bucket.downloads += 1
        for chunk in split_chunks(self._bucket.store[self.name]):
            file_obj.write(chunk)


class _FakeBucket:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.generations: dict[str, int] = {}
        self.downloads = 0

    def blob(self, name: str) -> _FakeBlob:
        return _FakeBlob(self, name)

    def get_blob(self, name: str) -> _FakeBlob | None:
        return _FakeBlob(self, name) if name in self.store else None

    def put(self, name: str, data: bytes) -> None:
        self.store[name] = data
        self.generations[name] = self.generations.get(name, 0) + 1


class _FakeStorageClient:
    def __init__(self) -> None:
        self.the_bucket = _FakeBucket()

    def bucket(self, name: str) -> _FakeBucket:
        assert name == "test-bucket"
        return self.the_bucket


def _settings(db_path: Path):
    return replace(
        get_settings(),
        storage_mode="local",
        db_path=db_path,
        gcs_bucket_name="test-bucket",
        gcs_snapshot_blob=BLOB,
    )


def _make_db(path: Path, n_rows: int, *, embed: bool = True) -> None:
    cfg = _settings(path)
    init_db(path, settings=cfg)
    with db_session(path, settings=cfg, commit=True) as conn:
        for i in range(1, n_rows + 1):
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, source_type, source, source_label, published_date,
                    published_at, title, clean_content, collected_ymd, created_at, updated_at
                ) VALUES (?, ?, 'telegram', 'd_ticker', 'd_ticker', '2026-12-07',
                          '2026-12-07T00:00:00+00:00', ?, ?, '20261207', 'now', 'now')
                """,
                (f"https://t.me/d_ticker/{i}", f"https://t.me/d_ticker/{i}", f"제목 {i}", f"본문 {i}"),
            )
            if embed:
                conn.execute(
                    """
                    INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)
                    VALUES (?, 'gemini-embedding-001', 768, 'h', ?, 'now')
                    """,
                    (i, b"\x01\x02" * 768),
                )
        conn.execute(
            """
            INSERT INTO sync_history (sync_source, date_range, content_scope, scanned_files,
                                      processed_files, upserted_count, embedded_count, synced_at)
            VALUES ('gcs', '20261207..20261207', 'all', 1, 1, ?, ?, '2026-12-08T00:49:06Z')
            """,
            (n_rows, n_rows if embed else 0),
        )


def _publish(client: _FakeStorageClient, tmp_path: Path, n_rows: int) -> None:
    src = tmp_path / f"prod_{n_rows}.db"
    _make_db(src, n_rows)
    compressed = tmp_path / f"prod_{n_rows}.db.zst"
    compress_file(src, compressed, "zstd")
    client.the_bucket.put(BLOB, compressed.read_bytes())


def _count(path: Path) -> tuple[int, int]:
    conn = sqlite3.connect(path)
    try:
        return (
            conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM content_embeddings").fetchone()[0],
        )
    finally:
        conn.close()


@pytest.fixture()
def env(tmp_path: Path):
    client = _FakeStorageClient()
    local_db = tmp_path / "data" / "news_search.db"
    local_db.parent.mkdir()
    _make_db(local_db, 2, embed=False)
    _publish(client, tmp_path, 5)
    return client, local_db, _settings(local_db)


def test_pull_replaces_local_db_and_backs_up_previous(env) -> None:
    client, local_db, cfg = env
    local_db.chmod(0o640)

    result = pull_snapshot(cfg, storage_client=client)

    assert result.action == "pulled"
    assert _count(local_db) == (5, 5)
    assert stat.S_IMODE(local_db.stat().st_mode) == 0o640  # 임시파일 0600 이 아닌 기존 권한 유지
    assert result.stats_before["all"] == 2 and result.stats_before["embedded"] == 0
    assert result.stats_after["all"] == 5 and result.stats_after["embedded"] == 5
    assert result.backup_path is not None and result.backup_path.parent == local_db.parent / "backups"
    assert _count(result.backup_path) == (2, 0)
    assert marker_path(local_db).is_file()
    assert not list(local_db.parent.glob(".snapshot_*"))


def test_second_pull_skips_until_snapshot_or_local_db_changes(env, tmp_path: Path) -> None:
    client, local_db, cfg = env
    pull_snapshot(cfg, storage_client=client)
    assert client.the_bucket.downloads == 1

    # 운영 스냅샷·로컬 DB 모두 그대로 → 건너뜀 (읽기 전용 통계 조회로 생긴 빈 -wal 은 무시)
    assert pull_snapshot(cfg, storage_client=client).action == "skipped_unchanged"
    assert client.the_bucket.downloads == 1

    # --force 는 다시 받음
    assert pull_snapshot(cfg, storage_client=client, force=True, backup=False).action == "pulled"
    assert client.the_bucket.downloads == 2

    # 로컬 DB 를 고치면 다시 받음
    with db_session(local_db, settings=cfg, commit=True) as conn:
        conn.execute("DELETE FROM content_embeddings WHERE content_id = 1")
    assert pull_snapshot(cfg, storage_client=client, backup=False).action == "pulled"
    assert _count(local_db) == (5, 5)

    # 운영 스냅샷이 새로 올라오면 다시 받음
    _publish(client, tmp_path, 7)
    assert pull_snapshot(cfg, storage_client=client, backup=False).action == "pulled"
    assert _count(local_db) == (7, 7)


def test_missing_snapshot_leaves_local_db_untouched(env) -> None:
    client, local_db, cfg = env
    client.the_bucket.store.clear()

    with pytest.raises(PullError, match="운영 스냅샷이 없습니다"):
        pull_snapshot(cfg, storage_client=client)
    assert _count(local_db) == (2, 0)


def test_output_path_keeps_local_db(env, tmp_path: Path) -> None:
    client, local_db, cfg = env
    out = tmp_path / "inspect" / "prod.db"

    result = pull_snapshot(cfg, storage_client=client, output=out)

    assert result.action == "pulled" and result.backup_path is None
    assert _count(out) == (5, 5)
    assert _count(local_db) == (2, 0)


def test_dry_run_and_cancel_do_not_download(env) -> None:
    client, local_db, cfg = env

    assert pull_snapshot(cfg, storage_client=client, dry_run=True).action == "dry_run"
    assert pull_snapshot(cfg, storage_client=client, confirm=lambda: False).action == "cancelled"
    assert client.the_bucket.downloads == 0
    assert _count(local_db) == (2, 0)
    assert not (local_db.parent / "backups").exists()


def test_refuses_when_db_is_open_by_a_process(env) -> None:
    client, local_db, cfg = env

    with local_db.open("rb"):
        assert find_open_handles(local_db)
        with pytest.raises(PullError, match="열고 있는 프로세스"):
            pull_snapshot(cfg, storage_client=client)
    assert client.the_bucket.downloads == 0
    assert _count(local_db) == (2, 0)


def test_backup_prunes_to_keep_count(tmp_path: Path) -> None:
    db = tmp_path / "news_search.db"
    _make_db(db, 1)
    backups = tmp_path / "backups"
    backups.mkdir()
    for stamp in ("20261201_000000", "20261202_000000", "20261203_000000"):
        (backups / f"news_search_{stamp}.db").write_bytes(b"old")
    (backups / "unrelated.db").write_bytes(b"keep")

    created = backup_database(db, backups, keep=2)

    remaining = sorted(p.name for p in backups.iterdir())
    assert remaining == ["news_search_20261203_000000.db", created.name, "unrelated.db"]
    assert _count(created) == (1, 1)


@pytest.mark.parametrize("name", ["a#b.db", "a?b.db", "a%41b.db", "a b.db"])
def test_read_only_helpers_open_the_exact_path(tmp_path: Path, name: str) -> None:
    db = tmp_path / "db" / name
    db.parent.mkdir()
    _make_db(db, 3)

    stats = read_db_stats(db)
    assert stats is not None and "error" not in stats, stats
    assert (stats["all"], stats["telegram"], stats["embedded"]) == (3, 3, 3)
    assert quick_check(db) == "ok"
    backup = backup_database(db, tmp_path / "backups", keep=0)
    assert _count(backup) == (3, 3)
    # An unquoted "#" or "?" cuts the URI there: SQLite then creates an empty file ("a") beside the database.
    assert [p.name for p in db.parent.iterdir() if not p.name.startswith(name)] == []


_LOG_LINE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \[(INFO|WARNING|ERROR)\] [\w.]+\.py \d+: ")


def test_main_requires_yes_when_not_interactive(env, monkeypatch, capsys) -> None:
    client, local_db, cfg = env
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    assert main([], storage_client=client) == 2
    out = capsys.readouterr().out
    assert "[ERROR] pull_snapshot_cli.py" in out and "-y/--yes" in out


def test_main_pulls_with_yes(env, monkeypatch, capsys) -> None:
    client, local_db, cfg = env
    monkeypatch.setenv("DB_PATH", str(local_db))
    monkeypatch.setenv("GCS_BUCKET_NAME", "test-bucket")
    monkeypatch.setenv("GCS_SNAPSHOT_BLOB", BLOB)
    monkeypatch.setenv("STORAGE_MODE", "local")
    app_logger = logging.getLogger("app")
    handlers_before, level_before = list(app_logger.handlers), app_logger.level

    assert main(["-y", "--keep-backups", "1"], storage_client=client) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(_LOG_LINE.match(line) for line in lines), lines
    out = "\n".join(lines)
    assert "교체 후 현황: 전체 5 " in out and "(전체 +3, 임베딩 +5)" in out
    assert "snapshot.py" in out  # app.db.snapshot 다운로드·복원 로그도 같은 형식으로 출력
    assert _count(local_db) == (5, 5)

    assert main(["-y"], storage_client=client) == 0
    assert "변경 없음" in capsys.readouterr().out

    # 핸들러·레벨을 원래대로 되돌려 다른 테스트의 로깅(caplog 등)에 영향을 남기지 않는다.
    assert app_logger.handlers == handlers_before and app_logger.level == level_before
