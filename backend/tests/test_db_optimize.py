"""I2-2: SQLite page_size for new DBs, init_db() idempotency on legacy 4 KiB DBs, compact_database() + CLI."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from app.config import DEFAULT_SQLITE_PAGE_SIZE, SQLITE_PAGE_SIZES, get_settings
from app.db import optimize_cli
from app.db.connection import db_session, get_connection, init_db, vacuum_into
from app.db.optimize_cli import (
    EXIT_BUSY,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    CompactionError,
    DatabaseBusyError,
    compact_database,
)

_GCS_URI = "gs://test-bucket/search_db/news_search.db.zst"
_GENERATION = 1796690963520911


def _cfg(page_size: int):
    return replace(get_settings(), sqlite_page_size=page_size)


def _page_size(db_file: Path) -> int:
    conn = sqlite3.connect(db_file)
    try:
        return int(conn.execute("PRAGMA page_size").fetchone()[0])
    finally:
        conn.close()


def _journal_mode(db_file: Path) -> str:
    conn = sqlite3.connect(db_file)
    try:
        return str(conn.execute("PRAGMA journal_mode").fetchone()[0])
    finally:
        conn.close()


def _file_state(db_file: Path) -> tuple:
    st = os.stat(db_file)
    wal = Path(f"{db_file}-wal")
    wal_state = None if not wal.exists() else (wal.stat().st_size, wal.stat().st_mtime_ns)
    return (st.st_size, st.st_mtime_ns, wal_state)


def _insert_doc(conn: sqlite3.Connection, n: int, *, body_repeat: int = 4) -> int:
    cur = conn.execute(
        """
        INSERT INTO contents (
            canonical_url, url, external_id, source_type, source, source_label,
            source_group, categories, author, published_date, published_at,
            title, summary, clean_content, original_text, image_urls, metadata,
            collected_ymd, created_at, updated_at
        ) VALUES (?, ?, ?, 'telegram', 'd_ticker', '딘스티커 (@d_ticker)', 'telegram', '[]', '@d_ticker',
                  '2026-12-01', '2026-12-01T00:00:00+00:00', ?, NULL, ?, '', '[]', '{}', '20261201',
                  '2026-12-08T00:00:00Z', '2026-12-08T00:00:00Z')
        """,
        (
            f"https://t.me/d_ticker/{n}",
            f"https://t.me/d_ticker/{n}",
            str(n),
            f"문서 {n} 반도체 HBM",
            f"본문 {n} 하이닉스 HBM3E 엔비디아 AI 공급망 " * body_repeat,
        ),
    )
    assert cur.lastrowid is not None
    return int(cur.lastrowid)


def _seed_fragmented_db(db_file: Path, *, docs: int = 1200) -> None:
    """4 KiB DB whose float16 embeddings (1,536B) are inserted newest-first, like the production backfill."""
    cfg = _cfg(4096)
    init_db(db_file, settings=cfg)
    with db_session(db_file, settings=cfg, commit=True) as conn:
        ids = [_insert_doc(conn, n) for n in range(docs)]
        for content_id in sorted(ids, reverse=True):  # ORDER BY published_date DESC -> non-sequential rowids
            conn.execute(
                "INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at) "
                "VALUES (?, 'gemini-embedding-001', 768, ?, ?, '2026-12-08T00:00:00Z')",
                (content_id, hashlib.sha256(str(content_id).encode()).hexdigest(), os.urandom(1536)),
            )
        # A deleted batch leaves free pages behind as well.
        conn.execute("DELETE FROM contents WHERE id % 10 = 0")
        conn.execute(
            "INSERT INTO synced_files (file_key, source_type, base_ymd, fingerprint, record_count, synced_at) "
            "VALUES ('gcs:news_data/20261201/x.json', 'telegram', '20261201', 'etag', 1, '2026-12-08T00:00:00Z')"
        )
    with db_session(db_file, settings=cfg) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _write_pull_marker(db_file: Path, *, matching: bool = True) -> dict:
    st = db_file.stat()
    payload = {
        "gcs_uri": _GCS_URI,
        "generation": _GENERATION,
        "snapshot_size": 123,
        "snapshot_updated": "2026-12-08T00:49:23+00:00",
        "pulled_at": "2026-12-08T01:01:04+00:00",
        "db_size": st.st_size if matching else st.st_size + 1,
        "db_mtime_ns": st.st_mtime_ns,
    }
    Path(f"{db_file}.snapshot.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _content_digest(db_file: Path) -> tuple:
    conn = sqlite3.connect(db_file)
    try:
        docs = hashlib.sha256()
        for row in conn.execute("SELECT * FROM contents ORDER BY id"):
            docs.update(repr(tuple(row)).encode())
        embs = hashlib.sha256()
        for row in conn.execute("SELECT * FROM content_embeddings ORDER BY content_id"):
            embs.update(repr(tuple(row)).encode())
        schema = tuple(conn.execute("SELECT type, name, sql FROM sqlite_master ORDER BY type, name").fetchall())
        return docs.hexdigest(), embs.hexdigest(), schema
    finally:
        conn.close()


def _assert_fts_integrity(db_file: Path) -> None:
    conn = sqlite3.connect(db_file)
    try:
        for table in ("contents_fts", "contents_fts_word"):
            conn.execute(f"INSERT INTO {table}({table}, rank) VALUES ('integrity-check', 1)")
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        conn.close()


def _leftovers(directory: Path) -> list[Path]:
    return [p for p in directory.iterdir() if ".compact_" in p.name or p.name.endswith("-journal")]


# ------------------------------------------------------------------------------------------------ settings


def test_sqlite_page_size_setting_default_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SQLITE_PAGE_SIZE", raising=False)
    assert get_settings().sqlite_page_size == DEFAULT_SQLITE_PAGE_SIZE == 16384

    for value in SQLITE_PAGE_SIZES:
        monkeypatch.setenv("SQLITE_PAGE_SIZE", f" {value} ")
        assert get_settings().sqlite_page_size == value

    monkeypatch.setenv("SQLITE_PAGE_SIZE", "")
    assert get_settings().sqlite_page_size == DEFAULT_SQLITE_PAGE_SIZE

    for bad in ("1024", "2048", "5000", "131072", "16k", "-4096"):
        monkeypatch.setenv("SQLITE_PAGE_SIZE", bad)
        with pytest.raises(ValueError, match="SQLITE_PAGE_SIZE"):
            get_settings()


# ------------------------------------------------------------------------------------------------ new / existing DBs


@pytest.mark.parametrize("page_size", [8192, 16384])
def test_new_db_is_created_with_target_page_size_in_wal_mode(tmp_path: Path, page_size: int) -> None:
    db_file = tmp_path / "fresh.db"
    cfg = _cfg(page_size)
    init_db(db_file, settings=cfg)

    assert _page_size(db_file) == page_size  # no VACUUM needed
    assert _journal_mode(db_file) == "wal"

    with db_session(db_file, settings=cfg, commit=True) as conn:
        doc_id = _insert_doc(conn, 1)
        conn.execute(
            "INSERT INTO content_embeddings VALUES (?, 'm', 768, 'h', ?, '2026-12-08T00:00:00Z')",
            (doc_id, b"\x00" * 1536),
        )
    with db_session(db_file, settings=cfg) as conn:
        assert conn.execute("PRAGMA page_size").fetchone()[0] == page_size
        assert conn.execute("SELECT rowid FROM contents_fts WHERE contents_fts MATCH '\"하이닉스\"'").fetchall()
    _assert_fts_integrity(db_file)


def test_existing_4096_db_keeps_page_size_and_init_db_is_mtime_idempotent(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    _seed_fragmented_db(db_file, docs=50)
    assert _page_size(db_file) == 4096

    # Default settings now target 16 KiB, but an existing file must never be rewritten implicitly.
    cfg = _cfg(16384)
    init_db(db_file, settings=cfg)
    before = _file_state(db_file)
    init_db(db_file, settings=cfg)
    init_db(db_file, settings=cfg)
    with db_session(db_file, settings=cfg) as conn:
        conn.execute("SELECT COUNT(*) FROM contents").fetchone()
    conn = get_connection(db_file, settings=cfg)
    conn.close()
    assert _file_state(db_file) == before
    assert _page_size(db_file) == 4096
    assert _journal_mode(db_file) == "wal"


def test_vacuum_into_applies_page_size_from_wal_source_unlike_in_place_vacuum(tmp_path: Path) -> None:
    db_file = tmp_path / "wal.db"
    _seed_fragmented_db(db_file, docs=30)

    conn = sqlite3.connect(db_file, isolation_level=None)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        # SQLite ignores PRAGMA page_size for an in-place VACUUM while in WAL mode...
        conn.execute("PRAGMA page_size = 16384")
        conn.execute("VACUUM")
        assert conn.execute("PRAGMA page_size").fetchone()[0] == 4096
        # ...but VACUUM INTO honours it (the reason compact_database() builds a staging copy).
        out = vacuum_into(conn, tmp_path / "out.db", page_size=16384)
    finally:
        conn.close()
    assert _page_size(out) == 16384
    assert _content_digest(out)[:2] == _content_digest(db_file)[:2]
    with pytest.raises(FileExistsError):
        conn = sqlite3.connect(db_file)
        try:
            vacuum_into(conn, out, page_size=16384)
        finally:
            conn.close()


# ------------------------------------------------------------------------------------------------ compact_database


def test_compact_database_converts_fragmented_4096_db_and_preserves_everything(tmp_path: Path) -> None:
    db_file = tmp_path / "news_search.db"
    _seed_fragmented_db(db_file)
    marker = _write_pull_marker(db_file)
    digest_before = _content_digest(db_file)
    size_before = db_file.stat().st_size

    report = compact_database(db_file, target_page_size=16384, settings=_cfg(16384))

    assert report.action == "compacted"
    assert report.verified and report.fts_optimized
    assert report.before.page_size == 4096 and report.after is not None and report.after.page_size == 16384
    assert report.before.embeddings_leaf_fill is not None and report.before.embeddings_leaf_fill < 0.70
    assert report.after.embeddings_leaf_fill is not None and report.after.embeddings_leaf_fill > 0.85
    assert report.after.freelist_count == 0
    assert report.saved_bytes > 0.20 * size_before  # meaningful shrink of the fragmented file
    assert db_file.stat().st_size == report.after.file_bytes < size_before

    # Data, schema (tables/indexes/triggers) and both FTS5 indexes are intact; WAL mode is restored.
    assert _content_digest(db_file) == digest_before
    assert _page_size(db_file) == 16384
    assert _journal_mode(db_file) == "wal"
    _assert_fts_integrity(db_file)
    assert report.counts["contents"] == 1080 and report.counts["content_embeddings"] == 1080

    # Triggers still keep both FTS5 indexes in sync after the rebuild.
    cfg = _cfg(16384)
    with db_session(db_file, settings=cfg, commit=True) as conn:
        new_id = _insert_doc(conn, 99999)
        conn.execute("UPDATE contents SET title = '마이크론 증설' WHERE id = ?", (new_id,))
    with db_session(db_file, settings=cfg) as conn:
        assert [r[0] for r in conn.execute("SELECT rowid FROM contents_fts WHERE contents_fts MATCH '\"마이크론\"'")] == [
            new_id
        ]
        assert [r[0] for r in conn.execute("SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH '마이크론'")] == [
            new_id
        ]
    _assert_fts_integrity(db_file)

    # I5-1 lineage: generation preserved, size/mtime fingerprint refreshed to the compacted file
    # (taken right after compaction, before the trigger check above wrote to the DB).
    saved = json.loads(Path(f"{db_file}.snapshot.json").read_text(encoding="utf-8"))
    assert report.marker_updated and report.marker_generation == _GENERATION
    assert saved["generation"] == marker["generation"] and saved["gcs_uri"] == marker["gcs_uri"]
    assert saved["db_size"] == report.after.file_bytes
    assert saved["snapshot_size"] == marker["snapshot_size"]
    assert "compacted_at" in saved
    assert not _leftovers(tmp_path)


def test_compact_marker_fingerprint_matches_pull_cli_unchanged_check(tmp_path: Path) -> None:
    from app.db.pull_snapshot_cli import RemoteSnapshot, is_unchanged

    db_file = tmp_path / "news_search.db"
    _seed_fragmented_db(db_file, docs=200)
    _write_pull_marker(db_file)
    remote = RemoteSnapshot(gcs_uri=_GCS_URI, generation=_GENERATION, size=123, updated=None)
    assert is_unchanged(db_file, remote)

    compact_database(db_file, target_page_size=16384, settings=_cfg(16384))
    # Logically identical DB of the same generation: pull_prod_db.sh still skips the re-download.
    assert is_unchanged(db_file, remote)


def test_compact_keeps_marker_fingerprint_when_db_was_modified_locally(tmp_path: Path) -> None:
    db_file = tmp_path / "news_search.db"
    _seed_fragmented_db(db_file, docs=100)
    marker = _write_pull_marker(db_file, matching=False)

    report = compact_database(db_file, target_page_size=8192, settings=_cfg(8192))

    assert report.action == "compacted" and _page_size(db_file) == 8192
    saved = json.loads(Path(f"{db_file}.snapshot.json").read_text(encoding="utf-8"))
    assert report.marker_updated is False and report.marker_generation == _GENERATION
    assert saved == marker  # local edits must keep looking "modified" to pull_snapshot_cli


def test_compact_skips_optimized_db_and_force_rewrites(tmp_path: Path) -> None:
    db_file = tmp_path / "news_search.db"
    _seed_fragmented_db(db_file, docs=300)
    cfg = _cfg(16384)
    assert compact_database(db_file, settings=cfg).action == "compacted"

    state = _file_state(db_file)
    skipped = compact_database(db_file, settings=cfg)
    assert skipped.action == "skipped" and "already optimized" in skipped.reason
    assert skipped.after is None and skipped.counts["contents"] == 270
    assert _file_state(db_file) == state  # no rewrite, no mtime change

    dry = compact_database(db_file, settings=_cfg(8192), dry_run=True)
    assert dry.action == "dry_run" and "page_size 16384 != target 8192" in dry.reason
    assert _file_state(db_file) == state and _page_size(db_file) == 16384

    forced = compact_database(db_file, settings=cfg, force=True, run_fts_optimize=False)
    assert forced.action == "compacted" and forced.reason.startswith("forced")
    assert forced.fts_optimized is False
    assert _page_size(db_file) == 16384
    _assert_fts_integrity(db_file)


def test_compact_aborts_without_touching_db_when_another_connection_is_open(tmp_path: Path) -> None:
    db_file = tmp_path / "news_search.db"
    _seed_fragmented_db(db_file, docs=100)
    digest = _content_digest(db_file)

    holder = get_connection(db_file, settings=_cfg(4096))  # e.g. a running API server / sync
    try:
        holder.execute("SELECT COUNT(*) FROM contents").fetchone()
        with pytest.raises(DatabaseBusyError):
            compact_database(db_file, settings=replace(_cfg(16384), sqlite_busy_timeout_ms=200))
    finally:
        holder.close()

    assert _page_size(db_file) == 4096
    assert _journal_mode(db_file) == "wal"
    assert _content_digest(db_file) == digest
    assert not _leftovers(tmp_path)


def test_compact_staging_verification_failure_leaves_original_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "news_search.db"
    _seed_fragmented_db(db_file, docs=100)
    _write_pull_marker(db_file)
    raw_before = db_file.read_bytes()
    marker_before = Path(f"{db_file}.snapshot.json").read_bytes()
    state = _file_state(db_file)

    def broken_verify(conn, *, label, expected, page_size):  # noqa: ANN001
        raise CompactionError(f"{label}: simulated FTS5 integrity-check failure")

    monkeypatch.setattr(optimize_cli, "_verify", broken_verify)
    with pytest.raises(CompactionError, match="staging"):
        compact_database(db_file, settings=_cfg(16384))

    assert db_file.read_bytes() == raw_before
    assert _file_state(db_file)[:2] == state[:2]
    assert Path(f"{db_file}.snapshot.json").read_bytes() == marker_before
    assert not _leftovers(tmp_path)


def test_compact_copy_failure_rolls_back_and_restores_wal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "news_search.db"
    _seed_fragmented_db(db_file, docs=100)
    _write_pull_marker(db_file)
    digest = _content_digest(db_file)
    marker_before = Path(f"{db_file}.snapshot.json").read_bytes()
    real_connect = optimize_cli._connect

    class _FailingBackup:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self._conn = conn

        def backup(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise sqlite3.OperationalError("simulated I/O error during copy")

        def __getattr__(self, name: str):
            return getattr(self._conn, name)

    def connect(path: Path, settings):  # noqa: ANN001
        conn = real_connect(path, settings)
        return _FailingBackup(conn) if ".compact_" in Path(path).name else conn

    monkeypatch.setattr(optimize_cli, "_connect", connect)
    with pytest.raises(sqlite3.OperationalError, match="simulated"):
        compact_database(db_file, settings=_cfg(16384))

    assert _page_size(db_file) == 4096
    assert _journal_mode(db_file) == "wal"
    assert _content_digest(db_file) == digest
    _assert_fts_integrity(db_file)
    assert Path(f"{db_file}.snapshot.json").read_bytes() == marker_before
    assert not _leftovers(tmp_path)


def test_compact_rejects_bad_target_and_missing_db(tmp_path: Path) -> None:
    db_file = tmp_path / "news_search.db"
    with pytest.raises(FileNotFoundError):
        compact_database(db_file, settings=_cfg(16384))
    init_db(db_file, settings=_cfg(4096))
    with pytest.raises(ValueError, match="page size"):
        compact_database(db_file, target_page_size=12288, settings=_cfg(16384))


# ------------------------------------------------------------------------------------------------ CLI


def _run_cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict]:
    code = optimize_cli.main(list(argv))
    out = capsys.readouterr().out
    return code, json.loads(out)


def test_cli_exit_codes_and_json_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_file = tmp_path / "news_search.db"
    _seed_fragmented_db(db_file, docs=300)
    monkeypatch.setenv("SQLITE_PAGE_SIZE", "16384")

    code, payload = _run_cli(capsys, "--db", str(db_file), "--dry-run")
    assert code == EXIT_OK and payload["status"] == "ok" and payload["action"] == "dry_run"
    assert _page_size(db_file) == 4096

    code, payload = _run_cli(capsys, "--db", str(db_file))
    assert code == EXIT_OK and payload["action"] == "compacted"
    assert payload["before"]["page_size"] == 4096 and payload["after"]["page_size"] == 16384
    assert payload["saved_bytes"] == payload["before"]["file_bytes"] - payload["after"]["file_bytes"] > 0
    assert payload["counts"]["content_embeddings"] == 270 and payload["verified"] is True

    code, payload = _run_cli(capsys, "--db", str(db_file))
    assert code == EXIT_OK and payload["action"] == "skipped"

    code, payload = _run_cli(capsys, "--db", str(db_file), "--force", "--no-fts-optimize")
    assert code == EXIT_OK and payload["action"] == "compacted" and payload["fts_optimized"] is False

    code, payload = _run_cli(capsys, "--db", str(db_file), "--page-size", "8192")
    assert code == EXIT_OK and payload["after"]["page_size"] == 8192

    code, payload = _run_cli(capsys, "--db", str(tmp_path / "missing.db"))
    assert code == EXIT_ERROR and payload["status"] == "error" and payload["error"] == "FileNotFoundError"

    holder = sqlite3.connect(db_file)
    try:
        holder.execute("SELECT 1 FROM contents LIMIT 1").fetchall()
        monkeypatch.setenv("SQLITE_BUSY_TIMEOUT_MS", "200")
        code, payload = _run_cli(capsys, "--db", str(db_file), "--force")
    finally:
        holder.close()
    assert code == EXIT_BUSY and payload["error"] == "database_busy"
    assert _page_size(db_file) == 8192

    monkeypatch.setenv("SQLITE_PAGE_SIZE", "12345")
    code, payload = _run_cli(capsys, "--db", str(db_file))
    assert code == EXIT_USAGE and payload["error"] == "invalid_settings" and "SQLITE_PAGE_SIZE" in payload["message"]

    monkeypatch.setenv("SQLITE_PAGE_SIZE", "16384")
    with pytest.raises(SystemExit) as exc_info:
        optimize_cli.main(["--db", str(db_file), "--page-size", "1024"])
    assert exc_info.value.code == EXIT_USAGE
