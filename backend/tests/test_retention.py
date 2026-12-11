"""I5-6 retention roll: settings, floor, schema, plan, execute, failure injection, snapshot upload guard.

Test ids T1 ~ T14 and invariants R1 ~ R13 refer to doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md §7.1 / §5.1.
No real GCS or Gemini call: GCS is tests/fake_gcs.py, embeddings are arbitrary bytes.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import pytest

from app.config import DEFAULT_RETENTION_MONTHS, get_settings
from app.db import retention
from app.db.archive import month_digest
from app.db.connection import get_connection, init_db
from tests.test_archive import export_file, make_db

# ---------------------------------------------------------------------------------------------
# T2 settings
# ---------------------------------------------------------------------------------------------


def test_t2_retention_settings_defaults_and_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETENTION_ENABLED", raising=False)
    monkeypatch.delenv("RETENTION_MONTHS", raising=False)
    cfg = get_settings()
    assert (cfg.retention_enabled, cfg.retention_months) == (True, 12) and DEFAULT_RETENTION_MONTHS == 12
    for value, expected in (("6", 6), ("120", 120), (" 18 ", 18), ("", 12)):
        monkeypatch.setenv("RETENTION_MONTHS", value)
        assert get_settings().retention_months == expected
    for bad in ("5", "121", "abc", "0", "-12"):
        monkeypatch.setenv("RETENTION_MONTHS", bad)
        with pytest.raises(ValueError):
            get_settings()
    monkeypatch.delenv("RETENTION_MONTHS")
    for value, expected in (("false", False), ("0", False), ("true", True), ("", True)):
        monkeypatch.setenv("RETENTION_ENABLED", value)
        assert get_settings().retention_enabled is expected
    monkeypatch.setenv("RETENTION_ENABLED", "maybe")
    with pytest.raises(ValueError):
        get_settings()


# ---------------------------------------------------------------------------------------------
# T1 compute_floor
# ---------------------------------------------------------------------------------------------


def test_t1_compute_floor() -> None:
    f = retention.compute_floor
    assert f(dt.date(2026, 12, 11), 12) == "2025-12-01"
    assert f(dt.date(2026, 12, 12), 12) == "2025-12-01"
    assert f(dt.date(2026, 12, 31), 12) == "2025-12-01"
    assert f(dt.date(2027, 1, 1), 12) == "2026-01-01"
    assert f(dt.date(2026, 1, 31), 6) == "2025-07-01"
    assert f(dt.date(2026, 7, 1), 6) == "2026-01-01"
    assert f(dt.date(2026, 12, 11), 120) == "2016-12-01"
    # UTC 2026-12-31T23:30Z is already 2027-01-01 in KST: the UTC date keeps the later (safer) floor.
    utc = dt.datetime(2026, 12, 31, 23, 30, tzinfo=dt.timezone.utc)
    assert f(utc.date(), 12) == "2025-12-01"
    assert f(utc.astimezone(dt.timezone(dt.timedelta(hours=9))).date(), 12) == "2026-01-01"
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            f(dt.date(2026, 12, 11), bad)  # type: ignore[arg-type]


def test_t1_parse_floor() -> None:
    assert retention.parse_floor("2025-12-01") == "2025-12-01"
    assert retention.floor_month("2026-01-01") == "2026-01"
    for bad in ("2025-12-02", "2025-13-01", "2025-12", "", "2025-00-01", "x2025-12-01"):
        with pytest.raises(retention.RetentionFloorError):
            retention.parse_floor(bad)
    assert issubclass(retention.RetentionFloorError, ValueError)
    assert not issubclass(retention.RetentionError, ValueError)


# ---------------------------------------------------------------------------------------------
# T3 read_floor · T4 schema
# ---------------------------------------------------------------------------------------------


def _bare_db(path: Path) -> None:
    """A DB with the pre-I5-6 tables only (no retention_state)."""
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE contents (id INTEGER PRIMARY KEY, published_date TEXT)")
        conn.commit()
    finally:
        conn.close()


def test_t3_read_floor(tmp_path: Path) -> None:
    bare = tmp_path / "bare.db"
    _bare_db(bare)
    conn = sqlite3.connect(bare)
    try:
        assert retention.read_state(conn) is None and retention.read_floor(conn) is None
    finally:
        conn.close()

    db = tmp_path / "app.db"
    cfg = make_db(db, [])
    conn = get_connection(db, settings=cfg)
    try:
        assert retention.read_floor(conn) is None  # table, no row
        conn.execute(
            "INSERT INTO retention_state (id, floor_date, retention_months, updated_at) VALUES (1, '2025-12-01', 12, 'u')"
        )
        conn.commit()
        assert retention.read_floor(conn) == "2025-12-01"
        assert retention.read_floor(conn, enabled=False) is None
        state = retention.read_state(conn)
        assert state is not None and (state.retention_months, state.last_roll_at, state.last_roll_summary) == (
            12,
            None,
            "{}",
        )
        assert retention.state_summary(state) == {
            "floor_date": "2025-12-01",
            "retention_months": 12,
            "last_roll_at": None,
        }
        assert retention.state_summary(None) is None
    finally:
        conn.close()


def _data_version(db: Path) -> int:
    conn = sqlite3.connect(db)
    try:
        return int(conn.execute("PRAGMA data_version").fetchone()[0])
    finally:
        conn.close()


def test_t4_init_db_creates_tables_once_and_checks(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    cfg = make_db(db, [])
    conn = get_connection(db, settings=cfg)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"retention_state", "archive_manifest", "local_db_marks"} <= tables
        watcher = sqlite3.connect(db)
        before = watcher.execute("PRAGMA data_version").fetchone()[0]
        init_db(db, settings=cfg)  # second call: nothing to create, no write
        assert watcher.execute("PRAGMA data_version").fetchone()[0] == before
        watcher.close()
        for sql in (
            "INSERT INTO retention_state (id, floor_date, retention_months, updated_at) VALUES (1, '2025-12-02', 12, 'u')",
            "INSERT INTO retention_state (id, floor_date, retention_months, updated_at) VALUES (2, '2025-12-01', 12, 'u')",
            "INSERT INTO retention_state (id, floor_date, retention_months, updated_at) VALUES (1, '2025-12-01', 0, 'u')",
            "INSERT INTO local_db_marks (kind, created_at) VALUES ('other', 'c')",
            "INSERT INTO archive_manifest (object_name, month, source_generation, selection, contents_count, "
            "embeddings_count, chunks_count, content_sha256, origin, recorded_at) "
            "VALUES ('x', '2025-11', 1, 'all', 0, 0, 0, 'h', 'listed', 'r')",
        ):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql)
        conn.rollback()
    finally:
        conn.close()


def test_t4_mark_local_db_creates_the_table_on_an_old_db(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    _bare_db(db)
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        retention.mark_local_db(conn, retention.MARK_ARCHIVE_RESTORE, "detail")
        retention.mark_local_db(conn, retention.MARK_ARCHIVE_RESTORE, "again")
        rows = conn.execute("SELECT kind, detail FROM local_db_marks").fetchall()
        assert rows == [("archive_restore", "again")]
        with pytest.raises(ValueError):
            retention.mark_local_db(conn, "other")
    finally:
        conn.close()


def test_month_digest_equals_export_manifest(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    cfg = make_db(db)
    manifest = export_file(db, "2026-09", tmp_path / "m.sqlite")
    subset = export_file(db, "2026-09", tmp_path / "s.sqlite", content_ids=[2, 3])
    conn = get_connection(db, settings=cfg, read_only=True)
    try:
        sha, counts, ids = month_digest(conn, "2026-09")
        assert sha == manifest.content_sha256 and ids == [2, 3, 4, 6]
        assert counts == {"contents": 4, "content_embeddings": 4, "content_chunks": 5}
        sub_sha, sub_counts, sub_ids = month_digest(conn, "2026-09", [3, 2, 99])
        assert (sub_sha, sub_ids) == (subset.content_sha256, [2, 3]) and sub_counts["contents"] == 2
        assert month_digest(conn, "2026-09", [2, 3, 4, 6])[0] == sha  # same rows -> same hash, whatever selection
        assert month_digest(conn, "2024-01")[2] == [] and not conn.in_transaction
    finally:
        conn.close()
