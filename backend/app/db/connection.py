"""SQLite connection management, WAL tuning, and schema initialization."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from app.config import Settings, get_settings

SCHEMA_PATH = Path(__file__).resolve().with_name("schema.sql")


def _resolve_db_path(db_path: Path | str | None, settings: Settings) -> tuple[str, bool]:
    """Return (sqlite target string, is_memory)."""
    if db_path is None:
        return str(settings.db_path), False
    raw = str(db_path)
    if raw == ":memory:":
        return raw, True
    return str(Path(raw).expanduser()), False


def get_connection(
    db_path: Path | str | None = None,
    *,
    settings: Settings | None = None,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL, busy_timeout, and memory cache pragmas."""
    cfg = settings or get_settings()
    target, is_memory = _resolve_db_path(db_path, cfg)

    if not is_memory and not read_only:
        Path(target).parent.mkdir(parents=True, exist_ok=True)

    timeout_sec = max(cfg.sqlite_busy_timeout_ms / 1000.0, 1.0)
    if read_only and not is_memory:
        uri = f"file:{target}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec, check_same_thread=False)
    else:
        conn = sqlite3.connect(target, timeout=timeout_sec, check_same_thread=False)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {int(cfg.sqlite_busy_timeout_ms)}")
    conn.execute(f"PRAGMA cache_size = -{int(cfg.sqlite_cache_size_kb)}")
    conn.execute(f"PRAGMA mmap_size = {int(cfg.sqlite_mmap_size_bytes)}")

    if not is_memory and not read_only:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")

    return conn


@contextmanager
def db_session(
    db_path: Path | str | None = None,
    *,
    settings: Settings | None = None,
    commit: bool = False,
    read_only: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a configured SQLite connection with safe commit/rollback/close."""
    conn = get_connection(db_path, settings=settings, read_only=read_only)
    try:
        yield conn
        if commit and not read_only:
            conn.commit()
    except Exception:
        if not read_only:
            conn.rollback()
        raise
    finally:
        conn.close()


def init_db(
    db_path: Path | str | None = None,
    *,
    settings: Settings | None = None,
) -> Path | None:
    """Create tables, dual FTS5 virtual tables, triggers, and indexes idempotently."""
    cfg = settings or get_settings()
    target, is_memory = _resolve_db_path(db_path, cfg)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    with db_session(target, settings=cfg, commit=True) as conn:
        conn.executescript(schema_sql)

    return None if is_memory else Path(target)


def optimize_fts(conn: sqlite3.Connection) -> None:
    """Merge fragmented FTS5 b-tree segments on both trigram and unicode61 indexes."""
    conn.execute("INSERT INTO contents_fts(contents_fts) VALUES ('optimize')")
    conn.execute("INSERT INTO contents_fts_word(contents_fts_word) VALUES ('optimize')")


def checkpoint_truncate(conn: sqlite3.Connection) -> tuple[int, int, int]:
    """Flush WAL frames into the main database file and truncate the WAL file."""
    if conn.in_transaction:
        conn.commit()
    row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if row is None:
        return (0, 0, 0)
    return (int(row[0]), int(row[1]), int(row[2]))
