"""SQLite connection management, WAL tuning, and schema initialization."""

from __future__ import annotations

import re
import logging
import sqlite3
from typing import Iterator
from pathlib import Path
from contextlib import contextmanager

from app.config import (
    SYNC_FTS_MAINTENANCE_MODES,
    DEFAULT_SYNC_FTS_MERGE_PAGES,
    DEFAULT_SYNC_FTS_MAINTENANCE_MODE,
    Settings,
    get_settings,
)

logger = logging.getLogger(__name__)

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
        # as_uri() percent-encodes the path: a raw "%20", "#" or "?" in it would otherwise be decoded or cut
        # by SQLite's URI parser and open (or create) a different file.
        uri = Path(target).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec, check_same_thread=False)
    else:
        conn = sqlite3.connect(target, timeout=timeout_sec, check_same_thread=False)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {int(cfg.sqlite_busy_timeout_ms)}")
    conn.execute(f"PRAGMA cache_size = -{int(cfg.sqlite_cache_size_kb)}")
    conn.execute(f"PRAGMA mmap_size = {int(cfg.sqlite_mmap_size_bytes)}")

    if not is_memory and not read_only:
        # Must precede journal_mode = WAL: on a brand-new (0-page) file the first page written fixes the
        # page size, and once the file is in WAL mode PRAGMA page_size is ignored even by VACUUM. On an
        # existing database this only sets the connection's pending size (no I/O, no file change), so
        # init_db() stays write-free and existing files keep their page size until compact_database().
        conn.execute(f"PRAGMA page_size = {int(cfg.sqlite_page_size)}")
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
        _reconcile_triggers(conn, schema_sql)

    return None if is_memory else Path(target)


_TRIGGER_DDL_RE = re.compile(
    r"CREATE\s+TRIGGER\s+IF\s+NOT\s+EXISTS\s+(\w+)\b.*?\bEND\s*;",
    re.IGNORECASE | re.DOTALL,
)


def _schema_trigger_ddl(schema_sql: str) -> dict[str, str]:
    """Extract {trigger_name: CREATE TRIGGER statement} from schema.sql (single source of truth)."""
    return {m.group(1): m.group(0) for m in _TRIGGER_DDL_RE.finditer(schema_sql)}


def _normalize_trigger_sql(sql: str) -> str:
    """Normalize trigger DDL the way sqlite_master stores it: no IF NOT EXISTS, no ';', single spaces."""
    text = re.sub(r"^\s*CREATE\s+TRIGGER\s+IF\s+NOT\s+EXISTS\s+", "CREATE TRIGGER ", sql, flags=re.IGNORECASE)
    text = text.strip().rstrip(";").strip()
    return " ".join(text.split())


def _stale_triggers(conn: sqlite3.Connection, expected: dict[str, str]) -> list[str]:
    stored = {
        row[0]: row[1]
        for row in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'trigger'").fetchall()
    }
    return [
        name
        for name, ddl in expected.items()
        if name in stored and _normalize_trigger_sql(stored[name] or "") != _normalize_trigger_sql(ddl)
    ]


def _reconcile_triggers(conn: sqlite3.Connection, schema_sql: str) -> list[str]:
    """Replace outdated triggers in existing databases with the schema.sql definitions.

    CREATE TRIGGER IF NOT EXISTS never replaces an existing trigger, so databases created before a
    trigger change (e.g. the pre-I2-4 column-agnostic trg_contents_au) would keep the old behavior.
    This is read-only when every trigger already matches, so repeated init_db() calls do not touch
    the database file. Returns the names of replaced triggers.
    """
    expected = _schema_trigger_ddl(schema_sql)
    if not expected or not _stale_triggers(conn, expected):
        return []

    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Re-check under the write lock: a concurrent init_db() may have already upgraded them.
        stale = _stale_triggers(conn, expected)
        for name in stale:
            conn.execute(f'DROP TRIGGER IF EXISTS "{name}"')
            conn.execute(expected[name])
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    if stale:
        logger.info("Upgraded outdated SQLite triggers to schema.sql definitions: %s", ", ".join(stale))
    return stale


def optimize_fts(conn: sqlite3.Connection) -> None:
    """Merge fragmented FTS5 b-tree segments on both trigram and unicode61 indexes."""
    conn.execute("INSERT INTO contents_fts(contents_fts) VALUES ('optimize')")
    conn.execute("INSERT INTO contents_fts_word(contents_fts_word) VALUES ('optimize')")


def merge_fts(conn: sqlite3.Connection, *, pages: int = DEFAULT_SYNC_FTS_MERGE_PAGES) -> None:
    """Perform bounded incremental FTS5 segment merges on both trigram and unicode61 indexes.

    Only positive ``pages`` values are accepted: SQLite FTS5 treats a negative ``merge`` argument as a
    request to start a brand-new cross-level merge on every call, which causes segment and page bloat.
    A positive value advances any in-progress merge or level at/above ``automerge`` by at most ``pages``
    leaf pages (~4 KiB each) without rewriting the large bottom-level segment.
    """
    if isinstance(pages, bool) or not isinstance(pages, int) or pages <= 0:
        raise ValueError(f"merge_fts pages must be a positive integer, got {pages!r}")
    conn.execute("INSERT INTO contents_fts(contents_fts, rank) VALUES ('merge', ?)", (pages,))
    conn.execute("INSERT INTO contents_fts_word(contents_fts_word, rank) VALUES ('merge', ?)", (pages,))


def maintain_fts_for_sync(
    conn: sqlite3.Connection,
    *,
    mode: str = DEFAULT_SYNC_FTS_MAINTENANCE_MODE,
    merge_pages: int = DEFAULT_SYNC_FTS_MERGE_PAGES,
) -> str:
    """Run the configured post-sync FTS5 maintenance step and return the action executed."""
    if mode == "merge":
        merge_fts(conn, pages=merge_pages)
        return "merge"
    if mode == "optimize":
        optimize_fts(conn)
        return "optimize"
    if mode == "none":
        return "none"
    raise ValueError(
        f"Unsupported FTS maintenance mode '{mode}'. Expected one of {list(SYNC_FTS_MAINTENANCE_MODES)}."
    )


def checkpoint_truncate(conn: sqlite3.Connection) -> tuple[int, int, int]:
    """Flush WAL frames into the main database file and truncate the WAL file."""
    if conn.in_transaction:
        conn.commit()
    row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if row is None:
        return (0, 0, 0)
    return (int(row[0]), int(row[1]), int(row[2]))


def vacuum_into(conn: sqlite3.Connection, dest_path: Path | str, *, page_size: int | None = None) -> Path:
    """Write a compact, defragmented standalone copy of conn's main database to dest_path.

    VACUUM INTO only holds a read transaction on the source (WAL writers keep going) and, unlike an
    in-place VACUUM, honours a pending PRAGMA page_size even when the source is in WAL mode (verified on
    SQLite 3.45). The output file uses the rollback (DELETE) journal header; get_connection() switches it
    to WAL on first use. dest_path must not exist yet (an empty placeholder file is replaced).
    """
    dest = Path(dest_path)
    if dest.exists():
        if dest.stat().st_size != 0:
            raise FileExistsError(f"VACUUM INTO target already exists and is not empty: {dest}")
        dest.unlink()
    if conn.in_transaction:
        conn.commit()
    if page_size is not None:
        conn.execute(f"PRAGMA page_size = {int(page_size)}")
    conn.execute("VACUUM INTO ?", (str(dest),))
    return dest


def database_page_size(conn: sqlite3.Connection) -> int:
    """Actual page size of conn's main database file."""
    return int(conn.execute("PRAGMA page_size").fetchone()[0])
