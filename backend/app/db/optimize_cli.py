"""SQLite page_size migration and defragmentation for an existing database (I2-2).

``compact_database()`` rebuilds a database (default: data/news_search.db) with the configured
``SQLITE_PAGE_SIZE`` and removes the B-tree slack that 4 KiB pages leave behind for ~1.66 KB
content_embeddings rows, without changing the schema.

Procedure (staging build + journal-protected in-place copy):

1. Analyze the live DB (page_size, freelist, content_embeddings leaf fill via ``dbstat``) and skip
   when it is already at the target page size and dense (``force=False``).
2. ``VACUUM INTO`` a staging file next to the DB with the target page size. This only holds a read
   transaction on the source and works while it is in WAL mode (an in-place VACUUM in WAL mode
   silently keeps the old page size). Optionally merge both FTS5 indexes and VACUUM the staging file
   again (it is in rollback mode, so the page size sticks).
3. Verify the staging file before touching the original: quick_check, both FTS5 integrity-checks,
   row counts / max ids / embedding bytes, schema objects (tables, indexes, triggers) and page size.
4. Swap: checkpoint the WAL, switch the original to journal_mode=DELETE (SQLite refuses while any
   other connection has the DB open, so a running API server or sync aborts the run here), confirm
   no other connection committed since step 2 (``PRAGMA data_version``), then copy the verified
   staging image over the original with the SQLite backup API. The copy runs inside one rollback-
   journal transaction on the same inode: a crash or error rolls back to the untouched original,
   other processes never see a torn file or an orphaned inode, and no ``-wal``/``-shm`` sidecar can
   be paired with the wrong main file (unlike an ``os.replace()`` swap).
5. Restore journal_mode=WAL (always, also on failure), re-verify the original, and refresh the
   ``<DB>.snapshot.json`` size/mtime fingerprint only when it matched the pre-compaction file, so the
   I5-1 ``generation`` lineage is preserved and pull_prod_db.sh still sees an unmodified pull.

Usage::

    scripts/optimize_db.sh [--db PATH] [--page-size N] [--dry-run] [--force] [--no-fts-optimize]

Stop the API server / sync jobs first; the command exits with code 3 if the DB is in use.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sqlite3
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from app.config import SQLITE_PAGE_SIZES, Settings, get_settings
from app.db.connection import database_page_size, optimize_fts, vacuum_into

logger = logging.getLogger(__name__)

# Defaults for the "already optimized" decision (force=False).
DEFAULT_MIN_EMBEDDING_FILL = 0.70  # content_embeddings leaf payload / page bytes (fragmented 4 KiB DB: ~0.40)
DEFAULT_MAX_FREELIST_RATIO = 0.02  # free pages / total pages

_COUNTED_TABLES = ("contents", "content_embeddings", "content_chunks", "synced_files", "sync_history")
_FTS_TABLES = ("contents_fts", "contents_fts_word")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_BUSY = 3


class CompactionError(RuntimeError):
    """Compaction aborted; the original database is unchanged unless stated otherwise."""


class DatabaseBusyError(CompactionError):
    """Another connection has the database open or committed while the staging copy was built."""


@dataclass(frozen=True)
class DatabaseLayout:
    """Physical layout metrics of a SQLite database file."""

    page_size: int
    page_count: int
    freelist_count: int
    file_bytes: int
    wal_bytes: int
    journal_mode: str
    # dbstat-derived metrics for content_embeddings (None when the dbstat virtual table is unavailable).
    embeddings_bytes: int | None = None
    embeddings_leaf_fill: float | None = None

    @property
    def freelist_ratio(self) -> float:
        return self.freelist_count / self.page_count if self.page_count else 0.0


@dataclass(frozen=True)
class DatabaseFingerprint:
    """Logical content summary that must be identical before and after compaction."""

    counts: dict[str, int]
    max_content_id: int
    embedding_bytes: int
    schema: tuple[tuple[str, str, str], ...]  # (type, name, normalized sql) of tables/indexes/triggers


@dataclass
class CompactionReport:
    """Outcome of compact_database(); serialized by the CLI as JSON."""

    db_path: str
    action: str  # "compacted" | "skipped" | "dry_run"
    reason: str
    target_page_size: int
    before: DatabaseLayout
    after: DatabaseLayout | None = None
    counts: dict[str, int] = field(default_factory=dict)
    fts_optimized: bool = False
    verified: bool = False
    marker_updated: bool = False
    marker_generation: int | None = None
    elapsed_sec: float = 0.0

    @property
    def saved_bytes(self) -> int:
        return 0 if self.after is None else self.before.file_bytes - self.after.file_bytes

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["saved_bytes"] = self.saved_bytes
        data["before"]["freelist_ratio"] = round(self.before.freelist_ratio, 4)
        if self.after is not None:
            data["after"]["freelist_ratio"] = round(self.after.freelist_ratio, 4)
        return data


# --------------------------------------------------------------------------------------------------
# Inspection helpers
# --------------------------------------------------------------------------------------------------


def _connect(path: Path, settings: Settings) -> sqlite3.Connection:
    """Plain autocommit connection (no WAL/page_size side effects from get_connection())."""
    timeout = max(settings.sqlite_busy_timeout_ms / 1000.0, 1.0)
    conn = sqlite3.connect(str(path), timeout=timeout, isolation_level=None, check_same_thread=False)
    conn.execute(f"PRAGMA busy_timeout = {int(settings.sqlite_busy_timeout_ms)}")
    return conn


def _has_dbstat(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT 1 FROM dbstat LIMIT 1").fetchall()
    except sqlite3.DatabaseError:
        return False
    return True


def inspect_layout(conn: sqlite3.Connection, db_path: Path) -> DatabaseLayout:
    """Collect page/freelist/file metrics (+ content_embeddings fill when dbstat is compiled in)."""
    wal = Path(f"{db_path}-wal")
    embeddings_bytes: int | None = None
    leaf_fill: float | None = None
    if _has_dbstat(conn):
        total = conn.execute("SELECT COALESCE(SUM(pgsize), 0) FROM dbstat WHERE name = 'content_embeddings'").fetchone()
        leaf = conn.execute(
            "SELECT COALESCE(SUM(pgsize), 0), COALESCE(SUM(payload), 0) FROM dbstat "
            "WHERE name = 'content_embeddings' AND pagetype = 'leaf'"
        ).fetchone()
        embeddings_bytes = int(total[0])
        leaf_fill = round(int(leaf[1]) / int(leaf[0]), 4) if leaf[0] else None
    return DatabaseLayout(
        page_size=database_page_size(conn),
        page_count=int(conn.execute("PRAGMA page_count").fetchone()[0]),
        freelist_count=int(conn.execute("PRAGMA freelist_count").fetchone()[0]),
        file_bytes=db_path.stat().st_size,
        wal_bytes=wal.stat().st_size if wal.exists() else 0,
        journal_mode=str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower(),
        embeddings_bytes=embeddings_bytes,
        embeddings_leaf_fill=leaf_fill,
    )


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() is not None


def database_fingerprint(conn: sqlite3.Connection) -> DatabaseFingerprint:
    counts = {
        table: int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        for table in _COUNTED_TABLES
        if _table_exists(conn, table)
    }
    max_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM contents").fetchone()[0] if "contents" in counts else 0
    emb_bytes = (
        conn.execute("SELECT COALESCE(SUM(LENGTH(embedding)), 0) FROM content_embeddings").fetchone()[0]
        if "content_embeddings" in counts
        else 0
    )
    schema = tuple(
        (str(row[0]), str(row[1]), " ".join(str(row[2] or "").split()))
        for row in conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE type IN ('table', 'index', 'trigger', 'view') "
            "ORDER BY type, name"
        )
    )
    return DatabaseFingerprint(counts=counts, max_content_id=int(max_id), embedding_bytes=int(emb_bytes), schema=schema)


def _data_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA data_version").fetchone()[0])


def _check_integrity(conn: sqlite3.Connection, label: str) -> None:
    result = conn.execute("PRAGMA quick_check").fetchone()[0]
    if result != "ok":
        raise CompactionError(f"{label}: PRAGMA quick_check failed: {result}")
    for table in _FTS_TABLES:
        if not _table_exists(conn, table):
            continue
        try:
            # rank=1 also cross-checks the external-content table (contents) against the index.
            conn.execute(f"INSERT INTO {table}({table}, rank) VALUES ('integrity-check', 1)")
        except sqlite3.DatabaseError as exc:
            raise CompactionError(f"{label}: FTS5 integrity-check failed on {table}: {exc}") from exc


def _verify(conn: sqlite3.Connection, *, label: str, expected: DatabaseFingerprint, page_size: int) -> None:
    actual_page_size = database_page_size(conn)
    if actual_page_size != page_size:
        raise CompactionError(f"{label}: page_size is {actual_page_size}, expected {page_size}")
    _check_integrity(conn, label)
    actual = database_fingerprint(conn)
    if actual != expected:
        raise CompactionError(f"{label}: content fingerprint mismatch (before={expected}, after={actual})")


def needs_compaction(
    layout: DatabaseLayout,
    target_page_size: int,
    *,
    min_embedding_fill: float = DEFAULT_MIN_EMBEDDING_FILL,
    max_freelist_ratio: float = DEFAULT_MAX_FREELIST_RATIO,
) -> tuple[bool, str]:
    """Return (should_compact, human readable reason)."""
    if layout.page_size != target_page_size:
        return True, f"page_size {layout.page_size} != target {target_page_size}"
    if layout.freelist_ratio > max_freelist_ratio:
        return True, f"freelist {layout.freelist_ratio:.1%} > {max_freelist_ratio:.1%}"
    if layout.embeddings_leaf_fill is not None and layout.embeddings_leaf_fill < min_embedding_fill:
        return True, f"content_embeddings leaf fill {layout.embeddings_leaf_fill:.1%} < {min_embedding_fill:.0%}"
    fill = "n/a" if layout.embeddings_leaf_fill is None else f"{layout.embeddings_leaf_fill:.1%}"
    return False, (
        f"already optimized: page_size={layout.page_size}, freelist={layout.freelist_ratio:.1%}, "
        f"content_embeddings leaf fill={fill}"
    )


# --------------------------------------------------------------------------------------------------
# Snapshot marker (I5-1) handling
# --------------------------------------------------------------------------------------------------


def _marker_path(db_path: Path) -> Path:
    # Same naming as app.db.snapshot.snapshot_marker_path / pull_snapshot_cli.marker_path.
    return db_path.with_name(db_path.name + ".snapshot.json")


def _refresh_marker_fingerprint(
    db_path: Path, *, before_size: int, before_mtime_ns: int, wal_was_empty: bool
) -> tuple[bool, int | None]:
    """Keep the marker's generation lineage; refresh db_size/db_mtime_ns only if they described the
    pre-compaction file (i.e. the DB was an unmodified snapshot pull). Returns (updated, generation)."""
    marker = _marker_path(db_path)
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, None
    if not isinstance(data, dict):
        return False, None
    generation = data.get("generation") if isinstance(data.get("generation"), int) else None
    if not (
        wal_was_empty and data.get("db_size") == before_size and data.get("db_mtime_ns") == before_mtime_ns
    ):
        return False, generation

    st = db_path.stat()
    data["db_size"] = st.st_size
    data["db_mtime_ns"] = st.st_mtime_ns
    data["compacted_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    fd, tmp_name = tempfile.mkstemp(dir=marker.parent, prefix=".snapshot_marker_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp_name, marker)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return True, generation


def _remove_quietly(path: Path) -> None:
    for candidate in (path, Path(f"{path}-journal"), Path(f"{path}-wal"), Path(f"{path}-shm")):
        try:
            candidate.unlink()
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------------------------------
# compact_database
# --------------------------------------------------------------------------------------------------


def compact_database(
    db_path: Path | str | None = None,
    *,
    target_page_size: int | None = None,
    run_fts_optimize: bool = True,
    force: bool = False,
    dry_run: bool = False,
    settings: Settings | None = None,
    min_embedding_fill: float = DEFAULT_MIN_EMBEDDING_FILL,
    max_freelist_ratio: float = DEFAULT_MAX_FREELIST_RATIO,
) -> CompactionReport:
    """Rebuild db_path with target_page_size (default SQLITE_PAGE_SIZE) and no fragmentation slack.

    Schema and data are preserved exactly; see the module docstring for the safety procedure.
    Raises DatabaseBusyError when other connections use the DB, CompactionError when verification
    fails (the original is left untouched in both cases), FileNotFoundError for a missing DB.
    """
    cfg = settings or get_settings()
    path = Path(db_path if db_path is not None else cfg.db_path).expanduser()
    target = int(target_page_size if target_page_size is not None else cfg.sqlite_page_size)
    if target not in SQLITE_PAGE_SIZES:
        raise ValueError(f"Unsupported target page size {target}. Expected one of {list(SQLITE_PAGE_SIZES)}.")
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database does not exist at {path}")

    started = time.perf_counter()
    st = path.stat()
    wal = Path(f"{path}-wal")
    wal_was_empty = not wal.exists() or wal.stat().st_size == 0

    guard = _connect(path, cfg)
    staging: Path | None = None
    try:
        before = inspect_layout(guard, path)
        should, reason = needs_compaction(
            before, target, min_embedding_fill=min_embedding_fill, max_freelist_ratio=max_freelist_ratio
        )
        if force and not should:
            should, reason = True, f"forced ({reason})"
        if not should or dry_run:
            return CompactionReport(
                db_path=str(path),
                action="dry_run" if dry_run else "skipped",
                reason=reason,
                target_page_size=target,
                before=before,
                counts=database_fingerprint(guard).counts,
                elapsed_sec=round(time.perf_counter() - started, 3),
            )

        # 1) Build the staging image from one consistent read snapshot of the live DB.
        version_before = _data_version(guard)
        expected = database_fingerprint(guard)
        fd, staging_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.compact_", suffix=".db")
        os.close(fd)
        staging = Path(staging_name)
        logger.info("Building %d-byte page staging copy of %s at %s", target, path, staging)
        vacuum_into(guard, staging, page_size=target)
        if _data_version(guard) != version_before:
            raise DatabaseBusyError(f"{path} was modified by another connection while the staging copy was built.")

        # 2) Optional FTS5 segment merge + verification on the staging file (original still untouched).
        stage_conn = _connect(staging, cfg)
        try:
            if run_fts_optimize:
                stage_conn.execute("BEGIN")
                optimize_fts(stage_conn)
                stage_conn.execute("COMMIT")
                # Staging is in rollback-journal mode, so this VACUUM keeps the target page size and
                # drops the pages freed by the merge.
                stage_conn.execute(f"PRAGMA page_size = {target}")
                stage_conn.execute("VACUUM")
            _verify(stage_conn, label="staging", expected=expected, page_size=target)
        finally:
            stage_conn.close()

        # 3) Swap under exclusive access.
        row = guard.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if row is not None and int(row[0]) != 0:
            raise DatabaseBusyError(f"{path} is in use (WAL checkpoint blocked); stop the API server/sync first.")
        try:
            mode = str(guard.execute("PRAGMA journal_mode = DELETE").fetchone()[0]).lower()
        except sqlite3.OperationalError as exc:
            raise DatabaseBusyError(f"{path} is open by another connection ({exc}); stop the API server/sync first.") from exc
        try:
            if mode != "delete":
                raise DatabaseBusyError(f"{path} could not leave WAL mode (journal_mode={mode}); it is in use.")
            if _data_version(guard) != version_before:
                raise DatabaseBusyError(f"{path} was modified by another connection before the swap.")
            logger.info("Copying verified staging image over %s (rollback-journal protected)", path)
            src = _connect(staging, cfg)
            try:
                src.backup(guard)
            finally:
                src.close()
        finally:
            # Always return the live DB to WAL (also when the copy failed and SQLite rolled it back).
            # Never let this mask the original error; get_connection() re-enables WAL on next open anyway.
            try:
                restored = str(guard.execute("PRAGMA journal_mode = WAL").fetchone()[0]).lower()
            except sqlite3.Error as exc:  # pragma: no cover - only if another process holds a lock
                restored = f"error: {exc}"
            if restored != "wal":  # pragma: no cover
                logger.warning("Could not restore WAL mode on %s (journal_mode=%s)", path, restored)
        guard.close()

        # 4) Re-verify the swapped original with a fresh connection.
        check = _connect(path, cfg)
        try:
            _verify(check, label="compacted", expected=expected, page_size=target)
            after = inspect_layout(check, path)
        finally:
            check.close()

        marker_updated, generation = _refresh_marker_fingerprint(
            path, before_size=st.st_size, before_mtime_ns=st.st_mtime_ns, wal_was_empty=wal_was_empty
        )
        report = CompactionReport(
            db_path=str(path),
            action="compacted",
            reason=reason,
            target_page_size=target,
            before=before,
            after=after,
            counts=expected.counts,
            fts_optimized=run_fts_optimize,
            verified=True,
            marker_updated=marker_updated,
            marker_generation=generation,
            elapsed_sec=round(time.perf_counter() - started, 3),
        )
        logger.info(
            "Compacted %s: %d -> %d bytes (page_size %d -> %d) in %.1fs",
            path,
            before.file_bytes,
            after.file_bytes,
            before.page_size,
            after.page_size,
            report.elapsed_sec,
        )
        return report
    finally:
        try:
            guard.close()
        except sqlite3.Error:  # pragma: no cover
            pass
        if staging is not None:
            _remove_quietly(staging)


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/optimize_db.sh",
        description=(
            "SQLite DB를 목표 page_size로 재작성해 content_embeddings 페이지 단편화를 해소합니다 (스키마 불변). "
            "API 서버/동기화를 먼저 중지하세요."
        ),
    )
    parser.add_argument("--db", type=Path, default=None, help="대상 DB 경로 (기본: DB_PATH / data/news_search.db)")
    parser.add_argument(
        "--page-size",
        type=int,
        choices=SQLITE_PAGE_SIZES,
        default=None,
        help="목표 page_size (기본: SQLITE_PAGE_SIZE 설정값)",
    )
    parser.add_argument("--dry-run", action="store_true", help="분석만 하고 재작성 여부를 보고")
    parser.add_argument("--force", action="store_true", help="이미 최적화된 DB도 다시 재작성")
    parser.add_argument("--no-fts-optimize", action="store_true", help="FTS5 세그먼트 병합(optimize) 생략")
    parser.add_argument("-v", "--verbose", action="store_true", help="진행 로그를 stderr에 출력")
    return parser


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        settings = get_settings()
    except ValueError as exc:  # e.g. invalid SQLITE_PAGE_SIZE
        _emit({"status": "error", "error": "invalid_settings", "message": str(exc)})
        return EXIT_USAGE

    try:
        report = compact_database(
            args.db,
            target_page_size=args.page_size,
            run_fts_optimize=not args.no_fts_optimize,
            force=args.force,
            dry_run=args.dry_run,
            settings=settings,
        )
    except DatabaseBusyError as exc:
        _emit({"status": "error", "error": "database_busy", "message": str(exc)})
        return EXIT_BUSY
    except (CompactionError, FileNotFoundError, sqlite3.Error, OSError) as exc:
        _emit({"status": "error", "error": type(exc).__name__, "message": str(exc)})
        return EXIT_ERROR

    _emit({"status": "ok", **report.to_dict()})
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
