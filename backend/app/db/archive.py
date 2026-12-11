"""Monthly archive files of the search DB (I5-5): format, content hashes, export, verification.

One archive file holds every ``contents`` row whose ``published_date`` falls in one calendar month (``YYYY-MM``,
the first 7 characters), plus the ``content_embeddings`` and ``content_chunks`` rows of those documents, in a
standalone SQLite file (``page_size`` 16384, rollback journal header) compressed with zstd level 3 (frame checksum
and content size on). The tables are created from the source DB's own ``CREATE TABLE`` statements; FTS tables,
``synced_files`` and ``sync_history`` are not archived (a restore rebuilds FTS through the triggers).

A manifest table ``archive_meta`` (key TEXT PRIMARY KEY, value JSON) makes the file self-describing. File bytes are
not reproducible across SQLite versions or ``created_at`` values, so identity is the row-level ``content_sha256``
(see :func:`canonical_line`, :class:`TableDigest`, :func:`combine_content_sha256`), which is the same wherever and
whenever the same rows are archived.

This module never writes to stdout (logging only) and never deletes or rewrites GCS objects. It is called by the
manual CLI ``app.db.archive_cli`` and, later, by the I5-6 rolling job inside Cloud Run with its live connection.
See doc/plans/DEV_PLAN_I5_5_MONTHLY_ARCHIVE_EXPORT_RESTORE_20261211.md.
"""

from __future__ import annotations

import base64
import calendar
import datetime as dt
import functools
import hashlib
import json
import logging
import os
import platform
import re
import sqlite3
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import google_crc32c
import zstandard as zstd

from app.config import PROJECT_ROOT, Settings, _parse_archive_prefix
from app.db.connection import checkpoint_truncate, optimize_fts
from app.db.snapshot import (
    SnapshotDownloadError,
    _check_streamed_download,
    _DecompressingSink,
    _is_precondition_failed,
    _verify_restored_sqlite_file,
)

logger = logging.getLogger(__name__)

ARCHIVE_FORMAT = "tns-month-archive"
ARCHIVE_FORMAT_VERSION = 1
ARCHIVE_TABLES = ("contents", "content_embeddings", "content_chunks")
ARCHIVE_ORDER_BY = {
    "contents": ("id",),
    "content_embeddings": ("content_id",),
    "content_chunks": ("content_id", "chunk_index"),
}
ARCHIVE_META_TABLE = "archive_meta"
ARCHIVE_PAGE_SIZE = 16384
ARCHIVE_ZSTD_LEVEL = 3
ARCHIVE_OBJECT_SUFFIX = ".sqlite.zst"
ARCHIVE_DATE_COLUMN = "published_date"
DEFAULT_CLOSE_GRACE_DAYS = 5
MAX_MONTHS_PER_SPEC = 240
_MONTH_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
# published_date values that belong to a month: exactly YYYY-MM-DD (anything else is reported, never archived).
_DATE_GLOB = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]"
# The one "belongs to a month" condition: month counts, month selection (export, DB comparison), the malformed count
# and the archive's "rows outside the month" check all use it, so a row like "2026-09-02T00:00:00" is in no month.
_WELL_FORMED_DATE_SQL = f"{ARCHIVE_DATE_COLUMN} GLOB '{_DATE_GLOB}'"
_INSERT_BATCH_ROWS = 500
_COPY_CHUNK_BYTES = 1024 * 1024
_EMBEDDING_TABLES = ("content_embeddings", "content_chunks")
# Every manifest key is required (format version 1).
MANIFEST_KEYS = (
    "format",
    "format_version",
    "month",
    "date_column",
    "selection",
    "month_closed",
    "source_blob",
    "source_generation",
    "counts",
    "embedding_models",
    "columns",
    "hashes",
    "id_range",
    "published_date_range",
    "created_at",
    "created_by",
)


class ArchiveError(RuntimeError):
    """Archive operation failed. Deliberately not a ValueError (the API must not turn it into HTTP 422, I5-6)."""


class ArchiveVerifyError(ArchiveError):
    """An archive file or object differs from its manifest, its object metadata or the expected values."""


class ArchiveObjectConflictError(ArchiveError):
    """An archive object with the same name already exists with a different content_sha256."""

    def __init__(self, name: str, remote_sha256: str | None, local_sha256: str) -> None:
        self.name = name
        self.remote_sha256 = remote_sha256
        self.local_sha256 = local_sha256
        super().__init__(
            f"{name}: 같은 이름의 객체가 다른 내용으로 이미 있습니다 "
            f"(객체 content_sha256 {remote_sha256 or '-'}, 이번 내보내기 {local_sha256})"
        )


class RestoreConflictError(ArchiveError):
    """Restore refused: blocking rows under the abort policy, or a schema / embedding model mismatch."""


# ---------------------------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------------------------


def _q(name: str) -> str:
    """Quote an SQLite identifier."""
    return '"' + name.replace('"', '""') + '"'


def _qcols(columns: Sequence[str], alias: str | None = None) -> str:
    prefix = f"{alias}." if alias else ""
    return ", ".join(prefix + _q(c) for c in columns)


@dataclass(frozen=True)
class ArchiveManifest:
    """Contents of the ``archive_meta`` table (format version 1)."""

    month: str
    selection: dict[str, Any]
    month_closed: bool
    source_blob: str | None
    source_generation: int | None
    counts: dict[str, Any]
    embedding_models: list[dict[str, Any]]
    columns: dict[str, list[str]]
    hashes: dict[str, str]
    id_range: list[int | None]
    published_date_range: list[str | None]
    created_at: str
    created_by: dict[str, str]
    date_column: str = ARCHIVE_DATE_COLUMN
    format: str = ARCHIVE_FORMAT
    format_version: int = ARCHIVE_FORMAT_VERSION

    @property
    def content_sha256(self) -> str:
        return self.hashes["content_sha256"]

    @property
    def selection_kind(self) -> str:
        return str(self.selection.get("kind"))

    def as_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in MANIFEST_KEYS}

    def meta_rows(self) -> list[tuple[str, str]]:
        """(key, JSON value) rows of the archive_meta table."""
        return [(key, json.dumps(value, ensure_ascii=False, sort_keys=True)) for key, value in self.as_dict().items()]

    @classmethod
    def from_connection(cls, conn: sqlite3.Connection, schema: str = "main") -> "ArchiveManifest":
        """Read and validate archive_meta of an archive file (attached as ``schema``)."""
        try:
            rows = conn.execute(f"SELECT key, value FROM {_q(schema)}.{ARCHIVE_META_TABLE}").fetchall()
        except sqlite3.DatabaseError as exc:
            raise ArchiveVerifyError(f"보관 파일 명세(archive_meta)를 읽을 수 없습니다: {exc}") from exc
        raw: dict[str, Any] = {}
        for key, value in rows:
            try:
                raw[str(key)] = json.loads(value)
            except (TypeError, ValueError) as exc:
                raise ArchiveVerifyError(f"명세 키 {key!r} 의 값이 JSON 이 아닙니다") from exc
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ArchiveManifest":
        missing = [key for key in MANIFEST_KEYS if key not in raw]
        if missing:
            raise ArchiveVerifyError(f"명세에 필수 키가 없습니다: {', '.join(missing)}")
        if raw["format"] != ARCHIVE_FORMAT:
            raise ArchiveVerifyError(f"보관 파일 형식이 다릅니다: {raw['format']!r} (기대 {ARCHIVE_FORMAT!r})")
        if raw["format_version"] != ARCHIVE_FORMAT_VERSION or isinstance(raw["format_version"], bool):
            raise ArchiveVerifyError(
                f"지원하지 않는 보관 파일 형식 버전: {raw['format_version']!r} (지원 {ARCHIVE_FORMAT_VERSION})"
            )
        try:
            month = parse_month(str(raw["month"]))
        except ValueError as exc:
            raise ArchiveVerifyError(f"명세의 month 가 잘못됐습니다: {raw['month']!r}") from exc
        selection = raw["selection"]
        if not isinstance(selection, dict) or selection.get("kind") not in ("month", "subset"):
            raise ArchiveVerifyError(f"명세의 selection 이 잘못됐습니다: {selection!r}")
        generation = raw["source_generation"]
        if generation is not None and (isinstance(generation, bool) or not isinstance(generation, int)):
            raise ArchiveVerifyError(f"명세의 source_generation 이 정수가 아닙니다: {generation!r}")
        columns = raw["columns"]
        if not isinstance(columns, dict) or any(
            not isinstance(columns.get(t), list) or not all(isinstance(c, str) for c in columns[t])
            for t in ARCHIVE_TABLES
        ):
            raise ArchiveVerifyError("명세의 columns 가 잘못됐습니다")
        hashes = raw["hashes"]
        if not isinstance(hashes, dict) or any(
            not isinstance(hashes.get(k), str) or not _HEX64_RE.match(hashes[k])
            for k in (*ARCHIVE_TABLES, "content_sha256")
        ):
            raise ArchiveVerifyError("명세의 hashes 가 잘못됐습니다")
        counts = raw["counts"]
        if not isinstance(counts, dict) or any(
            isinstance(counts.get(t), bool) or not isinstance(counts.get(t), int) for t in ARCHIVE_TABLES
        ):
            raise ArchiveVerifyError("명세의 counts 가 잘못됐습니다")
        if not isinstance(raw["embedding_models"], list) or not isinstance(raw["created_by"], dict):
            raise ArchiveVerifyError("명세의 embedding_models 또는 created_by 가 잘못됐습니다")
        if not isinstance(raw["id_range"], list) or not isinstance(raw["published_date_range"], list):
            raise ArchiveVerifyError("명세의 id_range 또는 published_date_range 가 잘못됐습니다")
        if not isinstance(raw["month_closed"], bool):
            raise ArchiveVerifyError("명세의 month_closed 가 참/거짓이 아닙니다")
        return cls(
            month=month,
            selection=dict(selection),
            month_closed=raw["month_closed"],
            source_blob=raw["source_blob"],
            source_generation=generation,
            counts=dict(counts),
            embedding_models=list(raw["embedding_models"]),
            columns={t: list(columns[t]) for t in ARCHIVE_TABLES},
            hashes={k: hashes[k] for k in (*ARCHIVE_TABLES, "content_sha256")},
            id_range=list(raw["id_range"]),
            published_date_range=list(raw["published_date_range"]),
            created_at=str(raw["created_at"]),
            created_by=dict(raw["created_by"]),
            date_column=str(raw["date_column"]),
            format=raw["format"],
            format_version=raw["format_version"],
        )

    def object_metadata(self, raw_bytes: int) -> dict[str, str]:
        """GCS user metadata of the uploaded object (all strings, ~400 bytes). The manifest is the source of truth."""
        return {
            "tns-archive-format": f"{self.format}/{self.format_version}",
            "month": self.month,
            "selection": self.selection_kind,
            "source-generation": "" if self.source_generation is None else str(self.source_generation),
            "contents": str(self.counts["contents"]),
            "content-embeddings": str(self.counts["content_embeddings"]),
            "content-chunks": str(self.counts["content_chunks"]),
            "content-sha256": self.content_sha256,
            "raw-bytes": str(int(raw_bytes)),
            "created-at": self.created_at,
        }


# ---------------------------------------------------------------------------------------------
# Months
# ---------------------------------------------------------------------------------------------


def parse_month(text: str) -> str:
    """Validate ``YYYY-MM`` (ValueError otherwise)."""
    value = (text or "").strip()
    if not _MONTH_RE.match(value):
        raise ValueError(f"잘못된 달: {text!r} (형식 YYYY-MM)")
    return value


def next_month(month: str) -> str:
    year, mon = (int(part) for part in parse_month(month).split("-"))
    return f"{year + 1:04d}-01" if mon == 12 else f"{year:04d}-{mon + 1:02d}"


def _month_range(start: str, end: str) -> list[str]:
    months = [start]
    while months[-1] != end:
        months.append(next_month(months[-1]))
        if len(months) > MAX_MONTHS_PER_SPEC:
            break
    return months


def parse_month_spec(spec: str) -> list[str]:
    """``YYYY-MM`` / ``YYYY-MM..YYYY-MM`` items separated by commas -> sorted unique months (at most 240)."""
    months: set[str] = set()
    items = [item.strip() for item in (spec or "").split(",")]
    if not any(items):
        raise ValueError("달을 지정하세요 (예: 2026-09, 2025-11..2026-11)")
    for item in items:
        if not item:
            raise ValueError(f"잘못된 달 범위: {spec!r}")
        if ".." in item:
            start_raw, _, end_raw = item.partition("..")
            start, end = parse_month(start_raw), parse_month(end_raw)
            if start > end:
                raise ValueError(f"잘못된 달 범위: {item} (시작이 끝보다 늦습니다)")
            months.update(_month_range(start, end))
        else:
            months.add(parse_month(item))
        if len(months) > MAX_MONTHS_PER_SPEC:
            raise ValueError(f"한 번에 지정할 수 있는 달은 최대 {MAX_MONTHS_PER_SPEC}개입니다: {spec!r}")
    return sorted(months)


def month_first_day(month: str) -> dt.date:
    year, mon = (int(part) for part in parse_month(month).split("-"))
    return dt.date(year, mon, 1)


def month_last_day(month: str) -> dt.date:
    year, mon = (int(part) for part in parse_month(month).split("-"))
    return dt.date(year, mon, calendar.monthrange(year, mon)[1])


def is_month_closed(month: str, *, today: dt.date, grace_days: int = DEFAULT_CLOSE_GRACE_DAYS) -> bool:
    """True once ``today`` (a UTC date) is at least ``grace_days`` days after the first day of the next month.

    X / Telegram published dates are UTC dates and news dates are KST dates, so judging by UTC is the later (safe)
    boundary for every source; the grace period covers collection delays (measured: at most 3 days).
    """
    if grace_days < 0:
        raise ValueError("grace_days 는 0 이상이어야 합니다")
    return today >= month_first_day(next_month(month)) + dt.timedelta(days=grace_days)


def month_counts(conn: sqlite3.Connection) -> dict[str, dict[str, int]]:
    """Documents per published month, total and per source_type (only well-formed YYYY-MM-DD dates)."""
    out: dict[str, dict[str, int]] = {}
    rows = conn.execute(
        f"SELECT substr({ARCHIVE_DATE_COLUMN}, 1, 7) AS m, source_type, COUNT(*) FROM main.contents "
        f"WHERE {_WELL_FORMED_DATE_SQL} GROUP BY 1, 2 ORDER BY 1, 2"
    ).fetchall()
    for month, source_type, count in rows:
        entry = out.setdefault(month, {"contents": 0, "news": 0, "telegram": 0, "twitter": 0})
        entry["contents"] += int(count)
        entry[str(source_type)] = entry.get(str(source_type), 0) + int(count)
    return out


def malformed_date_count(conn: sqlite3.Connection) -> int:
    """Documents whose published_date is not YYYY-MM-DD (they belong to no month and are never archived)."""
    row = conn.execute(
        f"SELECT COUNT(*) FROM main.contents WHERE {ARCHIVE_DATE_COLUMN} IS NULL OR NOT ({_WELL_FORMED_DATE_SQL})"
    ).fetchone()
    return int(row[0])


# ---------------------------------------------------------------------------------------------
# Content hashes (format version 1; reproducible from this definition alone)
# ---------------------------------------------------------------------------------------------


def canonical_value(value: Any) -> Any:
    """JSON form of one SQLite value: NULL/int/float/str as is, BLOB as {"b64": ...}."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):  # SQLite never returns bool; refuse rather than hash it as true/false
        raise TypeError("unsupported SQLite value type bool")
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"b64": base64.b64encode(bytes(value)).decode("ascii")}
    raise TypeError(f"unsupported SQLite value type {type(value).__name__}")


def canonical_line(values: Sequence[Any]) -> bytes:
    """One hashed line: compact JSON array of canonical values + newline, UTF-8 (NaN raises ValueError)."""
    text = json.dumps([canonical_value(v) for v in values], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode("utf-8")


class TableDigest:
    """SHA-256 over the column-name line followed by one line per row (rows in ARCHIVE_ORDER_BY order)."""

    def __init__(self, columns: Sequence[str]) -> None:
        self.columns = list(columns)
        self.rows = 0
        self._sha = hashlib.sha256(canonical_line(self.columns))

    def update(self, row: Sequence[Any]) -> None:
        self._sha.update(canonical_line(row))
        self.rows += 1

    def hexdigest(self) -> str:
        return self._sha.hexdigest()


def combine_content_sha256(table_hashes: Mapping[str, tuple[int, str]]) -> str:
    """SHA-256 of "<table> <rows> <hex>\\n" for contents, content_embeddings, content_chunks (in that order)."""
    text = "".join(f"{t} {int(table_hashes[t][0])} {table_hashes[t][1]}\n" for t in ARCHIVE_TABLES)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _id_column(table: str) -> str:
    return "id" if table == "contents" else "content_id"


def _table_select(
    table: str, columns: Sequence[str], *, schema: str = "main", content_ids_sql: str | None = None
) -> str:
    where = f" WHERE {_q(_id_column(table))} IN ({content_ids_sql})" if content_ids_sql else ""
    order = ", ".join(_q(c) for c in ARCHIVE_ORDER_BY[table])
    return f"SELECT {_qcols(columns)} FROM {_q(schema)}.{_q(table)}{where} ORDER BY {order}"


def compute_hashes(
    conn: sqlite3.Connection,
    columns: Mapping[str, Sequence[str]],
    *,
    schema: str = "main",
    content_ids_sql: str | None = None,
    params: Sequence[Any] = (),
) -> dict[str, tuple[int, str]]:
    """{table: (rows, sha256 hex)} of the three tables in ``schema`` (optionally only the ids from content_ids_sql)."""
    out: dict[str, tuple[int, str]] = {}
    for table in ARCHIVE_TABLES:
        digest = TableDigest(columns[table])
        sql = _table_select(table, columns[table], schema=schema, content_ids_sql=content_ids_sql)
        for row in conn.execute(sql, tuple(params) if content_ids_sql else ()):
            digest.update(tuple(row))
        out[table] = (digest.rows, digest.hexdigest())
    return out


def manifest_hashes(table_hashes: Mapping[str, tuple[int, str]]) -> dict[str, str]:
    return {**{t: table_hashes[t][1] for t in ARCHIVE_TABLES}, "content_sha256": combine_content_sha256(table_hashes)}


# ---------------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------------


def table_columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> list[str]:
    """Column names of ``schema.table`` in declaration order (empty when the table does not exist)."""
    return [str(row[1]) for row in conn.execute(f"PRAGMA {_q(schema)}.table_info({_q(table)})").fetchall()]


@functools.lru_cache(maxsize=1)
def _build_id() -> str:
    revision = os.environ.get("K_REVISION", "").strip()
    if revision:
        return revision
    try:
        result = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else "unknown"


def default_created_by() -> dict[str, str]:
    return {
        "app": "tech_news_search",
        "build": _build_id(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "zstandard": str(zstd.__version__),
    }


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _after_table_read(table: str) -> None:
    """Test seam: called after each source table was read inside the export's read transaction."""


def _month_ids_sql(with_ids: bool) -> str:
    sql = f"SELECT id FROM main.contents WHERE {_WELL_FORMED_DATE_SQL} AND substr({ARCHIVE_DATE_COLUMN}, 1, 7) = ?"
    if with_ids:
        sql += " AND id IN (SELECT value FROM json_each(?))"
    return sql


def month_digest(
    conn: sqlite3.Connection, month: str, content_ids: Iterable[int] | None = None
) -> tuple[str, dict[str, int], list[int]]:
    """(content_sha256, row counts per table, ascending ids) of ``month`` in ``conn`` as export_month would hash it.

    Uses the DB's own columns and the same month (and optional id) selection as export_month, so the value equals
    the manifest content_sha256 of an export of the same rows. Runs in the caller's transaction (I5-6: the roll's
    read plan and its delete transaction re-hash the month with it); nothing is written.
    """
    month = parse_month(month)
    ids_filter = None if content_ids is None else sorted({int(i) for i in content_ids})
    ids_sql = _month_ids_sql(ids_filter is not None)
    params: tuple[Any, ...] = (month,) if ids_filter is None else (month, json.dumps(ids_filter))
    columns = {t: table_columns(conn, t) for t in ARCHIVE_TABLES}
    table_hashes = compute_hashes(conn, columns, content_ids_sql=ids_sql, params=params)
    ids = [int(row[0]) for row in conn.execute(f"{ids_sql} ORDER BY id", params)]
    counts = {t: table_hashes[t][0] for t in ARCHIVE_TABLES}
    return combine_content_sha256(table_hashes), counts, ids


def _end_read(conn: sqlite3.Connection) -> None:
    """End the read transaction this module began (explicit ROLLBACK: works whatever the autocommit mode is)."""
    if conn.in_transaction:
        conn.execute("ROLLBACK")


def _remove_file(path: Path) -> None:
    for candidate in (path, Path(f"{path}-journal")):
        try:
            candidate.unlink()
        except FileNotFoundError:
            pass


def export_month(
    conn: sqlite3.Connection,
    month: str,
    dest: Path,
    *,
    source_generation: int | None,
    source_blob: str | None,
    content_ids: Iterable[int] | None = None,
    month_closed: bool = True,
    created_at: str | None = None,
    created_by: Mapping[str, str] | None = None,
) -> ArchiveManifest:
    """Write the archive SQLite file of ``month`` from the source connection ``conn`` to ``dest`` (uncompressed).

    - ``conn`` is only read, in one deferred read transaction (``BEGIN`` -> SELECTs -> ``ROLLBACK``), so the three
      tables come from the same snapshot and WAL writers are not blocked. No ATTACH, temp table or PRAGMA write
      touches ``conn``; a caller's open transaction is refused rather than committed.
    - ``content_ids`` keeps only those ids of the month (``selection.kind = "subset"``, I5-6 late arrivals).
    - Rows are copied in batches of 500 (memory stays flat); hashes are computed in the same pass and re-checked by
      :func:`verify_archive_file` on the closed file before returning. On any failure ``dest`` is removed.
    """
    month = parse_month(month)
    dest = Path(dest)
    if conn.in_transaction:
        raise ArchiveError("원본 연결이 트랜잭션 안에 있습니다 (호출자의 트랜잭션을 커밋하지 않습니다)")
    if dest.exists():
        raise FileExistsError(f"보관 파일이 이미 있습니다: {dest}")
    ids: list[int] | None = None
    if content_ids is not None:
        ids = sorted({int(i) for i in content_ids})
        if not ids:
            raise ArchiveError("content_ids 가 비어 있습니다")
    selection: dict[str, Any] = {"kind": "month"} if ids is None else {"kind": "subset", "requested_ids": len(ids)}
    params: tuple[Any, ...] = (month,) if ids is None else (month, json.dumps(ids))
    ids_sql = _month_ids_sql(ids is not None)

    started = time.perf_counter()
    out: sqlite3.Connection | None = None
    created = False
    try:
        out = sqlite3.connect(str(dest), isolation_level=None)
        created = True
        out.execute(f"PRAGMA page_size = {ARCHIVE_PAGE_SIZE}")
        out.execute("PRAGMA journal_mode = OFF")
        out.execute("PRAGMA synchronous = OFF")
        out.execute("BEGIN")

        table_hashes: dict[str, tuple[int, str]] = {}
        by_source_type: dict[str, int] = {}
        conn.execute("BEGIN")  # deferred: the first SELECT pins one read snapshot for all three tables
        try:
            ddl = dict(
                conn.execute(
                    "SELECT name, sql FROM main.sqlite_master WHERE type = 'table' AND name IN (?, ?, ?)",
                    ARCHIVE_TABLES,
                ).fetchall()
            )
            missing = [t for t in ARCHIVE_TABLES if not ddl.get(t)]
            if missing:
                raise ArchiveError(f"원본 DB 에 표가 없습니다: {', '.join(missing)}")
            columns = {t: table_columns(conn, t) for t in ARCHIVE_TABLES}
            for table in ARCHIVE_TABLES:
                out.execute(ddl[table])
            out.execute(f"CREATE TABLE {ARCHIVE_META_TABLE} (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            type_index = columns["contents"].index("source_type") if "source_type" in columns["contents"] else None

            for table in ARCHIVE_TABLES:
                cols = columns[table]
                digest = TableDigest(cols)
                insert = f"INSERT INTO {_q(table)} ({_qcols(cols)}) VALUES ({', '.join('?' * len(cols))})"
                batch: list[tuple[Any, ...]] = []
                for row in conn.execute(_table_select(table, cols, content_ids_sql=ids_sql), params):
                    values = tuple(row)
                    digest.update(values)
                    if table == "contents" and type_index is not None:
                        key = str(values[type_index])
                        by_source_type[key] = by_source_type.get(key, 0) + 1
                    batch.append(values)
                    if len(batch) >= _INSERT_BATCH_ROWS:
                        out.executemany(insert, batch)
                        batch.clear()
                if batch:
                    out.executemany(insert, batch)
                table_hashes[table] = (digest.rows, digest.hexdigest())
                _after_table_read(table)
        finally:
            _end_read(conn)

        if table_hashes["contents"][0] == 0:
            raise ArchiveError(f"{month}: 보관할 글이 없습니다" + (" (content_ids 중 그 달의 글 없음)" if ids else ""))

        embedding_models = [
            {"table": t, "model": model, "dimensions": dims, "rows": rows}
            for t in _EMBEDDING_TABLES
            for model, dims, rows in out.execute(
                f"SELECT model, dimensions, COUNT(*) FROM {_q(t)} GROUP BY 1, 2 ORDER BY 1, 2"
            ).fetchall()
        ]
        id_range = list(out.execute("SELECT MIN(id), MAX(id) FROM contents").fetchone())
        date_range = list(
            out.execute(f"SELECT MIN({ARCHIVE_DATE_COLUMN}), MAX({ARCHIVE_DATE_COLUMN}) FROM contents").fetchone()
        )
        chunk_docs = int(out.execute("SELECT COUNT(DISTINCT content_id) FROM content_chunks").fetchone()[0])
        manifest = ArchiveManifest(
            month=month,
            selection=selection,
            month_closed=bool(month_closed),
            source_blob=source_blob,
            source_generation=source_generation,
            counts={
                "contents": table_hashes["contents"][0],
                "content_embeddings": table_hashes["content_embeddings"][0],
                "content_chunks": table_hashes["content_chunks"][0],
                "chunk_docs": chunk_docs,
                "by_source_type": dict(sorted(by_source_type.items())),
            },
            embedding_models=embedding_models,
            columns=columns,
            hashes=manifest_hashes(table_hashes),
            id_range=id_range,
            published_date_range=date_range,
            created_at=created_at or utc_now_iso(),
            created_by=dict(created_by) if created_by is not None else default_created_by(),
        )
        out.executemany(f"INSERT INTO {ARCHIVE_META_TABLE} (key, value) VALUES (?, ?)", manifest.meta_rows())
        out.execute("COMMIT")
        out.close()
        out = None

        reread = verify_archive_file(dest)
        if reread.hashes != manifest.hashes or reread.counts != manifest.counts:
            raise ArchiveVerifyError(f"{month}: 보관 파일을 다시 해시한 값이 원본에서 읽은 값과 다릅니다")
    except BaseException:
        if out is not None:
            out.close()
        if created:
            _remove_file(dest)
        raise

    logger.info(
        "Exported archive %s (%d contents, %d embeddings, %d chunks, %d bytes, content_sha256 %s, %.2fs)",
        month,
        manifest.counts["contents"],
        manifest.counts["content_embeddings"],
        manifest.counts["content_chunks"],
        dest.stat().st_size,
        manifest.content_sha256[:12],
        time.perf_counter() - started,
    )
    return manifest


# ---------------------------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------------------------


def compress_archive(src_sqlite: Path, dst_zst: Path) -> tuple[int, int]:
    """zstd level 3 with frame checksum and content size. Returns (raw bytes, compressed bytes)."""
    raw = src_sqlite.stat().st_size
    compressor = zstd.ZstdCompressor(level=ARCHIVE_ZSTD_LEVEL, write_checksum=True, write_content_size=True)
    try:
        with src_sqlite.open("rb") as src, dst_zst.open("wb") as dst:
            compressor.copy_stream(src, dst, size=raw, read_size=_COPY_CHUNK_BYTES)
    except BaseException:
        dst_zst.unlink(missing_ok=True)
        raise
    return raw, dst_zst.stat().st_size


def zst_content_size(path: Path) -> int | None:
    """Raw size recorded in the zstd frame header (None when the frame does not carry it)."""
    with path.open("rb") as fh:
        header = fh.read(18)
    try:
        size = zstd.get_frame_parameters(header).content_size
    except zstd.ZstdError as exc:
        raise ArchiveVerifyError(f"{path.name}: zstd 프레임 머리말을 읽을 수 없습니다: {exc}") from exc
    return None if size == zstd.CONTENTSIZE_UNKNOWN else int(size)


def _iter_file(path: Path) -> Iterator[bytes]:
    with path.open("rb") as fh:
        while chunk := fh.read(_COPY_CHUNK_BYTES):
            yield chunk


def decompress_archive(src_zst: Path, dst_sqlite: Path) -> int:
    """Decompress a .sqlite.zst archive; the frame must end exactly at the end of the file and match its checksum.

    Returns the raw byte count. On failure ``dst_sqlite`` is removed and ArchiveVerifyError is raised.
    """
    try:
        expected = zst_content_size(src_zst)
        with dst_sqlite.open("wb") as dst:
            sink = _DecompressingSink(dst, "zstd")
            for chunk in _iter_file(src_zst):
                sink.write(chunk)
            sink.finish()
        if expected is not None and sink.raw_bytes != expected:
            raise ArchiveVerifyError(f"{src_zst.name}: 풀린 크기 {sink.raw_bytes} != 프레임 머리말 {expected}")
        _verify_restored_sqlite_file(dst_sqlite)
        return sink.raw_bytes
    except SnapshotDownloadError as exc:
        dst_sqlite.unlink(missing_ok=True)
        raise ArchiveVerifyError(f"{src_zst.name}: {exc}") from exc
    except BaseException:
        dst_sqlite.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------------------------


def _open_archive_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def _embedding_model_groups(conn: sqlite3.Connection, schema: str = "main") -> list[dict[str, Any]]:
    return [
        {"table": t, "model": model, "dimensions": dims, "rows": rows}
        for t in _EMBEDDING_TABLES
        for model, dims, rows in conn.execute(
            f"SELECT model, dimensions, COUNT(*) FROM {_q(schema)}.{_q(t)} GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
    ]


def verify_archive_file(path: Path) -> ArchiveManifest:
    """Re-read an uncompressed archive file and check it against its own manifest (ArchiveVerifyError otherwise).

    Checks: quick_check, required manifest keys and format, column lists, per-table hashes and row counts,
    content_sha256, every document in the manifest month, no orphan embedding/chunk rows, embedding model groups,
    id / date ranges and per-source counts.
    """
    name = Path(path).name
    try:
        conn = _open_archive_ro(path)
    except sqlite3.Error as exc:
        raise ArchiveVerifyError(f"{name}: 보관 파일을 열 수 없습니다: {exc}") from exc
    try:
        try:
            check = conn.execute("PRAGMA quick_check").fetchone()[0]
        except sqlite3.DatabaseError as exc:
            raise ArchiveVerifyError(f"{name}: SQLite 파일이 아닙니다: {exc}") from exc
        if check != "ok":
            raise ArchiveVerifyError(f"{name}: quick_check 실패: {check}")
        manifest = ArchiveManifest.from_connection(conn)
        for table in ARCHIVE_TABLES:
            actual = table_columns(conn, table)
            if actual != manifest.columns[table]:
                raise ArchiveVerifyError(
                    f"{name}: {table} 열 목록이 명세와 다릅니다 ({actual} != {manifest.columns[table]})"
                )
        try:
            table_hashes = compute_hashes(conn, manifest.columns)
        except (TypeError, ValueError) as exc:
            raise ArchiveVerifyError(f"{name}: 해시할 수 없는 값이 있습니다: {exc}") from exc
        for table in ARCHIVE_TABLES:
            rows, digest = table_hashes[table]
            if rows != manifest.counts[table]:
                raise ArchiveVerifyError(f"{name}: {table} 건수 {rows} != 명세 {manifest.counts[table]}")
            if digest != manifest.hashes[table]:
                raise ArchiveVerifyError(f"{name}: {table} 해시가 명세와 다릅니다")
        if combine_content_sha256(table_hashes) != manifest.content_sha256:
            raise ArchiveVerifyError(f"{name}: content_sha256 이 명세와 다릅니다")
        outside = conn.execute(
            f"SELECT COUNT(*) FROM contents WHERE {ARCHIVE_DATE_COLUMN} IS NULL "
            f"OR NOT ({_WELL_FORMED_DATE_SQL}) OR substr({ARCHIVE_DATE_COLUMN}, 1, 7) != ?",
            (manifest.month,),
        ).fetchone()[0]
        if outside:
            raise ArchiveVerifyError(f"{name}: {manifest.month} 달 밖 행 {outside}건")
        orphans = conn.execute(
            "SELECT (SELECT COUNT(*) FROM content_embeddings WHERE content_id NOT IN (SELECT id FROM contents))"
            " + (SELECT COUNT(*) FROM content_chunks WHERE content_id NOT IN (SELECT id FROM contents))"
        ).fetchone()[0]
        if orphans:
            raise ArchiveVerifyError(f"{name}: 글이 없는 임베딩·청크 행(고아 행) {orphans}건")
        if _embedding_model_groups(conn) != manifest.embedding_models:
            raise ArchiveVerifyError(f"{name}: embedding_models 가 실제 표와 다릅니다")
        id_range = list(conn.execute("SELECT MIN(id), MAX(id) FROM contents").fetchone())
        date_range = list(
            conn.execute(f"SELECT MIN({ARCHIVE_DATE_COLUMN}), MAX({ARCHIVE_DATE_COLUMN}) FROM contents").fetchone()
        )
        if id_range != manifest.id_range or date_range != manifest.published_date_range:
            raise ArchiveVerifyError(f"{name}: id_range 또는 published_date_range 가 실제 표와 다릅니다")
        if "source_type" in manifest.columns["contents"]:
            by_type = dict(conn.execute("SELECT source_type, COUNT(*) FROM contents GROUP BY 1 ORDER BY 1").fetchall())
            if by_type != manifest.counts.get("by_source_type"):
                raise ArchiveVerifyError(f"{name}: 출처별 건수가 명세와 다릅니다")
        chunk_docs = conn.execute("SELECT COUNT(DISTINCT content_id) FROM content_chunks").fetchone()[0]
        if chunk_docs != manifest.counts.get("chunk_docs"):
            raise ArchiveVerifyError(f"{name}: chunk_docs 가 명세와 다릅니다")
        return manifest
    except sqlite3.DatabaseError as exc:
        raise ArchiveVerifyError(f"{name}: 보관 파일을 읽는 중 오류: {exc}") from exc
    finally:
        conn.close()


def read_manifest(path: Path) -> ArchiveManifest:
    """Manifest of an uncompressed archive file without re-hashing (use verify_archive_file to check it)."""
    conn = _open_archive_ro(path)
    try:
        return ArchiveManifest.from_connection(conn)
    finally:
        conn.close()


@dataclass(frozen=True)
class MonthComparison:
    """verify --against-db: the archive month against the same month of another DB."""

    month: str
    same: bool
    db_counts: dict[str, int]
    only_archive: list[int]
    only_db: list[int]
    differ: list[int]


def _row_digests(
    conn: sqlite3.Connection, columns: Mapping[str, Sequence[str]], content_ids_sql: str, params: Sequence[Any]
) -> dict[int, str]:
    """Per document: SHA-256 over its contents row, embedding row and chunk rows (same line encoding)."""
    digests: dict[int, Any] = {}
    for table in ARCHIVE_TABLES:
        cols = list(columns[table])
        key_index = cols.index(_id_column(table))
        for row in conn.execute(_table_select(table, cols, content_ids_sql=content_ids_sql), tuple(params)):
            values = tuple(row)
            key = int(values[key_index])
            sha = digests.setdefault(key, hashlib.sha256())
            sha.update(table.encode("ascii") + b" " + canonical_line(values))
    return {key: sha.hexdigest() for key, sha in digests.items()}


def compare_with_db(conn: sqlite3.Connection, archive_path: Path, manifest: ArchiveManifest) -> MonthComparison:
    """Hash the manifest month of ``conn`` (with the manifest's columns) and compare it with the archive file.

    When the content hashes differ, per-document digests of both sides give the ids only in the archive, only in
    the DB, and present in both with different rows.
    """
    for table in ARCHIVE_TABLES:
        missing = [c for c in manifest.columns[table] if c not in table_columns(conn, table)]
        if missing:
            raise ArchiveVerifyError(f"대조할 DB 에 열이 없습니다: {table}.{', '.join(missing)}")
    ids_sql = _month_ids_sql(False)
    params = (manifest.month,)
    own_transaction = not conn.in_transaction
    if own_transaction:
        conn.execute("BEGIN")
    try:
        db_hashes = compute_hashes(conn, manifest.columns, content_ids_sql=ids_sql, params=params)
        db_counts = {t: db_hashes[t][0] for t in ARCHIVE_TABLES}
        if combine_content_sha256(db_hashes) == manifest.content_sha256:
            return MonthComparison(manifest.month, True, db_counts, [], [], [])
        db_rows = _row_digests(conn, manifest.columns, ids_sql, params)
    finally:
        if own_transaction:
            _end_read(conn)
    arc = _open_archive_ro(archive_path)
    try:
        arc_rows = _row_digests(arc, manifest.columns, "SELECT id FROM main.contents", ())
    finally:
        arc.close()
    only_archive = sorted(set(arc_rows) - set(db_rows))
    only_db = sorted(set(db_rows) - set(arc_rows))
    differ = sorted(k for k in set(arc_rows) & set(db_rows) if arc_rows[k] != db_rows[k])
    return MonthComparison(manifest.month, False, db_counts, only_archive, only_db, differ)


# ---------------------------------------------------------------------------------------------
# GCS objects: gs://<bucket>/<prefix>/YYYY-MM/part-<G>.sqlite.zst, new objects only
# ---------------------------------------------------------------------------------------------


def object_name(prefix: str, month: str, generation: int) -> str:
    if isinstance(generation, bool) or not isinstance(generation, int) or generation <= 0:
        raise ArchiveError(f"객체 이름에는 양의 정수 generation 이 필요합니다: {generation!r}")
    return f"{prefix.strip('/')}/{parse_month(month)}/part-{generation}{ARCHIVE_OBJECT_SUFFIX}"


def parse_object_name(prefix: str, name: str) -> tuple[str, int] | None:
    """(month, source generation) of an archive object name under ``prefix``, or None for any other name."""
    suffix = re.escape(ARCHIVE_OBJECT_SUFFIX)
    pattern = rf"^{re.escape(prefix.strip('/'))}/(\d{{4}}-(?:0[1-9]|1[0-2]))/part-([1-9]\d*){suffix}$"
    match = re.fullmatch(pattern, name)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def crc32c_of_file(path: Path) -> str:
    """crc32c of a file in GCS metadata encoding (base64 of the big-endian 4 bytes)."""
    checksum = google_crc32c.Checksum()
    for chunk in _iter_file(path):
        checksum.update(chunk)
    return base64.b64encode(checksum.digest()).decode("ascii")


@dataclass(frozen=True)
class RemotePart:
    """One archive object as listed (metadata only, nothing downloaded)."""

    name: str
    month: str
    source_generation: int
    size: int | None
    crc32c: str | None
    object_generation: int | None
    updated: dt.datetime | None
    metadata: dict[str, str]

    def as_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "month": self.month,
            "source_generation": self.source_generation,
            "object_generation": self.object_generation,
            "size": self.size,
            "crc32c": self.crc32c,
            "updated": self.updated.isoformat() if isinstance(self.updated, dt.datetime) else self.updated,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class UploadOutcome:
    action: str  # uploaded | already_present
    name: str
    object_generation: int | None
    size: int | None
    crc32c: str | None


@dataclass(frozen=True)
class VerifiedPart:
    name: str
    manifest: ArchiveManifest
    size: int | None
    crc32c: str | None
    object_generation: int | None
    raw_bytes: int


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class ArchiveStore:
    """Archive objects in the snapshot bucket: list, upload (new objects only), download and verify.

    There is deliberately no code path that overwrites, rewrites or removes an object: uploads always use
    ``if_generation_match=0``, and a failed verification leaves the object for a human to inspect.
    """

    def __init__(self, settings: Settings, storage_client: Any | None = None) -> None:
        self.settings = settings
        # Re-validated here because tests and callers build Settings with dataclasses.replace().
        self.prefix = _parse_archive_prefix(settings.gcs_archive_prefix, settings.gcs_snapshot_blob)
        self._storage_client = storage_client

    def uri(self, name: str = "") -> str:
        return f"gs://{self.settings.gcs_bucket_name}/{name}"

    @property
    def prefix_uri(self) -> str:
        return self.uri(self.prefix + "/")

    @property
    def storage_client(self) -> Any:
        """The storage client in use (created on first use), shared with SnapshotManager by the CLI."""
        if self._storage_client is None:
            from google.cloud import storage

            self._storage_client = storage.Client()
        return self._storage_client

    def _bucket(self) -> Any:
        return self.storage_client.bucket(self.settings.gcs_bucket_name)

    def _remote_part(self, blob: Any, parsed: tuple[str, int]) -> RemotePart:
        return RemotePart(
            name=blob.name,
            month=parsed[0],
            source_generation=parsed[1],
            size=_as_int(getattr(blob, "size", None)),
            crc32c=getattr(blob, "crc32c", None),
            object_generation=_as_int(getattr(blob, "generation", None)),
            updated=getattr(blob, "updated", None),
            metadata=dict(getattr(blob, "metadata", None) or {}),
        )

    def list_parts(self, months: Iterable[str] | None = None) -> list[RemotePart]:
        """Archive objects (metadata only), sorted by (month, source generation). Other names are logged and skipped."""
        wanted = None if months is None else {parse_month(m) for m in months}
        parts: list[RemotePart] = []
        for blob in self._bucket().list_blobs(prefix=self.prefix + "/"):
            parsed = parse_object_name(self.prefix, blob.name)
            if parsed is None:
                logger.warning("Unknown object under the archive prefix (ignored): %s", self.uri(blob.name))
                continue
            if wanted is not None and parsed[0] not in wanted:
                continue
            parts.append(self._remote_part(blob, parsed))
        return sorted(parts, key=lambda p: (p.month, p.source_generation, p.name))

    def upload_part(self, local_zst: Path, manifest: ArchiveManifest) -> UploadOutcome:
        """Create ``<prefix>/<month>/part-<G>.sqlite.zst`` as a new object (``if_generation_match=0``).

        HTTP 412 means the object exists: either someone else created it, or this upload succeeded and only the
        response was lost (the library retried and met the precondition). The object's ``content-sha256`` metadata
        tells the two apart: same content -> ``already_present``; otherwise ArchiveObjectConflictError.
        """
        generation = manifest.source_generation
        if isinstance(generation, bool) or not isinstance(generation, int) or generation <= 0:
            raise ArchiveError("source_generation 이 없는 보관 파일은 올리지 않습니다")
        raw_bytes = zst_content_size(local_zst)
        if raw_bytes is None:
            raise ArchiveError(f"{local_zst.name}: zstd 프레임에 원본 크기가 없습니다")
        name = object_name(self.prefix, manifest.month, generation)
        bucket = self._bucket()
        blob = bucket.blob(name)
        blob.metadata = manifest.object_metadata(raw_bytes)
        try:
            blob.upload_from_filename(str(local_zst), content_type="application/octet-stream", if_generation_match=0)
        except Exception as exc:
            if not _is_precondition_failed(exc):
                raise
            existing = bucket.get_blob(name)
            if existing is None:
                raise ArchiveError(f"{name}: 412 였지만 객체가 없습니다") from exc
            remote_sha = (getattr(existing, "metadata", None) or {}).get("content-sha256")
            if remote_sha != manifest.content_sha256:
                raise ArchiveObjectConflictError(name, remote_sha, manifest.content_sha256) from exc
            logger.info("Archive %s already present with the same content_sha256", self.uri(name))
            return UploadOutcome(
                action="already_present",
                name=name,
                object_generation=_as_int(getattr(existing, "generation", None)),
                size=_as_int(getattr(existing, "size", None)),
                crc32c=getattr(existing, "crc32c", None),
            )
        local_crc = crc32c_of_file(local_zst)
        if blob.crc32c is not None and blob.crc32c != local_crc:
            raise ArchiveVerifyError(f"{name}: 올린 객체의 crc32c({blob.crc32c})가 로컬 파일({local_crc})과 다릅니다")
        logger.info("Uploaded archive %s (generation %s)", self.uri(name), blob.generation)
        return UploadOutcome(
            action="uploaded",
            name=name,
            object_generation=_as_int(blob.generation),
            size=_as_int(getattr(blob, "size", None)),
            crc32c=blob.crc32c,
        )

    def download_part(self, name: str, dest_sqlite: Path) -> RemotePart:
        """Stream-decompress one object into ``dest_sqlite`` with the I5-8 checks (size, crc32c, frame end, header).

        The expected size / crc32c / generation / metadata are captured before downloading (the library rewrites
        blob attributes from the response headers). On failure ``dest_sqlite`` is removed.
        """
        parsed = parse_object_name(self.prefix, name)
        if parsed is None:
            raise ArchiveVerifyError(f"보관 객체 이름 규칙에 맞지 않습니다: {name}")
        blob = self._bucket().get_blob(name)
        if blob is None:
            raise ArchiveVerifyError(f"보관 객체가 없습니다: {self.uri(name)}")
        part = self._remote_part(blob, parsed)
        try:
            with Path(dest_sqlite).open("wb") as fh:
                sink = _DecompressingSink(fh, "zstd")
                blob.download_to_file(sink)
                _check_streamed_download(sink, part.size, part.crc32c, self.uri(name))
                sink.finish()
            _verify_restored_sqlite_file(Path(dest_sqlite))
        except SnapshotDownloadError as exc:
            Path(dest_sqlite).unlink(missing_ok=True)
            raise ArchiveVerifyError(f"{name}: {exc}") from exc
        except BaseException:
            Path(dest_sqlite).unlink(missing_ok=True)
            raise
        return part

    def fetch_part(self, name: str, dest_sqlite: Path) -> tuple[RemotePart, ArchiveManifest]:
        """download_part + verify_archive_file + name and object metadata against the manifest (file kept)."""
        part = self.download_part(name, dest_sqlite)
        try:
            manifest = verify_archive_file(dest_sqlite)
            if (manifest.month, manifest.source_generation) != (part.month, part.source_generation):
                raise ArchiveVerifyError(
                    f"{name}: 이름의 (달, generation) ({part.month}, {part.source_generation}) 가 명세 "
                    f"({manifest.month}, {manifest.source_generation}) 와 다릅니다"
                )
            expected = manifest.object_metadata(Path(dest_sqlite).stat().st_size)
            differ = sorted(k for k, v in expected.items() if part.metadata.get(k) != v)
            if differ:
                raise ArchiveVerifyError(f"{name}: 객체 메타데이터가 명세와 다릅니다: {', '.join(differ)}")
        except BaseException:
            Path(dest_sqlite).unlink(missing_ok=True)
            raise
        return part, manifest

    def verify_part(
        self,
        name: str,
        work_dir: Path,
        *,
        expected: ArchiveManifest | None = None,
        inspect: Callable[[Path, ArchiveManifest], None] | None = None,
    ) -> VerifiedPart:
        """Download the object again into a temp file under ``work_dir`` and verify it; the temp file never stays.

        ``expected`` (the manifest just uploaded) must match content_sha256 and the three row counts.
        ``inspect(path, manifest)`` runs on the verified temp file before it is removed (verify --against-db).
        """
        fd, tmp_name = tempfile.mkstemp(dir=work_dir, prefix=".tns_archive_verify_", suffix=".sqlite")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            part, manifest = self.fetch_part(name, tmp)
            if expected is not None:
                for key in ARCHIVE_TABLES:
                    if manifest.counts[key] != expected.counts[key]:
                        raise ArchiveVerifyError(
                            f"{name}: {key} 건수 {manifest.counts[key]} != 올린 파일 {expected.counts[key]}"
                        )
                if manifest.content_sha256 != expected.content_sha256:
                    raise ArchiveVerifyError(f"{name}: content_sha256 이 올린 파일과 다릅니다")
            raw_bytes = tmp.stat().st_size
            if inspect is not None:
                inspect(tmp, manifest)
        finally:
            tmp.unlink(missing_ok=True)
        logger.info("Verified archive %s", self.uri(name))
        return VerifiedPart(
            name=name,
            manifest=manifest,
            size=part.size,
            crc32c=part.crc32c,
            object_generation=part.object_generation,
            raw_bytes=raw_bytes,
        )


# ---------------------------------------------------------------------------------------------
# Local restore: classify every archive row first, then write with explicit INSERT / UPDATE only
# ---------------------------------------------------------------------------------------------

RESTORE_POLICIES = ("abort", "skip", "replace")
RESTORE_CLASSES = ("new", "identical", "changed", "id_taken", "url_elsewhere", "superseded")
BLOCKING_CLASSES = ("changed", "id_taken", "url_elsewhere")
_ATTACH_NAME = "tns_restore_arc"


@dataclass
class RestoreFilePlan:
    """Classification of one archive file against the target DB (ids per class, ascending)."""

    path: Path
    manifest: ArchiveManifest
    label: str
    policy: str
    rows: dict[str, list[int]]

    @property
    def counts(self) -> dict[str, int]:
        return {cls: len(self.rows[cls]) for cls in RESTORE_CLASSES}

    @property
    def new_ids(self) -> list[int]:
        return self.rows["new"]

    @property
    def replace_ids(self) -> list[int]:
        return self.rows["changed"] if self.policy == "replace" else []

    @property
    def written_ids(self) -> list[int]:
        return sorted(self.new_ids + self.replace_ids)

    @property
    def skipped(self) -> int:
        return sum(len(self.rows[c]) for c in ("identical", "changed", "id_taken", "url_elsewhere")) - len(
            self.replace_ids
        )

    @property
    def hash_checkable(self) -> bool:
        """After the restore every row of this file is in the DB exactly as archived (so its hashes must match)."""
        if self.rows["id_taken"] or self.rows["url_elsewhere"] or self.rows["superseded"]:
            return False
        return not self.rows["changed"] or self.policy == "replace"


@dataclass
class RestorePlan:
    policy: str
    files: list[RestoreFilePlan]
    warnings: list[str]

    def total(self, cls: str) -> int:
        return sum(len(f.rows[cls]) for f in self.files)

    @property
    def blocking_rows(self) -> int:
        return sum(self.total(cls) for cls in BLOCKING_CLASSES)

    @property
    def blocked(self) -> bool:
        return self.policy == "abort" and self.blocking_rows > 0

    @property
    def new_rows(self) -> int:
        return self.total("new")

    @property
    def replace_rows(self) -> int:
        return sum(len(f.replace_ids) for f in self.files)

    @property
    def write_rows(self) -> int:
        return self.new_rows + self.replace_rows


@dataclass
class RestoreReport:
    files: list[dict[str, Any]]
    written_rows: int
    new_rows: int
    replaced_rows: int
    seconds: float
    fts_optimize_seconds: float | None
    hash_checked: list[str]
    hash_not_checked: list[str]


def _target_columns(conn: sqlite3.Connection, table: str) -> list[tuple[str, bool, bool]]:
    """(name, required, has_default) of a target table: required = NOT NULL without default and not the rowid key."""
    out = []
    for _cid, name, _type, notnull, default, pk in conn.execute(f"PRAGMA main.table_info({_q(table)})").fetchall():
        out.append((str(name), bool(notnull) and default is None and not pk, default is not None))
    return out


def _check_restore_schema(conn: sqlite3.Connection, manifest: ArchiveManifest, label: str) -> None:
    for table in ARCHIVE_TABLES:
        target = _target_columns(conn, table)
        if not target:
            raise RestoreConflictError(f"대상 DB 에 표가 없습니다: {table} — 앱을 한 번 실행해 스키마를 만드세요")
        names = {name for name, _, _ in target}
        missing = [c for c in manifest.columns[table] if c not in names]
        if missing:
            raise RestoreConflictError(
                f"{label}: 대상 DB 에 열이 없습니다: {', '.join(f'{table}.{c}' for c in missing)} — 앱을 한 번 실행해 "
                "스키마를 올리거나 다른 DB 에 복원하세요"
            )
        required = [name for name, req, _ in target if req and name not in manifest.columns[table]]
        if required:
            raise RestoreConflictError(
                f"{label}: 대상 DB 에만 있는 NOT NULL 열에 기본값이 없습니다: "
                + ", ".join(f"{table}.{c}" for c in required)
            )


def _model_mismatches(manifest: ArchiveManifest, model: str, dim: int) -> list[str]:
    return [
        f"{g.get('table')} {g.get('model')}/{g.get('dimensions')} ({g.get('rows')}행)"
        for g in manifest.embedding_models
        if (g.get("model"), g.get("dimensions")) != (model, dim)
    ]


def _restore_sort_key(item: tuple[Path, ArchiveManifest]) -> tuple[int, str, str]:
    path, manifest = item
    return (manifest.source_generation or 0, manifest.created_at, path.name)


def _classify(
    conn: sqlite3.Connection, manifest: ArchiveManifest, claimed_ids: set[int], claimed_urls: set[str]
) -> tuple[dict[str, list[int]], dict[int, str]]:
    """Classify every row of the attached archive against main (see the plan's restore table)."""
    arc = _q(_ATTACH_NAME)
    cc = manifest.columns["contents"]
    ec = _qcols(manifest.columns["content_embeddings"])
    kc = _qcols(manifest.columns["content_chunks"])
    row_equal = " AND ".join(f"t.{_q(c)} IS a.{_q(c)}" for c in cc)

    def side(table: str, cols: str, first: str, second: str) -> str:
        return (
            f"(SELECT COUNT(*) FROM (SELECT {cols} FROM {first}.{table} WHERE content_id = a.id "
            f"EXCEPT SELECT {cols} FROM {second}.{table} WHERE content_id = a.id))"
        )

    side_diff = " + ".join(
        (
            side("content_embeddings", ec, arc, "main"),
            side("content_embeddings", ec, "main", arc),
            side("content_chunks", kc, arc, "main"),
            side("content_chunks", kc, "main", arc),
        )
    )
    rows = conn.execute(
        f"""
        SELECT a.id, a.canonical_url,
               t.id IS NOT NULL AS id_exists,
               t.canonical_url IS a.canonical_url AS same_url,
               (SELECT u.id FROM main.contents u WHERE u.canonical_url = a.canonical_url) AS url_owner,
               CASE WHEN t.id IS NULL THEN 0 ELSE ({row_equal}) END AS row_equal,
               CASE WHEN t.id IS NULL THEN 0 ELSE ({side_diff}) END AS side_diff
        FROM {arc}.contents a LEFT JOIN main.contents t ON t.id = a.id
        ORDER BY a.id
        """
    ).fetchall()
    out: dict[str, list[int]] = {cls: [] for cls in RESTORE_CLASSES}
    urls: dict[int, str] = {}
    for doc_id, url, id_exists, same_url, url_owner, equal, diff in rows:
        doc_id = int(doc_id)
        if doc_id in claimed_ids or url in claimed_urls:
            out["superseded"].append(doc_id)
            continue
        urls[doc_id] = url
        if not id_exists:
            if url_owner is None:
                out["new"].append(doc_id)
            elif int(url_owner) in claimed_ids:
                out["superseded"].append(doc_id)
                urls.pop(doc_id)
            else:
                out["url_elsewhere"].append(doc_id)
        elif not same_url:
            out["id_taken"].append(doc_id)
        elif equal and not diff:
            out["identical"].append(doc_id)
        else:
            out["changed"].append(doc_id)
    return out, urls


def _attach(conn: sqlite3.Connection, path: Path) -> None:
    """Attach a private (temp) archive file. A plain path, not a URI: URI names need SQLITE_OPEN_URI on conn."""
    conn.execute(f"ATTACH DATABASE ? AS {_q(_ATTACH_NAME)}", (str(Path(path).resolve()),))


def _detach(conn: sqlite3.Connection) -> None:
    conn.execute(f"DETACH DATABASE {_q(_ATTACH_NAME)}")


def plan_restore(
    conn: sqlite3.Connection,
    archives: Sequence[tuple[Path, ArchiveManifest]],
    *,
    embedding_model: str,
    embedding_dim: int,
    policy: str = "abort",
    allow_model_mismatch: bool = False,
) -> RestorePlan:
    """Classify every row of every (already verified) archive file against the DB of ``conn``; nothing is written.

    Files are applied newest first (source_generation, created_at, file name; descending). A row whose id or
    canonical_url is claimed by a newer file of this session is ``superseded``: the newest file wins.
    Raises RestoreConflictError for a schema mismatch, or an embedding model mismatch without allow_model_mismatch.
    """
    if policy not in RESTORE_POLICIES:
        raise ValueError(f"policy must be one of {RESTORE_POLICIES}: {policy!r}")
    if conn.in_transaction:
        raise ArchiveError("대상 연결이 트랜잭션 안에 있습니다")
    warnings: list[str] = []
    for path, manifest in archives:
        _check_restore_schema(conn, manifest, path.name)
        mismatches = _model_mismatches(manifest, embedding_model, embedding_dim)
        if mismatches:
            text = f"{path.name}: 임베딩 모델·차원이 설정({embedding_model}/{embedding_dim})과 다릅니다: " + ", ".join(
                mismatches
            )
            if not allow_model_mismatch:
                raise RestoreConflictError(text + " — --allow-model-mismatch 로 강제할 수 있습니다")
            warning = text + " — 다음 임베딩 실행이 이 글들을 다시 임베딩합니다(유료 Gemini 호출)"
            logger.warning("%s", warning)
            warnings.append(warning)

    files: list[RestoreFilePlan] = []
    claimed_ids: set[int] = set()
    claimed_urls: set[str] = set()
    for path, manifest in sorted(archives, key=_restore_sort_key, reverse=True):
        _attach(conn, path)
        try:
            rows, urls = _classify(conn, manifest, claimed_ids, claimed_urls)
        finally:
            _detach(conn)
        # Every row this file keeps (written or not) claims its id and URL against older files.
        claimed_ids.update(urls)
        claimed_urls.update(urls.values())
        files.append(RestoreFilePlan(path=path, manifest=manifest, label=path.name, policy=policy, rows=rows))
    return RestorePlan(policy=policy, files=files, warnings=warnings)


def _before_restore_step(label: str, step: str) -> None:
    """Test seam: called inside each file's write transaction before each step (contents, update, embeddings...)."""


def _apply_file(conn: sqlite3.Connection, item: RestoreFilePlan) -> None:
    arc = _q(_ATTACH_NAME)
    cols = {t: item.manifest.columns[t] for t in ARCHIVE_TABLES}
    new_json = json.dumps(item.new_ids)
    replace_json = json.dumps(item.replace_ids)
    written_json = json.dumps(item.written_ids)
    in_ids = "IN (SELECT value FROM json_each(?))"
    _attach(conn, item.path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            _before_restore_step(item.label, "contents")
            if item.new_ids:
                # contents first (foreign keys); trg_contents_ai indexes both FTS tables.
                conn.execute(
                    f"INSERT INTO main.contents ({_qcols(cols['contents'])}) "
                    f"SELECT {_qcols(cols['contents'])} FROM {arc}.contents WHERE id {in_ids} ORDER BY id",
                    (new_json,),
                )
            if item.replace_ids:
                _before_restore_step(item.label, "update")
                # Same document (same id and canonical_url): UPDATE fires trg_contents_au (FTS) and, when the body
                # changed, trg_contents_chunks_au; the embedding and chunk rows are then reloaded from the archive.
                assignments = ", ".join(f"{_q(c)} = a.{_q(c)}" for c in cols["contents"] if c != "id")
                conn.execute(
                    f"UPDATE main.contents AS t SET {assignments} FROM {arc}.contents AS a "
                    f"WHERE a.id = t.id AND t.id {in_ids}",
                    (replace_json,),
                )
                conn.execute(f"DELETE FROM main.content_embeddings WHERE content_id {in_ids}", (replace_json,))
                conn.execute(f"DELETE FROM main.content_chunks WHERE content_id {in_ids}", (replace_json,))
            _before_restore_step(item.label, "embeddings")
            for table in _EMBEDDING_TABLES:
                order = ", ".join(_q(c) for c in ARCHIVE_ORDER_BY[table])
                conn.execute(
                    f"INSERT INTO main.{table} ({_qcols(cols[table])}) SELECT {_qcols(cols[table])} "
                    f"FROM {arc}.{table} WHERE content_id {in_ids} ORDER BY {order}",
                    (written_json,),
                )
            _before_restore_step(item.label, "check")
            for table in ARCHIVE_TABLES:
                key = _q(_id_column(table))
                select = f"SELECT {_qcols(cols[table])} FROM {{schema}}.{table} WHERE {key} {in_ids}"
                for first, second in ((arc, "main"), ("main", arc)):
                    diff = conn.execute(
                        f"SELECT COUNT(*) FROM ({select.format(schema=first)} EXCEPT {select.format(schema=second)})",
                        (written_json, written_json),
                    ).fetchone()[0]
                    if diff:
                        raise ArchiveVerifyError(f"{item.label}: 쓴 행 대조 불일치 ({table} {first} 쪽에만 {diff}행)")
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        _detach(conn)


def apply_restore(conn: sqlite3.Connection, plan: RestorePlan, *, fts_optimize: bool = True) -> RestoreReport:
    """Write the planned rows: one transaction per archive file (ATTACH -> BEGIN IMMEDIATE -> write -> compare
    written rows with the archive -> COMMIT -> DETACH), then re-hash fully restored files, then FTS optimize.

    Only explicit INSERT / UPDATE statements are used on contents (no conflict-resolution clause: a replacing
    insert would leave stale rows in the external-content FTS indexes and cascade-delete embeddings).
    A failure rolls back the current file; earlier files stay committed, and re-running classifies them identical.
    """
    if plan.blocked:
        raise RestoreConflictError(
            f"충돌 {plan.blocking_rows}건(다름 {plan.total('changed')} · id 충돌 {plan.total('id_taken')} · "
            f"url 다른 id {plan.total('url_elsewhere')})이 있어 아무것도 쓰지 않았습니다 "
            "— --on-conflict skip|replace 로 다시 실행하세요"
        )
    if conn.in_transaction:
        raise ArchiveError("대상 연결이 트랜잭션 안에 있습니다")
    started = time.perf_counter()
    file_reports: list[dict[str, Any]] = []
    for item in plan.files:
        file_started = time.perf_counter()
        if item.written_ids:
            _apply_file(conn, item)
        seconds = time.perf_counter() - file_started
        report = {
            "label": item.label,
            "month": item.manifest.month,
            "new": len(item.new_ids),
            "replaced": len(item.replace_ids),
            "skipped": item.skipped,
            "superseded": len(item.rows["superseded"]),
            "seconds": round(seconds, 3),
        }
        file_reports.append(report)
        logger.info(
            "Restored archive %s: new=%d, replaced=%d, skipped=%d, superseded=%d (%.2fs)",
            item.label,
            report["new"],
            report["replaced"],
            report["skipped"],
            report["superseded"],
            seconds,
        )

    checked: list[str] = []
    not_checked: list[str] = []
    for item in plan.files:
        if not item.hash_checkable:
            not_checked.append(item.label)
            continue
        ids = sorted(i for cls in ("new", "identical", "changed") for i in item.rows[cls])
        table_hashes = compute_hashes(
            conn, item.manifest.columns, content_ids_sql="SELECT value FROM json_each(?)", params=(json.dumps(ids),)
        )
        if manifest_hashes(table_hashes) != item.manifest.hashes:
            raise ArchiveVerifyError(f"{item.label}: 복원 뒤 대상 DB 의 해시가 명세와 다릅니다")
        checked.append(item.label)

    written = plan.write_rows
    fts_seconds: float | None = None
    if written:
        if fts_optimize:
            fts_started = time.perf_counter()
            optimize_fts(conn)
            conn.commit()
            fts_seconds = time.perf_counter() - fts_started
        checkpoint_truncate(conn)
    return RestoreReport(
        files=file_reports,
        written_rows=written,
        new_rows=plan.new_rows,
        replaced_rows=plan.replace_rows,
        seconds=time.perf_counter() - started,
        fts_optimize_seconds=fts_seconds,
        hash_checked=checked,
        hash_not_checked=not_checked,
    )
