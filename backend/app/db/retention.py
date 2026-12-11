"""Retention roll of the search DB (I5-6): the floor date, its state table and the archive-then-delete roll.

Documents whose ``published_date`` is earlier than the floor (``retention_state.floor_date``, the first day of a
month) are removed from the DB, one month per transaction, only after the month was found in a re-downloaded and
verified I5-5 archive object with the same content_sha256 (R1, R2). Sync never inserts a new document below the floor
(R8). Invariants R1 ~ R13 and the step table are in doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md §5.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from app.db.archive import parse_month
from app.db.connection import SCHEMA_PATH

logger = logging.getLogger(__name__)

STATE_TABLE = "retention_state"
MANIFEST_TABLE = "archive_manifest"
MARKS_TABLE = "local_db_marks"
MARK_LOCAL_ROLL = "retention_local_roll"
MARK_ARCHIVE_RESTORE = "archive_restore"

_FLOOR_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-01$")


class RetentionError(RuntimeError):
    """Retention roll failed or was refused. Deliberately not a ValueError (the API maps each case itself)."""


class RetentionDisabledError(RetentionError):
    """RETENTION_ENABLED=false (or a storage mode the roll does not run in)."""


class RetentionFloorError(ValueError):
    """A requested floor breaks a rule (not the first day of a month, later than computed, earlier than stored)."""


# ---------------------------------------------------------------------------------------------
# Floor
# ---------------------------------------------------------------------------------------------


def utc_today() -> dt.date:
    """Today's UTC date (the roll and I5-5 judge months by UTC; a test seam)."""
    return dt.datetime.now(dt.timezone.utc).date()


def compute_floor(today: dt.date, retention_months: int) -> str:
    """First day of the month ``retention_months`` months before the month of ``today`` (``YYYY-MM-01``).

    2026-12-11 with 12 months -> ``2025-12-01``; 2027-01-01 -> ``2026-01-01``.
    """
    if isinstance(retention_months, bool) or not isinstance(retention_months, int) or retention_months < 1:
        raise ValueError(f"retention_months must be a positive integer: {retention_months!r}")
    total = today.year * 12 + (today.month - 1) - retention_months
    if total < 0:
        raise ValueError(f"floor before year 0: {today} - {retention_months} months")
    return f"{total // 12:04d}-{total % 12 + 1:02d}-01"


def parse_floor(text: str) -> str:
    """Validate ``YYYY-MM-01`` (RetentionFloorError otherwise)."""
    value = (text or "").strip()
    if not _FLOOR_RE.match(value):
        raise RetentionFloorError(f"하한일은 어떤 달의 1일(YYYY-MM-01)이어야 합니다: {text!r}")
    return value


def floor_month(floor: str) -> str:
    """``YYYY-MM`` of a floor date: months strictly before it are below the floor."""
    return parse_month(parse_floor(floor)[:7])


# ---------------------------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RetentionState:
    floor_date: str
    retention_months: int
    updated_at: str
    last_roll_id: str | None
    last_roll_at: str | None
    last_roll_summary: str


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM main.sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
    return row is not None


def read_state(conn: sqlite3.Connection) -> RetentionState | None:
    """The retention_state row, or None when the table or the row does not exist (nothing is written).

    Only a missing table means "no floor"; any other SQLite error propagates, so a transient failure never
    silently switches the sync floor check off.
    """
    if not _table_exists(conn, STATE_TABLE):
        return None
    row = conn.execute(
        "SELECT floor_date, retention_months, updated_at, last_roll_id, last_roll_at, last_roll_summary "
        f"FROM main.{STATE_TABLE} WHERE id = 1"
    ).fetchone()
    if row is None:
        return None
    return RetentionState(
        floor_date=str(row[0]),
        retention_months=int(row[1]),
        updated_at=str(row[2]),
        last_roll_id=row[3],
        last_roll_at=row[4],
        last_roll_summary=str(row[5]),
    )


def read_floor(conn: sqlite3.Connection, *, enabled: bool = True) -> str | None:
    """Floor the sync checks new documents against (R8), or None: no table / no row / RETENTION_ENABLED=false (R9)."""
    if not enabled:
        return None
    state = read_state(conn)
    return None if state is None else state.floor_date


def _marks_ddl() -> str:
    """CREATE TABLE statement of local_db_marks, taken from schema.sql (single source of truth)."""
    match = re.search(
        rf"CREATE TABLE IF NOT EXISTS {MARKS_TABLE} \(.*?\);",
        SCHEMA_PATH.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    if match is None:  # pragma: no cover - schema.sql always has it
        raise RuntimeError(f"schema.sql has no {MARKS_TABLE} table")
    return match.group(0)


def mark_local_db(conn: sqlite3.Connection, kind: str, detail: str = "") -> None:
    """Record (and commit) that this DB was changed by a local-only tool, so upload_snapshot refuses it (5.9).

    Creates the table first when the DB predates it. The caller's connection must not be inside a transaction.
    """
    if kind not in (MARK_LOCAL_ROLL, MARK_ARCHIVE_RESTORE):
        raise ValueError(f"unknown local DB mark: {kind!r}")
    if conn.in_transaction:
        raise RetentionError("연결이 트랜잭션 안에 있습니다 (표시를 쓰지 않습니다)")
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(_marks_ddl())
        conn.execute(
            f"INSERT INTO main.{MARKS_TABLE} (kind, created_at, detail) VALUES (?, ?, ?) "
            "ON CONFLICT(kind) DO UPDATE SET created_at = excluded.created_at, detail = excluded.detail",
            (kind, _now_iso(), detail),
        )
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def state_summary(state: RetentionState | None) -> dict[str, Any] | None:
    """``{floor_date, retention_months, last_roll_at}`` for /stats (None without a floor)."""
    if state is None:
        return None
    return {
        "floor_date": state.floor_date,
        "retention_months": state.retention_months,
        "last_roll_at": state.last_roll_at,
    }
