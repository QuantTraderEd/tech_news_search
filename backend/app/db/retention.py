"""Retention roll of the search DB (I5-6): the floor date, its state table and the archive-then-delete roll.

Documents whose ``published_date`` is earlier than the floor (``retention_state.floor_date``, the first day of a
month) are removed from the DB, one month per transaction, only after the month was found in a re-downloaded and
verified I5-5 archive object with the same content_sha256 (R1, R2). Sync never inserts a new document below the floor
(R8). Invariants R1 ~ R13 and the step table are in doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md §5.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.db.archive import (
    _WELL_FORMED_DATE_SQL,
    ArchiveError,
    ArchiveStore,
    ArchiveVerifyError,
    RemotePart,
    VerifiedPart,
    compress_archive,
    default_created_by,
    export_month,
    is_month_closed,
    malformed_date_count,
    month_counts,
    month_digest,
    next_month,
    object_name,
    parse_month,
)
from app.db.connection import SCHEMA_PATH, optimize_fts

logger = logging.getLogger(__name__)

STATE_TABLE = "retention_state"
MANIFEST_TABLE = "archive_manifest"
MARKS_TABLE = "local_db_marks"
MARK_LOCAL_ROLL = "retention_local_roll"
MARK_ARCHIVE_RESTORE = "archive_restore"
# RollReport.snapshot_action when the FTS optimize failed after a commit: the snapshot was not uploaded on purpose.
SNAPSHOT_SKIPPED_FTS_FAILURE = "skipped_fts_failure"

_FLOOR_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-01$")


class RetentionError(RuntimeError):
    """Retention roll failed or was refused. Deliberately not a ValueError (the API maps each case itself)."""


class RetentionDisabledError(RetentionError):
    """RETENTION_ENABLED=false (or a storage mode the roll does not run in)."""


class RetentionFloorError(ValueError):
    """A requested floor breaks a rule (not the first day of a month, later than computed, earlier than stored)."""


class RetentionUnavailableError(RetentionError):
    """The roll cannot establish its base (bucket, snapshot generation, DB file): nothing was changed (HTTP 503)."""


class RetentionPlanChangedError(RetentionError):
    """The plan at execution differs from the preview values the caller sent (HTTP 409 plan_changed)."""

    def __init__(self, message: str, *, expected: dict[str, Any], actual: dict[str, Any]) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(message)


class RetentionConflictError(RetentionError):
    """The first month to roll has an object of the same name with other content (same generation): nothing done."""


class RetentionChangedError(RetentionError):
    """The DB month differs from the planned / verified content_sha256 (R2): that month is not deleted."""


class RetentionRequestError(ValueError):
    """An execution request without the preview values (expected_floor, expected_rows): HTTP 422."""


class RetentionBusyError(RetentionError):
    """An unfinalized paged sync session holds the DB (HTTP 409): roll after it is finalized."""


class RetentionMonthError(RetentionError):
    """The first month failed before anything was committed (API: 502 storage, 409 content, 500 otherwise)."""

    def __init__(self, report: RollReport) -> None:
        self.report = report
        stopped = report.stopped or {}
        super().__init__(
            f"{stopped.get('month') or '-'} ({stopped.get('step')}) 에서 멈췄습니다: {stopped.get('error')} "
            "— 아무것도 지우지 않았습니다"
        )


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


# ---------------------------------------------------------------------------------------------
# Plan (read only)
# ---------------------------------------------------------------------------------------------

# Measured compressed archive size per document (26.1 MB / 10,920 and 10.2 MB / 4,589 rows, plan 5.8): an estimate.
ESTIMATED_BYTES_PER_ROW = 2400
ACTIONS = ("verify_existing", "upload_new", "conflict")
DEFAULT_MAX_MONTHS = 12
DEFAULT_TIME_BUDGET_SEC = 300.0
WIDENED_WARNING = "보관 기간을 늘려도 이미 지운 달은 돌아오지 않습니다(운영 복원 절차 필요)"


@dataclass
class MonthPlan:
    """One month below the floor: its current rows and which archive object will justify deleting them."""

    month: str
    contents: int
    embeddings: int
    chunks: int
    content_sha256: str
    selection: str  # month | subset (a month already below the stored floor: late arrivals, R5)
    action: str  # verify_existing | upload_new | conflict
    object_name: str
    existing_objects: int
    ids: list[int] = field(repr=False, default_factory=list)

    @property
    def estimated_bytes(self) -> int | None:
        return self.contents * ESTIMATED_BYTES_PER_ROW if self.action == "upload_new" else None


@dataclass
class RollPlan:
    today: dt.date
    retention_months: int
    stored_floor: str | None
    computed_floor: str
    target_floor: str
    floor_after: str  # floor once every planned month is rolled: MAX(stored, target) (R3)
    source_generation: int
    prefix: str
    months: list[MonthPlan]
    malformed_dates: int
    warnings: list[str]
    parts: list[RemotePart]

    @property
    def total_rows(self) -> int:
        return sum(m.contents for m in self.months)

    @property
    def floor_changes(self) -> bool:
        return self.stored_floor is None or self.floor_after > self.stored_floor

    @property
    def is_noop(self) -> bool:
        return not self.months and not self.floor_changes

    def relative_name(self, name: str) -> str:
        return name[len(self.prefix) + 1 :] if name.startswith(self.prefix + "/") else name


def _require_idle(conn: sqlite3.Connection, what: str) -> None:
    """Network calls never run inside a write (or read) transaction of the roll connection (supplement 4)."""
    if conn.in_transaction:
        raise RetentionError(f"{what}: 롤링 연결이 트랜잭션 안에 있습니다 (저장소 호출을 하지 않습니다)")


def _positive_generation(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def plan_roll(
    conn: sqlite3.Connection,
    store: ArchiveStore,
    *,
    today: dt.date,
    retention_months: int,
    source_generation: int,
    floor: str | None = None,
) -> RollPlan:
    """Plan the roll without writing anything (step 3): floors, months below the new floor, their hashes and objects.

    The archive listing is fetched first, outside any transaction; every DB read then runs in one read transaction
    (``BEGIN`` ... ``ROLLBACK``), so the month hashes, counts and the stored floor come from one snapshot.
    """
    _require_idle(conn, "plan")
    if not _positive_generation(source_generation):
        raise RetentionUnavailableError(f"스냅샷 generation 이 양의 정수가 아닙니다: {source_generation!r}")
    computed = compute_floor(today, retention_months)
    requested = None if floor is None else parse_floor(floor)
    parts = store.list_parts()
    by_month: dict[str, list[RemotePart]] = {}
    for part in parts:
        by_month.setdefault(part.month, []).append(part)

    conn.execute("BEGIN")
    try:
        state = read_state(conn)
        stored = None if state is None else state.floor_date
        warnings: list[str] = []
        if requested is not None:
            if requested > computed:
                raise RetentionFloorError(
                    f"요청한 하한일 {requested} 이 보관 기간({retention_months}개월)으로 계산한 하한일 {computed} 보다 늦습니다"
                )
            if stored is not None and requested < stored:
                raise RetentionFloorError(f"요청한 하한일 {requested} 이 저장된 하한일 {stored} 보다 이릅니다")
            target = requested
        else:
            target = computed
            if stored is not None and computed < stored:
                warnings.append(f"{WIDENED_WARNING}: 저장된 하한일 {stored}, 계산한 하한일 {computed}")
        floor_after = target if stored is None else max(stored, target)
        malformed = malformed_date_count(conn)
        if malformed:
            warnings.append(f"published_date 가 YYYY-MM-DD 가 아닌 글 {malformed:,}건은 어느 달에도 들지 않아 지우지 않습니다")
        months: list[MonthPlan] = []
        for month in sorted(m for m in month_counts(conn) if m < floor_after[:7]):
            sha, counts, ids = month_digest(conn, month)
            if not ids:  # pragma: no cover - month_counts only lists months with rows
                continue
            existing = by_month.get(month, [])
            name = object_name(store.prefix, month, source_generation)
            same = [p for p in existing if (p.metadata or {}).get("content-sha256") == sha]
            if same:
                action, obj = "verify_existing", max(same, key=lambda p: (p.source_generation, p.name)).name
            elif any(p.name == name for p in existing):
                action, obj = "conflict", name
            else:
                action, obj = "upload_new", name
            months.append(
                MonthPlan(
                    month=month,
                    contents=counts["contents"],
                    embeddings=counts["content_embeddings"],
                    chunks=counts["content_chunks"],
                    content_sha256=sha,
                    selection="subset" if stored is not None and month < stored[:7] else "month",
                    action=action,
                    object_name=obj,
                    existing_objects=len(existing),
                    ids=ids,
                )
            )
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
    return RollPlan(
        today=today,
        retention_months=retention_months,
        stored_floor=stored,
        computed_floor=computed,
        target_floor=target,
        floor_after=floor_after,
        source_generation=source_generation,
        prefix=store.prefix,
        months=months,
        malformed_dates=malformed,
        warnings=warnings,
        parts=parts,
    )


def check_expected(plan: RollPlan, expected_floor: str | None, expected_rows: int | None) -> None:
    """Execution must match the preview the caller saw (floor and rows); otherwise nothing is done (409)."""
    expected = {"floor": expected_floor, "rows": expected_rows}
    actual = {"floor": plan.floor_after, "rows": plan.total_rows}
    if expected_floor is None or expected_rows is None:
        raise RetentionPlanChangedError(
            "실행 요청에는 미리보기의 expected_floor·expected_rows 가 필요합니다", expected=expected, actual=actual
        )
    if expected != actual:
        raise RetentionPlanChangedError(
            f"미리보기 뒤 계획이 바뀌었습니다: 미리보기 하한일 {expected_floor}·{expected_rows:,}건, "
            f"지금 {plan.floor_after}·{plan.total_rows:,}건 — 미리보기를 다시 받으세요",
            expected=expected,
            actual=actual,
        )


# ---------------------------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------------------------


def _before_step(step: str, month: str | None) -> None:
    """Test seam: called before / between the roll steps (failure injection, concurrent changes)."""


@dataclass
class MonthOutcome:
    month: str
    action: str
    object_name: str
    deleted: int = 0
    seconds: float = 0.0
    upload_action: str | None = None  # uploaded | already_present (upload_new only)


@dataclass
class RollReport:
    roll_id: str
    plan: RollPlan
    status: str = "completed"  # completed | partial | stopped | noop
    outcomes: dict[str, MonthOutcome] = field(default_factory=dict)
    deleted_count: int = 0
    uploaded_objects: int = 0
    verified_objects: int = 0
    has_more_months: bool = False
    remaining_months: list[str] = field(default_factory=list)
    stopped: dict[str, str] | None = None
    stopped_exception: BaseException | None = field(default=None, repr=False)
    fts_optimized: bool = False
    snapshot_action: str | None = None
    snapshot_generation: int | None = None
    floor_after: str | None = None
    committed: bool = False
    warnings: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0


def _count_below(conn: sqlite3.Connection, floor: str) -> int:
    row = conn.execute(
        f"SELECT COUNT(*) FROM main.contents WHERE {_WELL_FORMED_DATE_SQL} AND published_date < ?", (floor,)
    ).fetchone()
    return int(row[0])


def _raise_floor(conn: sqlite3.Connection, floor: str, retention_months: int) -> None:
    """Write the floor inside the caller's transaction: MAX(stored, new) so it never goes down (R3)."""
    conn.execute(
        f"INSERT INTO main.{STATE_TABLE} (id, floor_date, retention_months, updated_at) VALUES (1, ?, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET floor_date = MAX(floor_date, excluded.floor_date), "
        "retention_months = excluded.retention_months, updated_at = excluded.updated_at",
        (parse_floor(floor), retention_months, _now_iso()),
    )


def _record_object(
    conn: sqlite3.Connection, verified: VerifiedPart, *, origin: str, deleted: int, roll_id: str
) -> None:
    manifest = verified.manifest
    now = _now_iso()
    conn.execute(
        f"INSERT INTO main.{MANIFEST_TABLE} (object_name, month, source_generation, object_generation, selection, "
        "contents_count, embeddings_count, chunks_count, content_sha256, size_bytes, origin, verified_at, "
        "deleted_count, deleted_at, roll_id, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(object_name) DO UPDATE SET origin = excluded.origin, verified_at = excluded.verified_at, "
        f"deleted_count = {MANIFEST_TABLE}.deleted_count + excluded.deleted_count, deleted_at = excluded.deleted_at, "
        "roll_id = excluded.roll_id, object_generation = excluded.object_generation",
        (
            verified.name,
            manifest.month,
            manifest.source_generation,
            verified.object_generation,
            manifest.selection_kind,
            manifest.counts["contents"],
            manifest.counts["content_embeddings"],
            manifest.counts["content_chunks"],
            manifest.content_sha256,
            verified.size,
            origin,
            now,
            deleted,
            now,
            roll_id,
            now,
        ),
    )


def _record_listed(conn: sqlite3.Connection, parts: list[RemotePart]) -> None:
    now = _now_iso()
    for part in parts:
        meta = part.metadata or {}
        try:
            counts = [int(meta.get(k, 0)) for k in ("contents", "content-embeddings", "content-chunks")]
        except (TypeError, ValueError):
            counts = [0, 0, 0]
        selection = meta.get("selection") if meta.get("selection") in ("month", "subset") else "month"
        conn.execute(
            f"INSERT OR IGNORE INTO main.{MANIFEST_TABLE} (object_name, month, source_generation, object_generation, "
            "selection, contents_count, embeddings_count, chunks_count, content_sha256, size_bytes, origin, "
            "recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'listed', ?)",
            (
                part.name,
                part.month,
                part.source_generation,
                part.object_generation,
                selection,
                *counts,
                str(meta.get("content-sha256", "")),
                part.size,
                now,
            ),
        )


def _rollback(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        conn.execute("ROLLBACK")


def is_storage_error(exc: BaseException | None) -> bool:
    """GCS / network failures (mapped to HTTP 502 when nothing was committed)."""
    if exc is None:
        return False
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        from google.api_core.exceptions import GoogleAPIError
        from google.auth.exceptions import GoogleAuthError
    except ImportError:  # pragma: no cover - shipped with google-cloud-storage
        return False
    if isinstance(exc, (GoogleAPIError, GoogleAuthError)):
        return True
    try:
        from requests.exceptions import RequestException
    except ImportError:  # pragma: no cover
        return False
    return isinstance(exc, RequestException)


class _Roller:
    """One execute_roll call (steps 4 ~ 7 of plan 5.5)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        store: ArchiveStore,
        plan: RollPlan,
        *,
        work_dir: Path,
        source_blob: str | None,
        roll_id: str,
        on_commit: Callable[[], None] | None,
    ) -> None:
        self.conn = conn
        self.store = store
        self.plan = plan
        self.work_dir = work_dir
        self.source_blob = source_blob
        self.report = RollReport(roll_id=roll_id, plan=plan)
        self._on_commit = on_commit

    def _committed(self) -> None:
        self.report.committed = True
        if self._on_commit is not None:
            self._on_commit()

    # -- 4a / 4b: an archive object that holds exactly the month's current rows, re-downloaded and verified
    def verified_object(self, month: MonthPlan, outcome: MonthOutcome) -> tuple[VerifiedPart, str]:
        conn, plan = self.conn, self.plan
        if month.action == "verify_existing":
            _before_step("verify", month.month)
            _require_idle(conn, "verify_part")
            verified = self.store.verify_part(month.object_name, self.work_dir)
            if verified.manifest.month != month.month or verified.manifest.content_sha256 != month.content_sha256:
                raise ArchiveVerifyError(f"{month.object_name}: 다시 받은 객체가 계획한 달 내용과 다릅니다")
            return verified, "roll_verified"

        raw = self.work_dir / f"{month.month}.sqlite"
        zst = self.work_dir / f"{month.month}.sqlite.zst"
        try:
            _before_step("export", month.month)
            manifest = export_month(
                conn,
                month.month,
                raw,
                source_generation=plan.source_generation,
                source_blob=self.source_blob,
                content_ids=month.ids if month.selection == "subset" else None,
                month_closed=is_month_closed(month.month, today=plan.today),
                created_by={**default_created_by(), "tool": "retention-roll", "roll_id": self.report.roll_id},
            )
            if manifest.content_sha256 != month.content_sha256:
                raise RetentionChangedError(f"{month.month}: 계획 뒤 그 달 글이 바뀌었습니다 (내보낸 해시가 다름)")
            _before_step("after_export", month.month)
            compress_archive(raw, zst)
            raw.unlink()
            _require_idle(conn, "upload_part")
            uploaded = self.store.upload_part(zst, manifest)
            zst.unlink()
            if uploaded.name != month.object_name:  # pragma: no cover - same naming rule on both sides
                raise ArchiveError(f"올린 객체 이름 {uploaded.name} != 계획 {month.object_name}")
            outcome.upload_action = uploaded.action
            if uploaded.action == "uploaded":
                self.report.uploaded_objects += 1
            _before_step("after_upload", month.month)
            _require_idle(conn, "verify_part")
            verified = self.store.verify_part(month.object_name, self.work_dir, expected=manifest)
        finally:
            raw.unlink(missing_ok=True)
            zst.unlink(missing_ok=True)
        return verified, "roll_upload"

    # -- 4c: one transaction per month
    def delete_month(self, month: MonthPlan, verified: VerifiedPart, origin: str) -> int:
        conn, plan = self.conn, self.plan
        conn.execute("BEGIN IMMEDIATE")
        try:
            if int(conn.execute("PRAGMA foreign_keys").fetchone()[0]) != 1:
                raise RetentionError("PRAGMA foreign_keys 가 꺼져 있어 임베딩·청크가 지워지지 않습니다")
            sha, _counts, ids = month_digest(conn, month.month)
            if sha != verified.manifest.content_sha256:  # R2
                raise RetentionChangedError(
                    f"{month.month}: 검증한 객체 뒤 그 달 글이 바뀌어 지우지 않았습니다 (다시 해시한 값이 다름)"
                )
            _before_step("in_delete_txn", month.month)
            ids_json = json.dumps(ids)
            deleted = conn.execute(
                "DELETE FROM main.contents WHERE id IN (SELECT value FROM json_each(?))", (ids_json,)
            ).rowcount
            if deleted != len(ids):
                raise RetentionError(f"{month.month}: 지운 글 {deleted}건 != 대상 {len(ids)}건")
            if month_digest(conn, month.month)[2]:
                raise RetentionError(f"{month.month}: 지운 뒤에도 그 달 글이 남았습니다")
            orphans = conn.execute(
                "SELECT (SELECT COUNT(*) FROM main.content_embeddings WHERE content_id IN "
                "(SELECT value FROM json_each(?))) + (SELECT COUNT(*) FROM main.content_chunks WHERE content_id IN "
                "(SELECT value FROM json_each(?)))",
                (ids_json, ids_json),
            ).fetchone()[0]
            if orphans:
                raise RetentionError(f"{month.month}: 지운 글의 임베딩·청크 {orphans}행이 남았습니다")
            state = read_state(conn)
            candidate = min(plan.floor_after, f"{next_month(month.month)}-01")
            if state is None or candidate > state.floor_date:  # R4: raise only over an empty range
                below = _count_below(conn, candidate)
                if below:
                    raise RetentionError(f"하한일 {candidate} 아래에 글 {below}건이 남아 하한일을 올리지 않았습니다")
                _raise_floor(conn, candidate, plan.retention_months)
            _record_object(conn, verified, origin=origin, deleted=deleted, roll_id=self.report.roll_id)
            conn.execute("COMMIT")
        except BaseException:
            _rollback(conn)
            raise
        self._committed()
        return deleted

    # -- 5: final floor and bookkeeping
    def finalize(self, *, completed: bool) -> None:
        conn, plan, report = self.conn, self.plan, self.report
        _before_step("finalize", None)
        _require_idle(conn, "list_parts")
        parts = self.store.list_parts()
        summary = {
            "roll_id": report.roll_id,
            "status": "completed" if completed else ("partial" if report.has_more_months else "stopped"),
            "deleted": report.deleted_count,
            "months": [o.month for o in report.outcomes.values()],
            "objects": [plan.relative_name(o.object_name) for o in report.outcomes.values()],
            "floor_before": plan.stored_floor,
            "target_floor": plan.floor_after,
        }
        conn.execute("BEGIN IMMEDIATE")
        try:
            state = read_state(conn)
            if completed and (state is None or plan.floor_after > state.floor_date):
                below = _count_below(conn, plan.floor_after)  # R4
                if below:
                    raise RetentionError(f"하한일 {plan.floor_after} 아래에 글 {below}건이 남아 하한일을 올리지 않았습니다")
                _raise_floor(conn, plan.floor_after, plan.retention_months)
            state = read_state(conn)
            if state is not None:
                summary["floor_after"] = state.floor_date
                conn.execute(
                    f"UPDATE main.{STATE_TABLE} SET last_roll_id = ?, last_roll_at = ?, last_roll_summary = ? "
                    "WHERE id = 1",
                    (report.roll_id, _now_iso(), json.dumps(summary, ensure_ascii=False, sort_keys=True)),
                )
            _record_listed(conn, parts)
            conn.execute("COMMIT")
        except BaseException:
            _rollback(conn)
            raise
        self._committed()

    def stop(self, step: str, month: str | None, exc: BaseException) -> None:
        self.report.stopped = {"month": month or "", "step": step, "error": f"{type(exc).__name__}: {exc}"}
        self.report.stopped_exception = exc
        logger.error("Retention roll %s stopped at %s (%s): %s", self.report.roll_id, month or "-", step, exc)


def execute_roll(
    conn: sqlite3.Connection,
    store: ArchiveStore,
    plan: RollPlan,
    *,
    work_parent: Path,
    source_blob: str | None,
    max_months: int = DEFAULT_MAX_MONTHS,
    time_budget_sec: float = DEFAULT_TIME_BUDGET_SEC,
    clock: Callable[[], float] = time.monotonic,
    upload_snapshot: Callable[[], Any] | None = None,
    force_snapshot_upload: bool = False,
    roll_id: str | None = None,
    on_commit: Callable[[], None] | None = None,
) -> RollReport:
    """Roll the planned months (steps 4 ~ 7), oldest first, one delete transaction per month.

    Each month: an archive object holding exactly its current rows is found (verify_existing) or created
    (upload_new), re-downloaded and verified; then one ``BEGIN IMMEDIATE`` transaction re-hashes the month, deletes
    exactly those ids only if the hash equals the verified object's (R1, R2), and raises the floor to the next month
    (R3, R4). A failing month stops the roll there (``status="stopped"``); months committed before it stay committed
    and are uploaded with the snapshot (R12). The work folder never outlives the call.

    ``upload_snapshot`` (API: SnapshotManager.upload_snapshot(run_optimize=False)) runs when something was committed
    or ``force_snapshot_upload``; SnapshotConflictError (412) propagates. The local CLI passes None (R13).
    A failing FTS optimize after a commit stops the call (``stopped.step="fts_optimize"``) with the report kept and
    the snapshot not uploaded (``snapshot_action="skipped_fts_failure"``); a later ``force_snapshot_upload`` call
    (plan noop) uploads without retrying the optimize.
    """
    if conn.in_transaction:
        raise RetentionError("롤링 연결이 트랜잭션 안에 있습니다")
    if not _positive_generation(plan.source_generation):
        raise RetentionUnavailableError(f"스냅샷 generation 이 양의 정수가 아닙니다: {plan.source_generation!r}")
    roll_id = roll_id or uuid.uuid4().hex[:12]
    started_perf = time.perf_counter()
    started = clock()
    work_dir = Path(tempfile.mkdtemp(dir=work_parent, prefix=".retention_"))
    roller = _Roller(
        conn, store, plan, work_dir=work_dir, source_blob=source_blob, roll_id=roll_id, on_commit=on_commit
    )
    report = roller.report
    report.warnings = list(plan.warnings)
    logger.info(
        "Retention roll %s: floor %s -> %s, %d months, %d rows, base generation %s",
        roll_id,
        plan.stored_floor,
        plan.floor_after,
        len(plan.months),
        plan.total_rows,
        plan.source_generation,
    )
    try:
        if plan.months and plan.months[0].action == "conflict":
            raise RetentionConflictError(
                f"{plan.relative_name(plan.months[0].object_name)}: 같은 generation 의 같은 이름 객체가 다른 내용으로 "
                "있습니다 — 다음 동기화로 스냅샷 generation 이 바뀐 뒤 다시 실행하세요"
            )
        for month in plan.months:
            if len(report.outcomes) >= max_months or clock() - started >= time_budget_sec:
                report.has_more_months = True
                break
            if month.action == "conflict":
                roller.stop(
                    "plan",
                    month.month,
                    ArchiveError(f"{plan.relative_name(month.object_name)}: 같은 이름 객체가 다른 내용으로 있습니다"),
                )
                break
            outcome = MonthOutcome(month=month.month, action=month.action, object_name=month.object_name)
            month_started = time.perf_counter()
            step = "verify" if month.action == "verify_existing" else "export"
            try:
                verified, origin = roller.verified_object(month, outcome)
                report.verified_objects += 1
                step = "after_verify"
                _before_step("after_verify", month.month)
                step = "delete"
                outcome.deleted = roller.delete_month(month, verified, origin)
                outcome.seconds = round(time.perf_counter() - month_started, 3)
                report.outcomes[month.month] = outcome
                report.deleted_count += outcome.deleted
                logger.info(
                    "Retention roll %s: %s %s %s, deleted %d (%.2fs)",
                    roll_id,
                    month.month,
                    month.action,
                    plan.relative_name(month.object_name),
                    outcome.deleted,
                    outcome.seconds,
                )
                step = "after_month"
                _before_step("after_month", month.month)
            except Exception as exc:  # noqa: BLE001 - every month failure stops the roll at that month
                roller.stop(step, month.month, exc)
                break
        report.remaining_months = [m.month for m in plan.months if m.month not in report.outcomes]
        completed = report.stopped is None and not report.has_more_months
        if report.committed or (completed and plan.floor_changes):
            try:
                roller.finalize(completed=completed)
            except Exception as exc:  # noqa: BLE001 - the committed months stay valid (R12)
                if report.stopped is None:
                    roller.stop("finalize", None, exc)
        fts_failed = False
        if report.deleted_count:
            try:
                _before_step("fts_optimize", None)
                optimize_fts(conn)
                conn.commit()
            except Exception as exc:  # noqa: BLE001 - the months are committed and valid (R12): keep the report
                _rollback(conn)
                fts_failed = True
                if report.stopped is None:
                    roller.stop("fts_optimize", None, exc)
                if upload_snapshot is None:
                    report.warnings.append(
                        f"FTS 정리 실패({type(exc).__name__}: {exc}): 삭제와 하한일은 커밋되었고 검색 결과는 맞습니다"
                    )
                else:
                    # Unexpected failure after the commits: do not upload in this call (conservative). The
                    # recovery is an explicit force_snapshot_upload, which does not retry the FTS optimize.
                    report.snapshot_action = SNAPSHOT_SKIPPED_FTS_FAILURE
                    report.warnings.append(
                        f"FTS 정리 실패({type(exc).__name__}: {exc}): 삭제와 하한일은 커밋되었고 검색 결과는 맞지만 "
                        "이번 호출은 스냅샷을 올리지 않았습니다. scripts/retention_prod.sh --upload-snapshot "
                        "(force_snapshot_upload=true)으로 올리거나 다음 동기화가 올립니다. 그 전에 인스턴스가 다시 "
                        "시작하면 롤링 전 스냅샷으로 돌아갑니다(다시 롤링하면 검증만 하고 지움)"
                    )
            else:
                report.fts_optimized = True
        if not fts_failed and upload_snapshot is not None and (report.committed or force_snapshot_upload):
            _before_step("snapshot_upload", None)
            _require_idle(conn, "upload_snapshot")
            try:
                status = upload_snapshot()
            except Exception as exc:
                from app.db.snapshot import SnapshotConflictError

                if isinstance(exc, SnapshotConflictError) or not report.committed:
                    raise
                report.snapshot_action = "failed"
                if report.stopped is None:
                    roller.stop("snapshot_upload", None, exc)
                report.warnings.append(
                    f"스냅샷 업로드 실패({type(exc).__name__}: {exc}): scripts/retention_prod.sh --upload-snapshot "
                    "(force_snapshot_upload=true)으로 다시 부르거나 "
                    "다음 동기화가 올립니다. 그 전에 인스턴스가 다시 시작하면 롤링 전 스냅샷으로 돌아갑니다"
                )
            else:
                report.snapshot_action = getattr(status, "action", None)
                report.snapshot_generation = getattr(status, "generation", None)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    state = read_state(conn)
    report.floor_after = None if state is None else state.floor_date
    if report.stopped is not None:
        report.status = "stopped"
    elif report.has_more_months:
        report.status = "partial"
    elif plan.is_noop:
        report.status = "noop"
    else:
        report.status = "completed"
    report.elapsed_ms = round((time.perf_counter() - started_perf) * 1000.0, 1)
    logger.info(
        "Retention roll %s %s: deleted %d, uploaded %d, verified %d, floor %s, snapshot %s (%s)",
        roll_id,
        report.status,
        report.deleted_count,
        report.uploaded_objects,
        report.verified_objects,
        report.floor_after,
        report.snapshot_action,
        report.snapshot_generation,
    )
    return report


def month_rows(plan: RollPlan, report: RollReport | None = None) -> list[dict[str, Any]]:
    """Per-month response rows (plan values plus what the execution did)."""
    rows = []
    for m in plan.months:
        outcome = None if report is None else report.outcomes.get(m.month)
        rows.append(
            {
                "month": m.month,
                "contents": m.contents,
                "embeddings": m.embeddings,
                "chunks": m.chunks,
                "selection": m.selection,
                "action": m.action,
                "object": plan.relative_name(m.object_name),
                "existing_objects": m.existing_objects,
                "estimated_bytes": m.estimated_bytes,
                "content_sha256": m.content_sha256,
                "deleted": None if outcome is None else outcome.deleted,
                "seconds": None if outcome is None else outcome.seconds,
                "upload_action": None if outcome is None else outcome.upload_action,
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------
# API orchestration (steps 0 ~ 8 of plan 5.5; the route maps the exceptions to status codes)
# ---------------------------------------------------------------------------------------------


@dataclass
class RollRequest:
    dry_run: bool = True
    floor: str | None = None
    expected_floor: str | None = None
    expected_rows: int | None = None
    max_months: int = DEFAULT_MAX_MONTHS
    time_budget_sec: float = DEFAULT_TIME_BUDGET_SEC
    force_snapshot_upload: bool = False


def _check_service(settings: Any) -> None:
    if not settings.retention_enabled:
        raise RetentionDisabledError("RETENTION_ENABLED=false 입니다: 보관 기간 롤링을 하지 않습니다")
    if not settings.is_cloud_run_snapshot_mode:
        raise RetentionUnavailableError(
            "보관 기간 롤링 API 는 STORAGE_MODE=cloud_run_snapshot 에서만 씁니다 (로컬 DB 는 retention_cli)"
        )
    if not str(settings.gcs_bucket_name or "").strip():
        raise RetentionUnavailableError("GCS_BUCKET_NAME 이 설정되지 않았습니다")


def is_content_failure(exc: BaseException | None) -> bool:
    from app.db.archive import ArchiveObjectConflictError

    return isinstance(exc, (RetentionChangedError, ArchiveObjectConflictError, ArchiveVerifyError))


def run_roll_request(
    settings: Any,
    storage_client: Any,
    req: RollRequest,
    *,
    plan_store: Any | None = None,
    release_db_handles: Callable[[], None] | None = None,
    on_commit: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """POST /api/v1/retention/roll body, run under sync_lock in a worker thread.

    Preview (dry_run): no init_db, no snapshot reload, a read-only connection; a stale instance DB is reported
    (``snapshot_reload_pending``) and the plan comes from the current DB. Execution: reload a newer snapshot
    first (step 1), init_db, plan, compare with the preview values (409 plan_changed), roll, upload the snapshot.
    ``on_commit`` runs after the first commit (the route invalidates its caches then, even if a later step fails).
    """
    from app.db.connection import get_connection, init_db
    from app.db.snapshot import SnapshotManager

    started = time.perf_counter()
    _check_service(settings)
    db_path = Path(settings.db_path)
    db_key = str(db_path.resolve())
    if plan_store is not None and plan_store.has_unfinalized(db_key):
        raise RetentionBusyError(
            "마무리하지 않은 쪽 나눔 동기화 세션이 있습니다: 동기화를 마무리(finalize)한 뒤 롤링하세요"
        )
    if not req.dry_run and (req.expected_floor is None or req.expected_rows is None):
        raise RetentionRequestError("실행 요청(dry_run=false)에는 미리보기의 expected_floor·expected_rows 가 필요합니다")
    store = ArchiveStore(settings, storage_client)
    manager = SnapshotManager(settings, storage_client=storage_client)
    today = utc_today()
    warnings: list[str] = []

    # Step 1: the snapshot base. Object names (part-<G>) and the plan depend on it, so no guessing.
    try:
        local_gen = manager.local_generation()
        remote_gen = manager.remote_generation()
    except Exception as exc:
        raise RetentionUnavailableError(f"스냅샷 generation 을 확인하지 못했습니다: {type(exc).__name__}: {exc}") from exc
    before = local_gen
    reload_text: str | None = None
    reload_pending = False
    stale = local_gen != remote_gen or not db_path.is_file()
    if req.dry_run:
        if not db_path.is_file():
            raise RetentionUnavailableError(f"DB 파일이 없습니다: {db_path}")
        if stale:
            reload_pending = True
            reload_text = f"{local_gen}->{remote_gen}"
            warnings.append(
                f"인스턴스 DB 의 스냅샷 generation({local_gen})이 GCS({remote_gen})와 다릅니다: 실행하면 먼저 새 "
                "스냅샷을 받으므로 지울 글 수가 달라질 수 있습니다 (지금 계획은 인스턴스 DB 기준)"
            )
        generation = remote_gen if stale else local_gen
    else:
        if stale:
            if release_db_handles is not None:
                release_db_handles()
            try:
                status = manager.refresh_if_stale()
            except Exception as exc:
                raise RetentionUnavailableError(f"새 스냅샷을 받지 못했습니다: {type(exc).__name__}: {exc}") from exc
            if status.action == "reloaded":
                if release_db_handles is not None:
                    release_db_handles()
                reload_text = f"{status.previous_generation}->{status.generation}"
            if plan_store is not None:
                plan_store.invalidate_db(db_key)
            try:
                local_gen, remote_gen = manager.local_generation(), manager.remote_generation()
            except Exception as exc:
                raise RetentionUnavailableError(f"스냅샷 generation 을 확인하지 못했습니다: {exc}") from exc
            if local_gen != remote_gen or not db_path.is_file():
                raise RetentionUnavailableError(
                    f"스냅샷을 맞추지 못했습니다 (인스턴스 {local_gen}, GCS {remote_gen})"
                )
        generation = local_gen
    if not _positive_generation(generation):
        raise RetentionUnavailableError(f"스냅샷 generation 이 양의 정수가 아닙니다: {generation!r}")

    plan_kwargs = {
        "today": today,
        "retention_months": settings.retention_months,
        "source_generation": generation,
        "floor": req.floor,
    }
    report: RollReport | None = None
    if req.dry_run:
        conn = get_connection(db_path, settings=settings, read_only=True)
        try:
            plan = plan_roll(conn, store, **plan_kwargs)
        finally:
            conn.close()
    else:
        init_db(db_path, settings=settings)  # step 2: the new tables (first time only)
        conn = get_connection(db_path, settings=settings)
        try:
            plan = plan_roll(conn, store, **plan_kwargs)
            check_expected(plan, req.expected_floor, req.expected_rows)
            report = execute_roll(
                conn,
                store,
                plan,
                work_parent=db_path.parent,
                source_blob=settings.gcs_snapshot_blob,
                max_months=req.max_months,
                time_budget_sec=req.time_budget_sec,
                clock=clock,
                upload_snapshot=lambda: manager.upload_snapshot(run_optimize=False),
                force_snapshot_upload=req.force_snapshot_upload,
                on_commit=on_commit,
            )
        finally:
            conn.close()
        if report.stopped is not None and not report.committed and report.snapshot_action is None:
            raise RetentionMonthError(report)
    return roll_response(
        plan,
        report,
        dry_run=req.dry_run,
        snapshot_generation_before=before,
        snapshot_reload=reload_text,
        snapshot_reload_pending=reload_pending,
        warnings=warnings,
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
    )


def roll_response(
    plan: RollPlan,
    report: RollReport | None,
    *,
    dry_run: bool,
    snapshot_generation_before: int | None,
    snapshot_reload: str | None,
    snapshot_reload_pending: bool,
    warnings: list[str],
    elapsed_ms: float,
) -> dict[str, Any]:
    """RetentionRollResponse fields (preview and execution share the shape)."""
    if report is None:
        status = "noop" if plan.is_noop else "preview"
    else:
        status = report.status
    return {
        "dry_run": dry_run,
        "status": status,
        "roll_id": None if report is None else report.roll_id,
        "today_utc": plan.today.isoformat(),
        "retention_months": plan.retention_months,
        "stored_floor": plan.stored_floor,
        "computed_floor": plan.computed_floor,
        "target_floor": plan.target_floor,
        "floor_after": plan.floor_after if report is None else report.floor_after,
        "snapshot_generation_before": snapshot_generation_before,
        "snapshot_reload": snapshot_reload,
        "snapshot_reload_pending": snapshot_reload_pending,
        "months": month_rows(plan, report),
        "total_rows": plan.total_rows,
        "deleted_count": 0 if report is None else report.deleted_count,
        "uploaded_objects": 0 if report is None else report.uploaded_objects,
        "verified_objects": 0 if report is None else report.verified_objects,
        "has_more_months": False if report is None else report.has_more_months,
        "remaining_months": [] if report is None else report.remaining_months,
        "stopped": None if report is None else report.stopped,
        "fts_optimized": False if report is None else report.fts_optimized,
        "snapshot_action": None if report is None else report.snapshot_action,
        "snapshot_generation": (plan.source_generation if report is None else report.snapshot_generation),
        "malformed_dates": plan.malformed_dates,
        "warnings": warnings + list(plan.warnings if report is None else report.warnings),
        "elapsed_ms": elapsed_ms,
    }
