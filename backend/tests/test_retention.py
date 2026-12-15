"""I5-6 retention roll: settings, floor, schema, plan, execute, failure injection, snapshot upload guard.

Test ids T1 ~ T14 and invariants R1 ~ R13 refer to doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md §7.1 / §5.1.
No real GCS or Gemini call: GCS is tests/fake_gcs.py, embeddings are arbitrary bytes.
"""

from __future__ import annotations

import json
import sqlite3
import datetime as dt
from typing import Any, Callable
from pathlib import Path
from dataclasses import replace, dataclass

import pytest
from google.api_core.exceptions import ServiceUnavailable

import app.db.archive as archive_mod
from app.db import retention
from app.config import DEFAULT_RETENTION_MONTHS, Settings, get_settings
from app.db.archive import (
    ARCHIVE_TABLES,
    ArchiveStore,
    object_name,
    export_month,
    month_digest,
    plan_restore,
    apply_restore,
    read_manifest,
    table_columns,
    compress_archive,
    decompress_archive,
)
from tests.fake_gcs import FakeGcsBucket, FakeStorageClient
from app.db.snapshot import SnapshotManager, SnapshotConflictError, read_snapshot_marker
from app.db.connection import init_db, get_connection
from tests.test_archive import MODEL, add_doc, make_db, export_file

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


# ---------------------------------------------------------------------------------------------
# Roll fixtures and the invariant helper (plan 7.1)
# ---------------------------------------------------------------------------------------------

SNAP = "search_db/news_search.db.zst"
PREFIX = "search_db/archive/v1"
TODAY = dt.date(2027, 1, 6)  # 12 months -> floor 2026-01-01: 2025-10, 2025-11, 2025-12 below it
FLOOR = "2026-01-01"
MALFORMED = "2025-09-02T00:00:00"

ROLL_DOCS: list[dict[str, Any]] = [
    {"url": "u:o1", "date": "2025-10-03", "chunks": 1},
    {"url": "u:o2", "date": "2025-10-30", "source_type": "news", "summary": "요약"},
    {"url": "u:n1", "date": "2025-11-01", "source_type": "telegram", "chunks": 2},
    {"url": "u:n2", "date": "2025-11-15", "title": "HBM 공급 11월"},
    {"url": "u:n3", "date": "2025-11-30", "embed": False},
    {"url": "u:d1", "date": "2025-12-01"},
    {"url": "u:d2", "date": "2025-12-31", "source_type": "telegram"},
    {"url": "u:j1", "date": "2026-01-01", "title": "HBM 공급 1월"},
    {"url": "u:j2", "date": "2026-01-20", "chunks": 1},
    {"url": "u:v1", "date": "2026-11-30", "source_type": "telegram"},
    {"url": "u:bad", "date": MALFORMED},
]


def roll_settings(db: Path, **overrides: Any) -> Settings:
    overrides.setdefault("storage_mode", "cloud_run_snapshot")
    return replace(
        get_settings(),
        db_path=db,
        gcs_bucket_name="test-bucket",
        gcs_snapshot_blob=SNAP,
        gcs_archive_prefix=PREFIX,
        gemini_embedding_model=MODEL,
        gemini_embedding_dim=768,
        retention_enabled=True,
        retention_months=12,
        **overrides,
    )


@dataclass
class RollEnv:
    tmp: Path
    db: Path
    cfg: Settings
    client: FakeStorageClient
    bucket: FakeGcsBucket
    store: ArchiveStore
    manager: SnapshotManager
    original: dict[int, tuple[str, str]]
    original_floor: str | None = None

    def conn(self, read_only: bool = False) -> sqlite3.Connection:
        return get_connection(self.db, settings=self.cfg, read_only=read_only)

    @property
    def generation(self) -> int:
        gen = self.manager.local_generation()
        assert isinstance(gen, int) and gen > 0
        return gen

    def plan(self, *, today: dt.date = TODAY, months: int = 12, floor: str | None = None) -> retention.RollPlan:
        conn = self.conn(read_only=True)
        try:
            return retention.plan_roll(
                conn, self.store, today=today, retention_months=months, source_generation=self.generation, floor=floor
            )
        finally:
            conn.close()

    def execute(self, plan: retention.RollPlan, **kwargs: Any) -> retention.RollReport:
        kwargs.setdefault("upload_snapshot", lambda: self.manager.upload_snapshot(run_optimize=False))
        conn = self.conn()
        try:
            return retention.execute_roll(
                conn, self.store, plan, work_parent=self.db.parent, source_blob=SNAP, **kwargs
            )
        finally:
            conn.close()

    def roll(self, **kwargs: Any) -> retention.RollReport:
        plan_kwargs = {k: kwargs.pop(k) for k in ("today", "months", "floor") if k in kwargs}
        return self.execute(self.plan(**plan_kwargs), **kwargs)

    def put_archive(self, month: str, generation: int, *, content_ids: list[int] | None = None) -> str:
        """An I5-5 style object of the DB's current month (made at an older snapshot generation)."""
        raw = self.tmp / f"put_{month}_{generation}.sqlite"
        zst = self.tmp / f"put_{month}_{generation}.sqlite.zst"
        conn = self.conn(read_only=True)
        try:
            manifest = export_month(
                conn, month, raw, source_generation=generation, source_blob=SNAP, content_ids=content_ids
            )
        finally:
            conn.close()
        compress_archive(raw, zst)
        outcome = self.store.upload_part(zst, manifest)
        raw.unlink()
        zst.unlink()
        return outcome.name

    def ids_below(self, floor: str) -> list[int]:
        conn = self.conn(read_only=True)
        try:
            return [
                int(r[0])
                for r in conn.execute(
                    "SELECT id FROM contents WHERE published_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]' "
                    "AND published_date < ? ORDER BY id",
                    (floor,),
                )
            ]
        finally:
            conn.close()

    def stored_floor(self) -> str | None:
        conn = self.conn(read_only=True)
        try:
            return retention.read_floor(conn)
        finally:
            conn.close()

    def edit(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        conn = self.conn()
        try:
            conn.execute(sql, params)
            conn.commit()
        finally:
            conn.close()

    def refresh_original(self, *ids: int) -> None:
        """Rows changed on purpose by a test (a concurrent writer): their new value becomes the reference."""
        current = row_digests(self.db, self.cfg)
        for i in ids:
            self.original[i] = current[i]

    def new_snapshot_generation(self) -> int:
        self.manager.upload_snapshot(run_optimize=False)
        return self.generation


def row_digests(db: Path, cfg: Settings) -> dict[int, tuple[str, str]]:
    """{id: (row digest over contents + embedding + chunks, published_date)} of every document."""
    conn = get_connection(db, settings=cfg, read_only=True)
    try:
        columns = {t: table_columns(conn, t) for t in ARCHIVE_TABLES}
        digests = archive_mod._row_digests(conn, columns, "SELECT id FROM main.contents", ())
        dates = {int(r[0]): str(r[1]) for r in conn.execute("SELECT id, published_date FROM contents")}
    finally:
        conn.close()
    return {i: (digests[i], dates[i]) for i in dates}


def make_env(tmp_path: Path, docs: list[dict[str, Any]] | None = None, *, snapshot_uploads: int = 3) -> RollEnv:
    """Instance DB + fake bucket with its snapshot (generation = snapshot_uploads, so I5-5 objects can be older)."""
    inst = tmp_path / "inst"
    inst.mkdir(parents=True)
    db = inst / "news_search.db"
    cfg = roll_settings(db)
    init_db(db, settings=cfg)
    conn = get_connection(db, settings=cfg)
    try:
        for doc in ROLL_DOCS if docs is None else docs:
            add_doc(conn, **doc)
        conn.commit()
    finally:
        conn.close()
    client = FakeStorageClient()
    manager = SnapshotManager(cfg, storage_client=client)
    for _ in range(snapshot_uploads):
        manager.upload_snapshot(force=True, run_optimize=False)
    store = ArchiveStore(cfg, client)
    env = RollEnv(tmp_path, db, cfg, client, client.bucket("test-bucket"), store, manager, row_digests(db, cfg))
    return env


def archived_digests(env: RollEnv) -> dict[int, set[str]]:
    """Row digests of every archive object in the bucket (downloaded bytes, not the metadata)."""
    out: dict[int, set[str]] = {}
    work = env.tmp / "inv"
    work.mkdir(exist_ok=True)
    for name, version in sorted(env.bucket.objects.items()):
        if not name.startswith(PREFIX + "/") or "tns-archive-format" not in (version.metadata or {}):
            continue  # placeholders some tests put under a conflicting name
        zst = work / "o.zst"
        raw = work / "o.sqlite"
        zst.write_bytes(version.data)
        raw.unlink(missing_ok=True)
        decompress_archive(zst, raw)
        manifest = read_manifest(raw)
        arc = sqlite3.connect(raw)
        try:
            digests = archive_mod._row_digests(arc, manifest.columns, "SELECT id FROM main.contents", ())
        finally:
            arc.close()
        for i, d in digests.items():
            out.setdefault(i, set()).add(d)
        raw.unlink()
        zst.unlink()
    return out


def work_leftovers(env: RollEnv) -> list[str]:
    return sorted(
        p.name for p in env.db.parent.iterdir() if p.name.startswith((".retention_", ".tns_archive_verify_"))
    )


def assert_invariants(env: RollEnv) -> None:
    """R1 / R12: every original document is in the DB unchanged or in a bucket archive object with the same row
    digest. R5: below the stored floor only pre-existing late arrivals may remain. R10: nothing else changed.
    R7: archive objects are only ever created (if_generation_match=0, generation 1). No orphans, FTS intact."""
    current = row_digests(env.db, env.cfg)
    archived = archived_digests(env)
    assert set(current) <= set(env.original), "the roll never inserts documents"
    floor = env.stored_floor()
    for doc_id, (digest, date) in env.original.items():
        if doc_id in current:
            assert current[doc_id][0] == digest, f"R10: document {doc_id} changed"
        else:
            assert digest in archived.get(doc_id, set()), f"R1/R12: deleted document {doc_id} is in no archive"
            assert floor is not None and date < floor, f"document {doc_id} ({date}) deleted above the floor {floor}"
    if floor is not None:
        assert retention.parse_floor(floor) == floor  # R3: always the first day of a month
        late = {i for i, (_, d) in env.original.items() if env.original_floor and d < env.original_floor}
        below = {i for i, (_, d) in current.items() if _well_formed(d) and d < floor}
        assert below <= late, f"R5: documents below the floor {floor}: {sorted(below - late)}"
    for request in env.bucket.upload_requests:
        if str(request["name"]).startswith(PREFIX + "/"):
            assert request["if_generation_match"] == 0, "R7: archive objects are created only"
    for name, version in env.bucket.objects.items():
        if name.startswith(PREFIX + "/"):
            assert version.generation == 1, f"R7: {name} was rewritten"
    conn = sqlite3.connect(env.db)
    try:
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        orphans = conn.execute(
            "SELECT (SELECT COUNT(*) FROM content_embeddings WHERE content_id NOT IN (SELECT id FROM contents))"
            " + (SELECT COUNT(*) FROM content_chunks WHERE content_id NOT IN (SELECT id FROM contents))"
        ).fetchone()[0]
        assert orphans == 0
        conn.execute("INSERT INTO contents_fts(contents_fts) VALUES ('integrity-check')")
        conn.execute("INSERT INTO contents_fts_word(contents_fts_word) VALUES ('integrity-check')")
    finally:
        conn.close()
    assert work_leftovers(env) == []


def _well_formed(date: str) -> bool:
    return len(date) == 10 and date[4] == "-" and date[7] == "-" and date.replace("-", "").isdigit()


def ids_of(env: RollEnv, *urls: str) -> list[int]:
    conn = env.conn(read_only=True)
    try:
        return [int(conn.execute("SELECT id FROM contents WHERE canonical_url = ?", (u,)).fetchone()[0]) for u in urls]
    finally:
        conn.close()


def standard_env(tmp_path: Path) -> RollEnv:
    """2025-10 has an identical I5-5 object (verify only); 2025-11's I5-5 object is stale (new object needed)."""
    env = make_env(tmp_path)
    env.put_archive("2025-10", 1)
    env.put_archive("2025-11", 1)
    n2 = ids_of(env, "u:n2")[0]
    env.edit("UPDATE contents SET title = '바뀐 제목', updated_at = 'u2' WHERE id = ?", (n2,))
    env.refresh_original(n2)
    return env


# ---------------------------------------------------------------------------------------------
# T5 plan_roll · T6 plan is read only
# ---------------------------------------------------------------------------------------------


def test_t5_plan_actions_names_and_counts(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    env.put_archive("2025-10", 2)  # two objects with the same content: the larger generation is verified
    plan = env.plan()
    g = env.generation
    assert (plan.stored_floor, plan.computed_floor, plan.target_floor, plan.floor_after) == (None, FLOOR, FLOOR, FLOOR)
    assert plan.floor_changes and not plan.is_noop and plan.malformed_dates == 1
    assert any("YYYY-MM-DD" in w for w in plan.warnings)
    assert [(m.month, m.action, m.selection, m.contents) for m in plan.months] == [
        ("2025-10", "verify_existing", "month", 2),
        ("2025-11", "upload_new", "month", 3),
        ("2025-12", "upload_new", "month", 2),
    ]
    oct_, nov, dec = plan.months
    assert oct_.object_name == object_name(PREFIX, "2025-10", 2) and oct_.existing_objects == 2
    assert nov.object_name == object_name(PREFIX, "2025-11", g) and nov.existing_objects == 1
    assert (nov.embeddings, nov.chunks, nov.estimated_bytes) == (2, 2, 3 * retention.ESTIMATED_BYTES_PER_ROW)
    assert oct_.estimated_bytes is None and dec.existing_objects == 0
    assert plan.total_rows == 7 and sorted(i for m in plan.months for i in m.ids) == env.ids_below(FLOOR)
    assert plan.relative_name(nov.object_name) == f"2025-11/part-{g}.sqlite.zst"
    # Same name with other content (same generation) -> conflict.
    env.bucket.put_bytes(object_name(PREFIX, "2025-12", g), b"x", metadata={"content-sha256": "0" * 64})
    assert env.plan().months[2].action == "conflict"


def test_t5_floor_request_rules_and_widened_setting(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    for bad in ("2026-02-01", "2026-01-02", "2025-13-01"):  # later than computed / not a first day
        with pytest.raises(retention.RetentionFloorError):
            env.plan(floor=bad)
    staged = env.plan(floor="2025-11-01")
    assert (staged.target_floor, staged.floor_after, [m.month for m in staged.months]) == (
        "2025-11-01",
        "2025-11-01",
        ["2025-10"],
    )
    env.edit("INSERT INTO retention_state (id, floor_date, retention_months, updated_at) VALUES (1, ?, 12, 'u')", (FLOOR,))
    with pytest.raises(retention.RetentionFloorError, match="저장된 하한일"):
        env.plan(floor="2025-12-01")
    widened = env.plan(months=18)  # computed 2025-07-01 < stored 2026-01-01: nothing more, a warning
    assert (widened.computed_floor, widened.floor_after) == ("2025-07-01", FLOOR)
    assert any(retention.WIDENED_WARNING in w for w in widened.warnings)
    assert [m.selection for m in widened.months] == ["subset", "subset", "subset"]  # rows still below the floor


def test_t6_plan_reads_only(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    old = tmp_path / "old"
    old.mkdir()
    # A pre-I5-6 DB (no retention tables): planned through a read-only connection, the tables are not created.
    conn = env.conn()
    try:
        for table in ("retention_state", "archive_manifest", "local_db_marks"):
            conn.execute(f"DROP TABLE {table}")
        conn.commit()
    finally:
        conn.close()
    wal = Path(f"{env.db}-wal")
    before = (env.db.read_bytes(), wal.read_bytes() if wal.exists() else None)
    tables_before = _tables(env.db)
    uploads = len(env.bucket.upload_requests)
    watcher = sqlite3.connect(env.db)
    version = watcher.execute("PRAGMA data_version").fetchone()[0]
    plan = env.plan()
    assert [m.month for m in plan.months] == ["2025-10", "2025-11", "2025-12"]
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == version
    watcher.close()
    assert (env.db.read_bytes(), wal.read_bytes() if wal.exists() else None) == before
    assert _tables(env.db) == tables_before and "retention_state" not in tables_before
    assert len(env.bucket.upload_requests) == uploads and work_leftovers(env) == []


def _tables(db: Path) -> list[str]:
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    try:
        return sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master"))
    finally:
        conn.close()


# ---------------------------------------------------------------------------------------------
# T7 execute · T8 re-run
# ---------------------------------------------------------------------------------------------


def _manifest_rows(env: RollEnv) -> dict[str, tuple[Any, ...]]:
    conn = env.conn(read_only=True)
    try:
        return {
            r[0]: tuple(r[1:])
            for r in conn.execute("SELECT object_name, origin, deleted_count, selection, roll_id FROM archive_manifest")
        }
    finally:
        conn.close()


def test_t7_execute_deletes_exactly_the_verified_months(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    g = env.generation
    below = env.ids_below(FLOOR)
    plan = env.plan()
    report = env.execute(plan)
    assert (report.status, report.deleted_count, report.uploaded_objects, report.verified_objects) == (
        "completed",
        7,
        2,
        3,
    )
    assert report.floor_after == FLOOR and env.stored_floor() == FLOOR and report.committed
    assert report.fts_optimized and report.snapshot_action == "uploaded" and report.snapshot_generation == g + 1
    assert [(o.month, o.deleted, o.upload_action) for o in report.outcomes.values()] == [
        ("2025-10", 2, None),
        ("2025-11", 3, "uploaded"),
        ("2025-12", 2, "uploaded"),
    ]
    current = row_digests(env.db, env.cfg)
    assert sorted(set(env.original) - set(current)) == below
    assert any(d == MALFORMED for _, d in current.values())  # malformed dates are never rolled
    assert_invariants(env)
    # archive_manifest: the evidence objects with origin / deleted_count, the rest listed.
    rows = _manifest_rows(env)
    rid = report.roll_id
    assert rows[object_name(PREFIX, "2025-10", 1)] == ("roll_verified", 2, "month", rid)
    assert rows[object_name(PREFIX, "2025-11", g)] == ("roll_upload", 3, "month", rid)
    assert rows[object_name(PREFIX, "2025-12", g)] == ("roll_upload", 2, "month", rid)
    assert rows[object_name(PREFIX, "2025-11", 1)] == ("listed", 0, "month", None)
    # New objects: I5-5 name rule with G = the base snapshot generation, metadata from the manifest (R13).
    meta = env.bucket.get_blob(object_name(PREFIX, "2025-12", g)).metadata
    assert (meta["source-generation"], meta["selection"], meta["contents"]) == (str(g), "month", "2")
    state_conn = env.conn(read_only=True)
    try:
        summary = json.loads(state_conn.execute("SELECT last_roll_summary FROM retention_state").fetchone()[0])
        assert summary["deleted"] == 7 and summary["floor_after"] == FLOOR and summary["status"] == "completed"
    finally:
        state_conn.close()
    # The bucket alone brings every deleted document back exactly (newest object of a month wins).
    restored = _restore_all(env, ["2025-10", "2025-11", "2025-12"])
    assert {i: restored[i][0] for i in restored} == {i: env.original[i][0] for i in below}


def _restore_all(env: RollEnv, months: list[str]) -> dict[int, tuple[str, str]]:
    work = env.tmp / "restore"
    work.mkdir(exist_ok=True)
    archives = []
    for part in env.store.list_parts(months):
        dest = work / (part.name.replace("/", "_") + ".sqlite")
        archives.append((dest, env.store.fetch_part(part.name, dest)[1]))
    target = work / "view.db"
    cfg = roll_settings(target, storage_mode="local")
    init_db(target, settings=cfg)
    conn = get_connection(target, settings=cfg)
    try:
        apply_restore(conn, plan_restore(conn, archives, embedding_model=MODEL, embedding_dim=768))
    finally:
        conn.close()
    return row_digests(target, cfg)


def test_t8_rerun_is_a_noop_without_any_write(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    env.roll()
    uploads = len(env.bucket.upload_requests)
    watcher = sqlite3.connect(env.db)
    version = watcher.execute("PRAGMA data_version").fetchone()[0]
    plan = env.plan()
    assert plan.months == [] and plan.is_noop
    report = env.execute(plan)
    assert (report.status, report.deleted_count, report.committed, report.snapshot_action) == ("noop", 0, False, None)
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == version
    watcher.close()
    assert len(env.bucket.upload_requests) == uploads
    assert_invariants(env)


def test_supplement2_zero_rows_still_raises_the_floor_and_uploads(tmp_path: Path) -> None:
    env = make_env(tmp_path, [{"url": "u:j1", "date": "2026-01-05"}])
    plan = env.plan()
    assert plan.months == [] and plan.floor_changes and not plan.is_noop
    report = env.execute(plan)
    assert (report.status, report.deleted_count, report.floor_after, report.snapshot_action) == (
        "completed",
        0,
        FLOOR,
        "uploaded",
    )
    assert report.committed and not report.fts_optimized
    again = env.execute(env.plan())
    assert again.status == "noop"
    assert_invariants(env)


# ---------------------------------------------------------------------------------------------
# T9 failure injection · T10 name conflict
# ---------------------------------------------------------------------------------------------


def _fail_at(monkeypatch: pytest.MonkeyPatch, step: str, month: str | None, action: Callable[[], None] | None = None) -> None:
    def hook(s: str, m: str | None) -> None:
        if s == step and m == month:
            if action is not None:
                action()
            else:
                raise RuntimeError(f"injected {step} {month}")

    monkeypatch.setattr(retention, "_before_step", hook)


def _one_shot_corrupt(bucket: FakeGcsBucket) -> None:
    def corrupt(data: bytes) -> list[bytes]:
        bucket.download_chunks = None
        flipped = bytearray(data)
        flipped[len(flipped) // 2] ^= 0xFF
        return [bytes(flipped)]

    bucket.download_chunks = corrupt


@pytest.mark.parametrize(
    "case",
    [
        "upload_error",
        "upload_lost_response",
        "verify_corrupt",
        "after_export",
        "after_upload",
        "after_verify",
        "in_delete_txn",
        "changed_after_verify",
        "after_month",
    ],
)
def test_t9_failure_injection_keeps_every_document_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    env = standard_env(tmp_path)
    n2 = ids_of(env, "u:n2")[0]
    if case == "upload_error":
        env.bucket.upload_error = ServiceUnavailable("503 backend error")
    elif case == "upload_lost_response":
        env.bucket.fail_upload_after_store = True  # stored, then 412: same content -> already_present
    elif case == "verify_corrupt":
        _one_shot_corrupt(env.bucket)  # the first download is 2025-10's verification
    elif case == "changed_after_verify":
        _fail_at(
            monkeypatch,
            "after_verify",
            "2025-11",
            lambda: env.edit("UPDATE contents SET title = '동시 변경' WHERE id = ?", (n2,)),
        )
    elif case == "after_month":
        _fail_at(monkeypatch, "after_month", "2025-10")
    else:
        _fail_at(monkeypatch, case, "2025-11")

    report = env.roll()
    if case == "changed_after_verify":
        env.refresh_original(n2)
    assert_invariants(env)
    if case == "upload_lost_response":
        assert report.status == "completed" and report.outcomes["2025-11"].upload_action == "already_present"
        return
    expected_month = {"verify_corrupt": "2025-10", "after_month": None}.get(case, "2025-11")
    assert report.status == "stopped" and report.stopped is not None
    if expected_month is not None:
        assert report.stopped["month"] == expected_month
    if case == "verify_corrupt":
        assert (report.committed, report.deleted_count, env.stored_floor()) == (False, 0, None)
    else:
        # 2025-10 was committed before the failure (after_month: the failure comes right after its commit).
        assert "2025-10" in report.outcomes and env.stored_floor() == "2025-11-01"
    if case == "changed_after_verify":
        assert "RetentionChangedError" in report.stopped["error"] and n2 in row_digests(env.db, env.cfg)

    # Clear the fault and run again: the months left are planned anew and finish.
    env.bucket.upload_error = None
    monkeypatch.setattr(retention, "_before_step", lambda s, m: None)
    final = env.roll()
    assert final.status == "completed" and env.stored_floor() == FLOOR
    assert env.ids_below(FLOOR) == []
    assert_invariants(env)


def test_t10_name_conflict_stops_at_that_month_after_earlier_months(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    g = env.generation
    env.bucket.put_bytes(object_name(PREFIX, "2025-11", g), b"other", metadata={"content-sha256": "0" * 64})
    plan = env.plan()
    assert [m.action for m in plan.months] == ["verify_existing", "conflict", "upload_new"]
    report = env.execute(plan)
    assert report.status == "stopped" and report.stopped["month"] == "2025-11" and report.stopped["step"] == "plan"
    assert list(report.outcomes) == ["2025-10"] and report.remaining_months == ["2025-11", "2025-12"]
    assert env.stored_floor() == "2025-11-01" and report.snapshot_action == "uploaded"
    assert_invariants(env)
    # The snapshot upload above moved the generation: the next roll writes part-<G+1> and finishes.
    final = env.roll()
    assert final.status == "completed" and final.outcomes["2025-11"].object_name == object_name(PREFIX, "2025-11", g + 1)
    assert_invariants(env)
    # A conflict on the very first month is refused before anything happens.
    env2 = make_env(tmp_path / "second")
    env2.bucket.put_bytes(object_name(PREFIX, "2025-10", env2.generation), b"x", metadata={"content-sha256": "1" * 64})
    with pytest.raises(retention.RetentionConflictError):
        env2.roll()
    assert env2.stored_floor() is None and work_leftovers(env2) == []


# ---------------------------------------------------------------------------------------------
# T11 several months, max_months and time budget · T12 subset
# ---------------------------------------------------------------------------------------------


def test_t11_max_months_and_time_budget_resume(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    first = env.roll(max_months=1)
    assert (first.status, first.has_more_months, list(first.outcomes)) == ("partial", True, ["2025-10"])
    assert first.remaining_months == ["2025-11", "2025-12"] and env.stored_floor() == "2025-11-01"
    assert first.snapshot_action == "uploaded"
    assert_invariants(env)
    ticks = iter([0.0, 0.0, 301.0, 301.0, 301.0])
    second = env.roll(clock=lambda: next(ticks), time_budget_sec=300)
    assert (second.status, list(second.outcomes), second.remaining_months) == ("partial", ["2025-11"], ["2025-12"])
    assert env.stored_floor() == "2025-12-01"
    assert_invariants(env)
    last = env.roll()
    assert last.status == "completed" and env.stored_floor() == FLOOR
    assert_invariants(env)


def test_t12_late_arrival_below_the_floor_is_rolled_as_a_subset(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    env.roll()
    # A Telegram re-sync moved an existing January document below the floor (R5: only updates can do this).
    j1 = ids_of(env, "u:j1")[0]
    env.edit("UPDATE contents SET published_date = '2025-11-20', title = '옮겨 온 글' WHERE id = ?", (j1,))
    env.refresh_original(j1)
    env.original_floor = FLOOR
    assert_invariants(env)  # a pre-existing late arrival below the floor is allowed until the next roll
    plan = env.plan()
    assert [(m.month, m.selection, m.action, m.ids) for m in plan.months] == [("2025-11", "subset", "upload_new", [j1])]
    report = env.execute(plan)
    assert report.status == "completed" and report.deleted_count == 1 and env.stored_floor() == FLOOR
    g = plan.source_generation
    manifest_meta = env.bucket.get_blob(object_name(PREFIX, "2025-11", g)).metadata
    assert (manifest_meta["selection"], manifest_meta["contents"]) == ("subset", "1")
    env.original_floor = None
    assert_invariants(env)
    restored = _restore_all(env, ["2025-11"])
    assert restored[j1][0] == env.original[j1][0]  # the newest object wins in a full restore


# ---------------------------------------------------------------------------------------------
# T13 snapshot upload · supplement 4 (no network call inside a transaction)
# ---------------------------------------------------------------------------------------------


def test_t13_snapshot_upload_conditions_and_412(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    calls: list[dict[str, Any]] = []

    def spy(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return env.manager.upload_snapshot(**kwargs)

    report = env.roll(upload_snapshot=lambda: spy(run_optimize=False))
    assert report.status == "completed" and calls == [{"run_optimize": False}]
    env.roll(upload_snapshot=lambda: spy(run_optimize=False))  # noop: no upload
    assert len(calls) == 1
    forced = env.roll(upload_snapshot=lambda: spy(run_optimize=False), force_snapshot_upload=True)
    assert forced.status == "noop" and forced.snapshot_action == "uploaded" and len(calls) == 2

    # 412: another writer replaced the snapshot while the roll ran -> SnapshotConflictError, DB state still valid.
    env2 = standard_env(tmp_path / "second")
    external = tmp_path / "second" / "ext.db"
    init_db(external, settings=roll_settings(external))

    def external_upload(name: str) -> None:
        if name == SNAP:
            env2.bucket.before_upload = None
            SnapshotManager(roll_settings(external), storage_client=env2.client).upload_snapshot(force=True)

    env2.bucket.before_upload = external_upload
    with pytest.raises(SnapshotConflictError):
        env2.roll()
    assert env2.stored_floor() == FLOOR
    assert_invariants(env2)


def test_t13_non_412_upload_failure_reports_stopped_and_can_be_forced(tmp_path: Path) -> None:
    env = standard_env(tmp_path)

    def failing() -> Any:
        raise ServiceUnavailable("503 snapshot")

    report = env.roll(upload_snapshot=failing)
    assert report.status == "stopped" and report.stopped["step"] == "snapshot_upload"
    assert report.snapshot_action == "failed" and report.deleted_count == 7
    assert any("force_snapshot_upload" in w for w in report.warnings)
    assert_invariants(env)
    again = env.roll(force_snapshot_upload=True)
    assert (again.status, again.snapshot_action) == ("noop", "uploaded")


class _TxnCheckingBucket(FakeGcsBucket):
    """Every storage call asserts that the roll connection is outside a transaction (supplement 4)."""

    roll_conn: sqlite3.Connection | None = None
    checked: list[str]

    def _check(self, what: str) -> None:
        if self.roll_conn is not None:
            assert not self.roll_conn.in_transaction, what
            self.checked.append(what)

    def list_blobs(self, prefix: str = "") -> Any:
        self._check("list_blobs")
        return super().list_blobs(prefix)

    def get_blob(self, name: str) -> Any:
        self._check("get_blob")
        return super().get_blob(name)


def test_supplement4_no_storage_call_inside_a_transaction(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    bucket = _TxnCheckingBucket("test-bucket")
    bucket.checked = []
    bucket.objects = env.bucket.objects
    bucket._last_generation = env.bucket._last_generation
    env.client.buckets["test-bucket"] = bucket
    env.bucket = bucket
    bucket.before_upload = lambda name: bucket._check(f"upload {name}")
    bucket.during_download = lambda name: bucket._check(f"download {name}")
    conn = env.conn()
    bucket.roll_conn = conn
    try:
        plan = retention.plan_roll(
            conn, env.store, today=TODAY, retention_months=12, source_generation=env.generation
        )
        report = retention.execute_roll(
            conn,
            env.store,
            plan,
            work_parent=env.db.parent,
            source_blob=SNAP,
            upload_snapshot=lambda: env.manager.upload_snapshot(run_optimize=False),
        )
    finally:
        conn.close()
    assert report.status == "completed"
    kinds = {c.split(" ")[0] for c in bucket.checked}
    assert {"list_blobs", "get_blob", "upload", "download"} <= kinds
    assert_invariants(env)


def test_execute_refuses_a_connection_inside_a_transaction(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    plan = env.plan()
    conn = env.conn()
    try:
        conn.execute("BEGIN")
        with pytest.raises(retention.RetentionError):
            retention.execute_roll(conn, env.store, plan, work_parent=env.db.parent, source_blob=SNAP)
        conn.rollback()
    finally:
        conn.close()
    assert env.stored_floor() is None and work_leftovers(env) == []


def test_marker_generation_is_the_object_generation(tmp_path: Path) -> None:
    env = standard_env(tmp_path)
    marker = read_snapshot_marker(env.db)
    assert marker is not None and env.plan().source_generation == marker["generation"]
