"""I5-6 local tools: retention_cli (T24), the local folder object store, and the local DB upload guard (T14).

Plan numbers (doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md 7.1) are kept in the test names.
Nothing here creates a GCS client or calls Gemini.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import sqlite3
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from google.api_core.exceptions import PreconditionFailed

from app.db import archive_cli, retention, retention_cli
from app.db.archive import compress_archive
from app.db.connection import get_connection
from app.db.local_object_store import LocalObjectClient
from app.db.snapshot import LocalOnlyDatabaseError, SnapshotManager, local_db_marks, write_snapshot_marker
from tests.fake_gcs import FakeStorageClient
from tests.test_archive import GEN, PREFIX, SNAP_BLOB, add_doc, archive_settings, export_file, make_db

TODAY = "2027-01-06"  # 12 months -> floor 2026-01-01

CLI_DOCS: list[dict[str, Any]] = [
    {"url": "u:o1", "date": "2025-10-03", "chunks": 1},
    {"url": "u:n1", "date": "2025-11-01", "source_type": "telegram", "chunks": 2},
    {"url": "u:n2", "date": "2025-11-30", "title": "HBM 공급"},
    {"url": "u:d1", "date": "2025-12-15"},
    {"url": "u:j1", "date": "2026-01-01"},
    {"url": "u:v1", "date": "2026-11-30", "source_type": "news"},
]


@dataclass
class Env:
    tmp: Path
    db: Path
    seed_src: Path
    archive: Path
    capsys: pytest.CaptureFixture[str]

    @property
    def cfg(self) -> Any:
        return replace(archive_settings(self.db), retention_enabled=True, retention_months=12)

    def run(self, *argv: str, settings: Any = None, confirm: Any = None) -> int:
        return retention_cli.main(list(argv), settings=settings or self.cfg, confirm=confirm)

    def roll(self, *extra: str, **kwargs: Any) -> int:
        return self.run("roll", "--db", str(self.db), "--archive-dir", str(self.archive), "--today", TODAY, *extra, **kwargs)

    def json_out(self) -> dict[str, Any]:
        return json.loads(self.capsys.readouterr().out)

    def files(self) -> dict[str, bytes]:
        """Every file of the DB folder and the archive folder (bytes), to prove a command wrote nothing.

        The -shm index a read-only SQLite connection may create, and an empty -wal it leaves, carry no data.
        """
        out = {}
        for root in (self.db.parent, self.archive):
            if root.exists():
                for p in sorted(root.rglob("*")):
                    if not p.is_file() or p.name.endswith("-shm"):
                        continue
                    data = p.read_bytes()
                    if p.name.endswith("-wal") and not data:
                        continue
                    out[str(p)] = data
        return out

    def objects(self) -> list[str]:
        meta = self.archive / ".meta"
        return sorted(p.relative_to(meta).as_posix()[:-5] for p in meta.rglob("*.json")) if meta.exists() else []


@pytest.fixture
def env(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Env:
    """A local DB (snapshot marker generation GEN) and an I5-5 style local copy folder with 2025-10 and 2025-11."""
    db = tmp_path / "local" / "news_search.db"
    db.parent.mkdir()
    make_db(db, CLI_DOCS)
    write_snapshot_marker(db, gcs_uri=f"gs://test-bucket/{SNAP_BLOB}", generation=GEN, action="downloaded")
    seed_src = tmp_path / "data_archive"
    for month in ("2025-10", "2025-11"):
        raw = tmp_path / f"{month}.sqlite"
        export_file(db, month, raw)
        (seed_src / month).mkdir(parents=True)
        compress_archive(raw, seed_src / month / f"part-{GEN}.sqlite.zst")
        raw.unlink()
    return Env(tmp_path, db, seed_src, tmp_path / "archive", capsys)


def _tables(db: Path) -> list[str]:
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    try:
        return sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'"))
    finally:
        conn.close()


def _count(db: Path, sql: str) -> Any:
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    try:
        return conn.execute(sql).fetchone()[0]
    finally:
        conn.close()


# ---------------------------------------------------------------------------------------------
# T24 local CLI
# ---------------------------------------------------------------------------------------------


def test_t24_status_is_read_only_on_a_db_without_retention_tables(env: Env) -> None:
    conn = get_connection(env.db, settings=env.cfg)
    for table in ("retention_state", "archive_manifest", "local_db_marks"):
        conn.execute(f"DROP TABLE {table}")
    conn.commit()
    conn.close()
    before, tables = env.files(), _tables(env.db)
    assert env.run("status", "--db", str(env.db), "--today", TODAY, "--json") == 0
    data = env.json_out()
    assert (data["stored_floor"], data["computed_floor"], data["rows_below"], data["total_rows"]) == (None, "2026-01-01", 4, 6)
    assert sorted(data["months_below"]) == ["2025-10", "2025-11", "2025-12"] and data["local_db_marks"] == []
    assert env.files() == before and _tables(env.db) == tables
    assert env.run("status", "--db", str(env.db), "--today", TODAY) == 0
    assert "계산한 하한일: 2026-01-01" in env.capsys.readouterr().out


def test_t24_seed_preview_roll_and_rerun(env: Env) -> None:
    assert env.run("seed", "--archive-dir", str(env.archive), "--from", str(env.seed_src), "--json") == 0
    assert [o["action"] for o in env.json_out()["objects"]] == ["uploaded", "uploaded"]
    assert env.objects() == [f"{PREFIX}/2025-10/part-{GEN}.sqlite.zst", f"{PREFIX}/2025-11/part-{GEN}.sqlite.zst"]
    assert env.run("seed", "--archive-dir", str(env.archive), "--from", str(env.seed_src), "--json") == 0
    assert [o["action"] for o in env.json_out()["objects"]] == ["already_present", "already_present"]

    # -n: the plan only (no file of the DB folder or the archive folder changes, no table is created).
    before, tables = env.files(), _tables(env.db)
    assert env.roll("-n", "--json") == 0
    preview = env.json_out()
    assert preview["status"] == "preview" and preview["total_rows"] == 4 and preview["floor_after"] == "2026-01-01"
    assert [(m["month"], m["action"], m["object"]) for m in preview["months"]] == [
        ("2025-10", "verify_existing", f"2025-10/part-{GEN}.sqlite.zst"),
        ("2025-11", "verify_existing", f"2025-11/part-{GEN}.sqlite.zst"),
        ("2025-12", "upload_new", f"2025-12/part-{GEN}.sqlite.zst"),
    ]
    assert env.files() == before and _tables(env.db) == tables

    assert env.roll("-y", "--json") == 0
    done = env.json_out()
    assert (done["status"], done["deleted_count"], done["uploaded_objects"], done["verified_objects"]) == (
        "completed",
        4,
        1,
        3,
    )
    assert done["floor_after"] == "2026-01-01" and f"{PREFIX}/2025-12/part-{GEN}.sqlite.zst" in env.objects()
    assert _count(env.db, "SELECT COUNT(*) FROM contents") == 2
    assert _count(env.db, "SELECT floor_date FROM retention_state") == "2026-01-01"
    assert [k for k, _ in local_db_marks(env.db)] == [retention.MARK_LOCAL_ROLL]
    leftovers = [p.name for p in env.db.parent.iterdir() if p.name.startswith((".retention_", ".tns_archive_verify_"))]
    assert leftovers == []

    before = env.files()
    assert env.roll("-y", "--json") == 0
    assert env.json_out()["status"] == "noop" and env.files() == before

    assert env.run("status", "--db", str(env.db), "--today", TODAY, "--json") == 0
    status = env.json_out()
    assert status["stored_floor"] == "2026-01-01" and status["rows_below"] == 0
    assert status["last_roll_summary"]["deleted"] == 4


def test_t24_floor_option_and_bad_arguments(env: Env) -> None:
    assert env.run("seed", "--archive-dir", str(env.archive), "--from", str(env.seed_src)) == 0
    env.capsys.readouterr()
    assert env.roll("--floor", "2025-11-01", "-y", "--json") == 0
    out = env.json_out()
    assert (out["deleted_count"], out["floor_after"]) == (1, "2025-11-01")
    assert env.roll("--floor", "2026-02-01", "-n") == 2  # later than the computed floor
    assert env.roll("--floor", "2025-10-01", "-n") == 2  # earlier than the stored floor
    assert env.roll("--today", "2027-13-01", "-n") == 2
    assert env.roll("--months", "3", "-n") == 2


@pytest.mark.parametrize("how", ["storage_mode", "k_service", "disabled"])
def test_t24_refuses_production_and_a_disabled_switch(env: Env, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    settings = env.cfg
    if how == "storage_mode":
        settings = replace(settings, storage_mode="cloud_run_snapshot")
    elif how == "k_service":
        monkeypatch.setenv("K_SERVICE", "tech-news-search-api")
    else:
        settings = replace(settings, retention_enabled=False)
    before = env.files()
    assert env.roll("-y", settings=settings) == 2
    assert env.files() == before


def test_t24_needs_yes_without_a_tty_and_declining_writes_nothing(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    assert env.run("seed", "--archive-dir", str(env.archive), "--from", str(env.seed_src)) == 0
    before = env.files()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert env.roll() == 2
    asked: list[str] = []
    assert env.roll(confirm=lambda prompt: asked.append(prompt) or False) == 0
    assert asked and "4건" in asked[0] and env.files() == before


def test_t24_never_creates_a_gcs_client(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    import google.cloud.storage

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("retention_cli must not create a GCS client")

    monkeypatch.setattr(google.cloud.storage, "Client", refuse)
    assert env.run("seed", "--archive-dir", str(env.archive), "--from", str(env.seed_src)) == 0
    assert env.run("status", "--db", str(env.db), "--today", TODAY) == 0
    assert env.roll("-n") == 0
    assert env.roll("-y") == 0
    assert _count(env.db, "SELECT floor_date FROM retention_state") == "2026-01-01"


def test_t24_plan_changed_between_preview_and_execution(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Supplement 1: the CLI executes only if the plan still equals the one it showed."""
    assert env.run("seed", "--archive-dir", str(env.archive), "--from", str(env.seed_src)) == 0

    def add_late_doc(prompt: str) -> bool:
        conn = get_connection(env.db, settings=env.cfg)
        add_doc(conn, url="u:late", date="2025-12-20")
        conn.commit()
        conn.close()
        return True

    rows = _count(env.db, "SELECT COUNT(*) FROM contents")
    assert env.roll(confirm=add_late_doc) == 1
    assert _count(env.db, "SELECT COUNT(*) FROM contents") == rows + 1
    assert _count(env.db, "SELECT COUNT(*) FROM retention_state") == 0
    assert local_db_marks(env.db) == []


# ---------------------------------------------------------------------------------------------
# Local folder object store
# ---------------------------------------------------------------------------------------------


def test_local_object_store_create_only_and_listing(tmp_path: Path) -> None:
    bucket = LocalObjectClient(tmp_path / "store").bucket("anything")
    src = tmp_path / "f.bin"
    src.write_bytes(b"abc" * 1000)
    blob = bucket.blob("a/b/part-1.sqlite.zst")
    blob.metadata = {"content-sha256": "x"}
    assert blob.generation is None
    blob.upload_from_filename(str(src), content_type="application/octet-stream", if_generation_match=0)
    first = blob.generation
    assert first and blob.size == 3000 and blob.crc32c
    again = bucket.blob("a/b/part-1.sqlite.zst")
    with pytest.raises(PreconditionFailed):
        again.upload_from_filename(str(src), if_generation_match=0)
    got = bucket.get_blob("a/b/part-1.sqlite.zst")
    assert (got.generation, got.metadata, got.content_type) == (first, {"content-sha256": "x"}, "application/octet-stream")
    bucket.blob("a/c.bin").upload_from_filename(str(src), if_generation_match=0)
    assert bucket.get_blob("a/c.bin").generation > first
    (tmp_path / "store" / ".meta" / "a" / ".c.bin.json.123.tmp").write_text("{}")  # an interrupted write
    assert [b.name for b in bucket.list_blobs("a/b/")] == ["a/b/part-1.sqlite.zst"]
    assert sorted(b.name for b in bucket.list_blobs()) == ["a/b/part-1.sqlite.zst", "a/c.bin"]
    assert bucket.get_blob("missing") is None
    with pytest.raises(ValueError):
        bucket.blob("../escape")


# ---------------------------------------------------------------------------------------------
# T14 local DB upload guard
# ---------------------------------------------------------------------------------------------


def _cloud_manager(db: Path, client: FakeStorageClient) -> SnapshotManager:
    cfg = replace(archive_settings(db), storage_mode="cloud_run_snapshot")
    return SnapshotManager(cfg, storage_client=client)


def _upload_leftovers(db: Path) -> list[str]:
    return [p.name for p in db.parent.iterdir() if p.name.startswith(".snapshot_upload_")]


@pytest.mark.parametrize("force", [False, True])
def test_t14_marked_db_is_never_uploaded(tmp_path: Path, force: bool) -> None:
    db = tmp_path / "news_search.db"
    make_db(db, CLI_DOCS[:2])
    conn = get_connection(db, settings=archive_settings(db))
    retention.mark_local_db(conn, retention.MARK_ARCHIVE_RESTORE, "test")
    conn.close()
    client = FakeStorageClient()
    with pytest.raises(LocalOnlyDatabaseError, match="archive_restore"):
        _cloud_manager(db, client).upload_snapshot(force=force)
    assert client.bucket("test-bucket").upload_requests == [] and _upload_leftovers(db) == []
    # Local mode without force is still the early skip, marks or not (unchanged behaviour).
    local = SnapshotManager(archive_settings(db), storage_client=client).upload_snapshot()
    assert local.action == "skipped_local_mode"


def test_t14_no_table_or_an_empty_table_uploads_as_before(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    results = {}
    for case in ("no_table", "empty_table"):
        db = tmp_path / case / "news_search.db"
        db.parent.mkdir()
        make_db(db, CLI_DOCS[:2])
        if case == "no_table":
            conn = get_connection(db, settings=archive_settings(db))
            conn.execute("DROP TABLE local_db_marks")
            conn.commit()
            conn.close()
        assert local_db_marks(db) == []
        client = FakeStorageClient()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app"):
            status = _cloud_manager(db, client).upload_snapshot()
        requests = client.bucket("test-bucket").upload_requests
        results[case] = (
            status.action,
            status.method,
            [(r["name"], r["if_generation_match"]) for r in requests],
            [(r.name, r.levelname) for r in caplog.records],
        )
    assert results["no_table"] == results["empty_table"]
    assert results["no_table"][0] == "uploaded"


def test_t14_archive_cli_restore_and_retention_roll_write_marks(env: Env) -> None:
    # archive_cli restore into a new DB: the DB is marked and refused by upload_snapshot.
    target = env.tmp / "view" / "restored.db"
    work = env.tmp / "work"
    work.mkdir()
    zst = env.seed_src / "2025-11" / f"part-{GEN}.sqlite.zst"
    code = archive_cli.main(
        ["restore", "--file", str(zst), "--db", str(target), "-y", "--work-dir", str(work)],
        storage_client=FakeStorageClient(),
        today=dt.date(2027, 1, 6),
        settings=archive_settings(target),
    )
    assert code == 0 and [k for k, _ in local_db_marks(target)] == [retention.MARK_ARCHIVE_RESTORE]
    with pytest.raises(LocalOnlyDatabaseError):
        _cloud_manager(target, FakeStorageClient()).upload_snapshot(force=True)
    # A dry run marks nothing.
    other = env.tmp / "view" / "other.db"
    make_db(other, [])
    archive_cli.main(
        ["restore", "--file", str(zst), "--db", str(other), "-n", "--work-dir", str(work)],
        storage_client=FakeStorageClient(),
        settings=archive_settings(other),
    )
    assert local_db_marks(other) == []

    # retention_cli roll marks the rolled DB.
    assert env.run("seed", "--archive-dir", str(env.archive), "--from", str(env.seed_src)) == 0
    assert local_db_marks(env.db) == []
    assert env.roll("-y") == 0
    assert [k for k, _ in local_db_marks(env.db)] == [retention.MARK_LOCAL_ROLL]
    with pytest.raises(LocalOnlyDatabaseError, match="retention_local_roll"):
        _cloud_manager(env.db, FakeStorageClient()).upload_snapshot(force=True)
