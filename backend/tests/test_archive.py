"""I5-5 monthly archive: settings, format, hashes, export, verify, GCS store (fake) and local restore.

Test ids T1 ~ T35 refer to doc/plans/DEV_PLAN_I5_5_MONTHLY_ARCHIVE_EXPORT_RESTORE_20261211.md §7.1.
No real GCS or Gemini call: GCS is tests/fake_gcs.py, embeddings are arbitrary bytes.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import zstandard as zstd

import app.db.archive as archive_mod
from app.config import DEFAULT_GCS_ARCHIVE_PREFIX, Settings, get_settings
from app.db.archive import (
    ARCHIVE_TABLES,
    ArchiveError,
    ArchiveManifest,
    ArchiveObjectConflictError,
    ArchiveStore,
    ArchiveVerifyError,
    RestoreConflictError,
    apply_restore,
    canonical_line,
    compress_archive,
    compute_hashes,
    decompress_archive,
    export_month,
    is_month_closed,
    malformed_date_count,
    manifest_hashes,
    month_counts,
    next_month,
    object_name,
    parse_month,
    parse_month_spec,
    parse_object_name,
    plan_restore,
    verify_archive_file,
)
from app.db.connection import SCHEMA_PATH, get_connection, init_db
from app.db.pull_snapshot_cli import RemoteSnapshot, is_unchanged, write_marker
from tests.fake_gcs import FakeStorageClient, crc32c_b64

SNAP_BLOB = "search_db/news_search.db.zst"
PREFIX = "search_db/archive/v1"
GEN = 1796950263206035
CREATED_AT = "2026-12-11T05:10:12+00:00"
CREATED_BY = {"app": "tech_news_search", "build": "test", "python": "3", "sqlite": "3", "zstandard": "0"}
MODEL = "gemini-embedding-001"

# ---------------------------------------------------------------------------------------------
# Helpers shared with test_archive_cli.py (no test_* names here)
# ---------------------------------------------------------------------------------------------


def archive_settings(db_path: Path, **overrides: Any) -> Settings:
    return replace(
        get_settings(),
        storage_mode="local",
        db_path=db_path,
        gcs_bucket_name="test-bucket",
        gcs_snapshot_blob=SNAP_BLOB,
        gcs_archive_prefix="search_db/archive/v1",
        gemini_embedding_model=MODEL,
        gemini_embedding_dim=768,
        **overrides,
    )


def vector(seed: int, salt: str = "") -> bytes:
    """1,536 arbitrary bytes standing in for a 768-dim float16 embedding."""
    return (hashlib.sha256(f"{seed}{salt}".encode()).digest() * 48)[:1536]


def add_doc(
    conn: sqlite3.Connection,
    *,
    url: str,
    date: str,
    doc_id: int | None = None,
    source_type: str = "twitter",
    title: str | None = None,
    body: str | None = None,
    summary: str | None = None,
    chunks: int = 0,
    embed: bool = True,
    model: str = MODEL,
    dims: int = 768,
) -> int:
    """Insert one document (+ embedding + chunks) through the app schema; returns its id."""
    title = title if title is not None else f"제목 {url}"
    body = body if body is not None else f"본문 {url} " + "가나다라마바사 " * 5
    cur = conn.execute(
        """
        INSERT INTO contents (id, canonical_url, url, source_type, source, source_label, published_date,
                              published_at, title, summary, clean_content, collected_ymd, created_at, updated_at)
        VALUES (?, ?, ?, ?, 'src', 'Src', ?, ?, ?, ?, ?, '20261201', 'c', 'u')
        """,
        (doc_id, url, url, source_type, date, f"{date}T01:02:03+00:00", title, summary, body),
    )
    new_id = int(doc_id if doc_id is not None else cur.lastrowid)
    if embed:
        conn.execute(
            "INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at) "
            "VALUES (?, ?, ?, ?, ?, 'e')",
            (new_id, model, dims, f"h{new_id}", vector(new_id)),
        )
    for i in range(chunks):
        conn.execute(
            "INSERT INTO content_chunks (content_id, chunk_index, char_start, char_end, chunk_hash, model, dimensions,"
            " embedding, embedded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'e')",
            (new_id, i, i * 10, i * 10 + 10, f"c{new_id}.{i}", model, dims, vector(new_id, f"c{i}")),
        )
    return new_id


def make_db(path: Path, docs: list[dict[str, Any]] | None = None) -> Settings:
    """App-schema DB (init_db) with the given documents (defaults: STANDARD_DOCS). All connections are closed."""
    cfg = archive_settings(path)
    init_db(path, settings=cfg)
    conn = get_connection(path, settings=cfg)
    try:
        for doc in STANDARD_DOCS if docs is None else docs:
            add_doc(conn, **doc)
        conn.commit()
    finally:
        conn.close()
    return cfg


STANDARD_DOCS: list[dict[str, Any]] = [
    {"url": "https://x.com/a/1", "date": "2026-08-31", "chunks": 2},
    {"url": "https://x.com/a/2", "date": "2026-09-01", "source_type": "telegram", "chunks": 3},
    {"url": "https://x.com/a/3", "date": "2026-09-15", "source_type": "news", "summary": "요약"},
    {"url": "https://x.com/a/4", "date": "2026-09-30"},
    {"url": "https://x.com/a/5", "date": "2026-10-01", "chunks": 1},
    {"url": "https://x.com/a/6", "date": "2026-09-20", "chunks": 2, "title": "HBM 공급"},
    {"url": "https://x.com/a/7", "date": "2025-11-03"},
]


def export_to(conn: sqlite3.Connection, month: str, dest: Path, **kwargs: Any) -> ArchiveManifest:
    kwargs.setdefault("source_generation", 1796950263206035)
    kwargs.setdefault("source_blob", SNAP_BLOB)
    kwargs.setdefault("created_at", CREATED_AT)
    kwargs.setdefault("created_by", CREATED_BY)
    return export_month(conn, month, dest, **kwargs)


def export_file(db_path: Path, month: str, dest: Path, **kwargs: Any) -> ArchiveManifest:
    conn = get_connection(db_path, settings=archive_settings(db_path), read_only=True)
    try:
        return export_to(conn, month, dest, **kwargs)
    finally:
        conn.close()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rewrite_manifest(path: Path, **changes: Any) -> None:
    """Recompute counts/hashes/embedding_models of an (edited) archive file so only the intended check fails."""
    conn = sqlite3.connect(path)
    try:
        meta = {k: json.loads(v) for k, v in conn.execute("SELECT key, value FROM archive_meta")}
        hashes = compute_hashes(conn, meta["columns"])
        meta["hashes"] = manifest_hashes(hashes)
        meta["counts"].update({t: hashes[t][0] for t in ARCHIVE_TABLES})
        meta["embedding_models"] = archive_mod._embedding_model_groups(conn)
        meta.update(changes)
        conn.execute("DELETE FROM archive_meta")
        conn.executemany(
            "INSERT INTO archive_meta (key, value) VALUES (?, ?)",
            [(k, json.dumps(v, ensure_ascii=False, sort_keys=True)) for k, v in meta.items()],
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------------------------
# T1 settings
# ---------------------------------------------------------------------------------------------


def test_t1_archive_prefix_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """T1: GCS_ARCHIVE_PREFIX default, normalisation, unsafe values and overlap with the snapshot object."""
    monkeypatch.delenv("GCS_ARCHIVE_PREFIX", raising=False)
    monkeypatch.delenv("GCS_SNAPSHOT_BLOB", raising=False)
    assert DEFAULT_GCS_ARCHIVE_PREFIX == "search_db/archive/v1"
    assert get_settings().gcs_archive_prefix == "search_db/archive/v1"

    for raw, expected in (("/a/b/", "a/b"), ("  x/y  ", "x/y"), ("", DEFAULT_GCS_ARCHIVE_PREFIX)):
        monkeypatch.setenv("GCS_ARCHIVE_PREFIX", raw)
        assert get_settings().gcs_archive_prefix == expected, raw

    for bad in ("a//b", "a/../b", "a b", "./a", "a/\tb"):
        monkeypatch.setenv("GCS_ARCHIVE_PREFIX", bad)
        with pytest.raises(ValueError, match="GCS_ARCHIVE_PREFIX"):
            get_settings()

    # The snapshot object must never sit under the archive prefix (either way round).
    monkeypatch.delenv("GCS_ARCHIVE_PREFIX")
    monkeypatch.setenv("GCS_SNAPSHOT_BLOB", "search_db/archive/v1/x.zst")
    with pytest.raises(ValueError, match="snapshot object"):
        get_settings()
    monkeypatch.setenv("GCS_SNAPSHOT_BLOB", "/search_db/archive/v1/x.zst")
    with pytest.raises(ValueError, match="snapshot object"):
        get_settings()
    monkeypatch.delenv("GCS_SNAPSHOT_BLOB")
    monkeypatch.setenv("GCS_ARCHIVE_PREFIX", "search_db")
    with pytest.raises(ValueError, match="snapshot object"):
        get_settings()
    monkeypatch.setenv("GCS_ARCHIVE_PREFIX", "search_db/news_search.db.zst")
    with pytest.raises(ValueError, match="snapshot object"):
        get_settings()
    # A sibling prefix that merely shares the leading characters is fine.
    monkeypatch.setenv("GCS_ARCHIVE_PREFIX", "search_db/news")
    assert get_settings().gcs_archive_prefix == "search_db/news"


# ---------------------------------------------------------------------------------------------
# T2 ~ T4 months
# ---------------------------------------------------------------------------------------------


def test_t2_parse_month_and_spec() -> None:
    assert parse_month("2026-09") == "2026-09"
    for bad in ("2026-9", "202609", "2026-13", "2026-00", "", "2026-09-01"):
        with pytest.raises(ValueError):
            parse_month(bad)
    closed = parse_month_spec("2025-11..2026-11")
    assert len(closed) == 13 and closed[0] == "2025-11" and closed[-1] == "2026-11"
    assert parse_month_spec("2026-03,2026-01,2026-03") == ["2026-01", "2026-03"]
    assert parse_month_spec(" 2026-12..2027-01 , 2026-11 ") == ["2026-11", "2026-12", "2027-01"]
    for bad in ("2026-11..2026-01", "2026-01,", "", "2026-1..2026-02", "2000-01..2020-01"):
        with pytest.raises(ValueError):
            parse_month_spec(bad)
    assert len(parse_month_spec("2000-01..2019-12")) == 240  # the maximum
    with pytest.raises(ValueError, match="240"):
        parse_month_spec("2000-01..2020-01")  # 241 months
    assert next_month("2026-12") == "2027-01" and next_month("2026-01") == "2026-02"


def test_t3_is_month_closed_uses_utc_date_and_grace_days() -> None:
    assert not is_month_closed("2026-11", today=dt.date(2026, 12, 5))
    assert is_month_closed("2026-11", today=dt.date(2026, 12, 6))
    assert not is_month_closed("2026-11", today=dt.date(2026, 11, 30), grace_days=0)
    assert is_month_closed("2026-11", today=dt.date(2026, 12, 1), grace_days=0)
    assert not is_month_closed("2026-12", today=dt.date(2027, 1, 5))
    assert is_month_closed("2026-12", today=dt.date(2027, 1, 6))
    assert not is_month_closed("2026-12", today=dt.date(2026, 12, 11))
    with pytest.raises(ValueError):
        is_month_closed("2026-11", today=dt.date(2026, 12, 6), grace_days=-1)


def test_t4_month_counts_and_malformed_dates(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(
        db,
        STANDARD_DOCS
        + [
            {"url": "https://x.com/bad/1", "date": "2026/09/01"},
            {"url": "https://x.com/bad/2", "date": "2026-09"},
        ],
    )
    conn = get_connection(db, settings=archive_settings(db), read_only=True)
    try:
        counts = month_counts(conn)
        assert counts["2026-09"] == {"contents": 4, "news": 1, "telegram": 1, "twitter": 2}
        assert counts["2026-08"]["contents"] == 1 and counts["2026-10"]["contents"] == 1
        assert sorted(counts) == ["2025-11", "2026-08", "2026-09", "2026-10"]
        assert malformed_date_count(conn) == 2
    finally:
        conn.close()


def test_t4_malformed_date_with_a_month_prefix_is_in_no_month_and_does_not_block_it(tmp_path: Path) -> None:
    """I5-5 F3: "2026-09-02T00:00:00" starts like 2026-09 but is not YYYY-MM-DD. Counting, selecting (export and
    DB comparison) and the archive's own check use one condition, so the month is archived without that row."""
    bad = [
        {"url": "u:bad-iso", "date": "2026-09-02T00:00:00", "chunks": 2},
        {"url": "u:bad-short", "date": "2026-09-1"},
        {"url": "u:bad-slash", "date": "2026/09/01"},
    ]
    clean, mixed = tmp_path / "clean.db", tmp_path / "mixed.db"
    make_db(clean)
    make_db(mixed, STANDARD_DOCS + bad)
    conn = get_connection(mixed, settings=archive_settings(mixed), read_only=True)
    try:
        assert month_counts(conn)["2026-09"]["contents"] == 4
        assert malformed_date_count(conn) == 3
        bad_ids = [r[0] for r in conn.execute("SELECT id FROM contents WHERE canonical_url LIKE 'u:bad-%'")]
        manifest = export_to(conn, "2026-09", tmp_path / "mixed.sqlite")
        assert archive_mod.compare_with_db(conn, tmp_path / "mixed.sqlite", manifest).same
    finally:
        conn.close()
    assert manifest.counts["contents"] == 4 and manifest.counts["content_chunks"] == 5
    assert manifest.content_sha256 == export_file(clean, "2026-09", tmp_path / "clean.sqlite").content_sha256
    archived = sqlite3.connect(tmp_path / "mixed.sqlite")
    try:
        for table, column in (
            ("contents", "id"),
            ("content_embeddings", "content_id"),
            ("content_chunks", "content_id"),
        ):
            rows = archived.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {column} IN (SELECT value FROM json_each(?))",
                (json.dumps(bad_ids),),
            ).fetchone()[0]
            assert rows == 0, table
    finally:
        archived.close()
    verify_archive_file(tmp_path / "mixed.sqlite")


# ---------------------------------------------------------------------------------------------
# T5 ~ T9 hashes and format
# ---------------------------------------------------------------------------------------------


def test_t5_canonical_line() -> None:
    assert canonical_line((1, "가", None, b"\x00\x01", 1.5)) == '[1,"가",null,{"b64":"AAE="},1.5]\n'.encode()
    assert canonical_line([memoryview(b"\xff")]) == b'[{"b64":"/w=="}]\n'
    with pytest.raises(ValueError):
        canonical_line([float("nan")])
    with pytest.raises(TypeError):
        canonical_line([object()])
    with pytest.raises(TypeError):
        canonical_line([True])


def _independent_line(values: list[Any]) -> bytes:
    """§5.2 re-implemented with json/hashlib/base64 only (not the module's functions)."""
    out = []
    for v in values:
        out.append({"b64": base64.b64encode(v).decode("ascii")} if isinstance(v, bytes) else v)
    return (json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _independent_content_sha256(path: Path) -> tuple[str, dict[str, str]]:
    conn = sqlite3.connect(path)
    try:
        per_table: dict[str, tuple[int, str]] = {}
        orders = {"contents": "id", "content_embeddings": "content_id", "content_chunks": "content_id, chunk_index"}
        for table, order in orders.items():
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
            sha = hashlib.sha256(_independent_line(cols))
            n = 0
            for row in conn.execute(f"SELECT {', '.join(cols)} FROM {table} ORDER BY {order}"):
                sha.update(_independent_line(list(row)))
                n += 1
            per_table[table] = (n, sha.hexdigest())
    finally:
        conn.close()
    text = "".join(f"{t} {n} {h}\n" for t, (n, h) in per_table.items())
    return hashlib.sha256(text.encode("ascii")).hexdigest(), {t: h for t, (_, h) in per_table.items()}


def test_t6_content_sha256_matches_independent_implementation(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    sep = export_file(db, "2026-09", tmp_path / "sep.sqlite")
    expected, tables = _independent_content_sha256(tmp_path / "sep.sqlite")
    assert sep.content_sha256 == expected
    assert {t: sep.hashes[t] for t in ARCHIVE_TABLES} == tables
    assert (sep.counts["contents"], sep.counts["content_embeddings"], sep.counts["content_chunks"]) == (4, 4, 5)

    # A month without chunks: the chunk table hash is the hash of the column line alone.
    nov = export_file(db, "2025-11", tmp_path / "nov.sqlite")
    chunk_cols = nov.columns["content_chunks"]
    assert nov.counts["content_chunks"] == 0
    assert nov.hashes["content_chunks"] == hashlib.sha256(_independent_line(chunk_cols)).hexdigest()
    assert nov.content_sha256 == _independent_content_sha256(tmp_path / "nov.sqlite")[0]


def test_t7_bytes_reproducible_only_with_same_created_at(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    a = export_file(db, "2026-09", tmp_path / "a.sqlite")
    b = export_file(db, "2026-09", tmp_path / "b.sqlite")
    c = export_file(db, "2026-09", tmp_path / "c.sqlite", created_at="2027-01-01T00:00:00+00:00")
    assert file_sha256(tmp_path / "a.sqlite") == file_sha256(tmp_path / "b.sqlite")
    assert file_sha256(tmp_path / "a.sqlite") != file_sha256(tmp_path / "c.sqlite")
    assert a.content_sha256 == b.content_sha256 == c.content_sha256
    compress_archive(tmp_path / "a.sqlite", tmp_path / "a.zst")
    compress_archive(tmp_path / "b.sqlite", tmp_path / "b.zst")
    assert file_sha256(tmp_path / "a.zst") == file_sha256(tmp_path / "b.zst")


def test_t8_manifest_and_archive_schema(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    dest = tmp_path / "sep.sqlite"
    manifest = export_file(db, "2026-09", dest)

    arc = sqlite3.connect(dest)
    src = sqlite3.connect(db)
    try:
        meta = {k: json.loads(v) for k, v in arc.execute("SELECT key, value FROM archive_meta")}
        assert set(meta) == set(archive_mod.MANIFEST_KEYS)
        assert meta["format"] == "tns-month-archive" and meta["format_version"] == 1
        assert meta["month"] == "2026-09" and meta["date_column"] == "published_date"
        assert meta["selection"] == {"kind": "month"} and meta["month_closed"] is True
        assert meta["source_generation"] == 1796950263206035 and meta["source_blob"] == SNAP_BLOB
        assert meta["created_at"] == CREATED_AT and meta["created_by"] == CREATED_BY
        for table in ARCHIVE_TABLES:
            assert meta["columns"][table] == [r[1] for r in src.execute(f"PRAGMA table_info({table})")]
        ids = [r[0] for r in src.execute("SELECT id FROM contents WHERE published_date LIKE '2026-09%' ORDER BY id")]
        assert meta["id_range"] == [ids[0], ids[-1]]
        assert meta["published_date_range"] == ["2026-09-01", "2026-09-30"]
        assert meta["counts"] == {
            "contents": 4,
            "content_embeddings": 4,
            "content_chunks": 5,
            "chunk_docs": 2,
            "by_source_type": {"news": 1, "telegram": 1, "twitter": 2},
        }
        assert meta["embedding_models"] == [
            {"table": "content_embeddings", "model": MODEL, "dimensions": 768, "rows": 4},
            {"table": "content_chunks", "model": MODEL, "dimensions": 768, "rows": 5},
        ]
        assert meta == manifest.as_dict()

        ddl = {r[0]: r[1] for r in src.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'")}
        arc_objects = {(r[0], r[1]): r[2] for r in arc.execute("SELECT type, name, sql FROM sqlite_master")}
        for table in ARCHIVE_TABLES:
            assert arc_objects[("table", table)] == ddl[table]
        assert {name for kind, name in arc_objects if kind == "table"} == {
            "contents",
            "content_embeddings",
            "content_chunks",
            "archive_meta",
            "sqlite_sequence",
        }
        assert not [key for key in arc_objects if key[0] in ("trigger", "view")]
        assert not [key for key in arc_objects if key[0] == "index" and not key[1].startswith("sqlite_autoindex")]
        assert arc.execute("PRAGMA page_size").fetchone()[0] == 16384
        assert arc.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    finally:
        arc.close()
        src.close()


def test_t9_extra_source_column_is_archived(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE contents ADD COLUMN extra TEXT")
    conn.execute("UPDATE contents SET extra = 'x-' || id WHERE published_date = '2026-09-15'")
    conn.commit()
    conn.close()
    manifest = export_file(db, "2026-09", tmp_path / "sep.sqlite")
    assert manifest.columns["contents"][-1] == "extra"
    arc = sqlite3.connect(tmp_path / "sep.sqlite")
    try:
        assert arc.execute("SELECT COUNT(*) FROM contents WHERE extra LIKE 'x-%'").fetchone()[0] == 1
    finally:
        arc.close()


# ---------------------------------------------------------------------------------------------
# T10 ~ T16 export
# ---------------------------------------------------------------------------------------------


def _ids(path: Path, sql: str) -> list[Any]:
    conn = sqlite3.connect(path)
    try:
        return [r[0] for r in conn.execute(sql)]
    finally:
        conn.close()


def test_t10_month_boundaries_and_related_rows(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    dest = tmp_path / "sep.sqlite"
    export_file(db, "2026-09", dest)
    assert _ids(dest, "SELECT published_date FROM contents ORDER BY published_date") == [
        "2026-09-01",
        "2026-09-15",
        "2026-09-20",
        "2026-09-30",
    ]
    sep_ids = set(_ids(dest, "SELECT id FROM contents"))
    assert set(_ids(dest, "SELECT content_id FROM content_embeddings")) == sep_ids
    assert set(_ids(dest, "SELECT content_id FROM content_chunks")) <= sep_ids
    # The neighbours' chunks (2026-08-31: 2 chunks, 2026-10-01: 1 chunk) are not in the September file.
    assert len(_ids(dest, "SELECT content_id FROM content_chunks")) == 5


def test_t11_content_ids_subset(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    sep = set(_ids(db, "SELECT id FROM contents WHERE published_date LIKE '2026-09%'"))
    aug = _ids(db, "SELECT id FROM contents WHERE published_date LIKE '2026-08%'")
    pick = sorted(sep)[:2]
    manifest = export_file(db, "2026-09", tmp_path / "sub.sqlite", content_ids=[*pick, *aug, 99999, pick[0]])
    assert manifest.selection == {"kind": "subset", "requested_ids": 4}
    assert _ids(tmp_path / "sub.sqlite", "SELECT id FROM contents ORDER BY id") == pick
    with pytest.raises(ArchiveError, match="없습니다"):
        export_file(db, "2026-09", tmp_path / "none.sqlite", content_ids=[*aug, 99999])
    assert not (tmp_path / "none.sqlite").exists()
    with pytest.raises(ArchiveError, match="비어"):
        export_file(db, "2026-09", tmp_path / "empty.sqlite", content_ids=[])


def test_t12_empty_month_raises_without_file(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    with pytest.raises(ArchiveError):
        export_file(db, "2026-07", tmp_path / "jul.sqlite")
    assert not (tmp_path / "jul.sqlite").exists()
    assert not (tmp_path / "jul.sqlite-journal").exists()


def test_t13_existing_dest_is_not_touched(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    dest = tmp_path / "sep.sqlite"
    dest.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        export_file(db, "2026-09", dest)
    assert dest.read_bytes() == b"keep me"


def test_t14_source_connection_and_file_untouched(tmp_path: Path) -> None:
    db = tmp_path / "src.db"
    cfg = make_db(db)
    before = file_sha256(db)  # every connection is closed here
    conn = get_connection(db, settings=cfg, read_only=True)
    try:
        conn.execute("BEGIN")
        conn.execute("SELECT COUNT(*) FROM contents").fetchone()
        with pytest.raises(ArchiveError, match="트랜잭션"):
            export_to(conn, "2026-09", tmp_path / "x.sqlite")
        assert not (tmp_path / "x.sqlite").exists()
        conn.execute("ROLLBACK")
        export_to(conn, "2026-09", tmp_path / "sep.sqlite")
        assert not conn.in_transaction
        assert [r[1] for r in conn.execute("PRAGMA database_list")] == ["main"]
    finally:
        conn.close()
    assert file_sha256(db) == before


def test_t15_one_read_snapshot_despite_concurrent_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T15: another connection commits right after the first table was read (deterministic hook, no sleep)."""
    db = tmp_path / "src.db"
    cfg = make_db(db)
    baseline = export_file(db, "2026-09", tmp_path / "baseline.sqlite")
    writer = get_connection(db, settings=cfg)
    calls: list[str] = []

    def concurrent_write(table: str) -> None:
        calls.append(table)
        if table != "contents":
            return
        add_doc(writer, url="https://x.com/late/1", date="2026-09-10", chunks=2)
        sep_id = writer.execute("SELECT MIN(id) FROM contents WHERE published_date LIKE '2026-09%'").fetchone()[0]
        writer.execute("UPDATE content_embeddings SET embedding = ? WHERE content_id = ?", (vector(0, "x"), sep_id))
        writer.execute("DELETE FROM content_chunks WHERE content_id = (SELECT MIN(content_id) FROM content_chunks)")
        writer.commit()

    monkeypatch.setattr(archive_mod, "_after_table_read", concurrent_write)
    src = get_connection(db, settings=cfg)
    try:
        during = export_to(src, "2026-09", tmp_path / "during.sqlite")
    finally:
        src.close()
    monkeypatch.setattr(archive_mod, "_after_table_read", lambda table: None)
    after = export_file(db, "2026-09", tmp_path / "after.sqlite")
    writer.close()

    assert calls == list(ARCHIVE_TABLES)
    assert during.content_sha256 == baseline.content_sha256
    assert during.counts == baseline.counts
    assert after.counts["contents"] == baseline.counts["contents"] + 1
    assert after.content_sha256 != baseline.content_sha256


def test_t16_failure_midway_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "src.db"
    cfg = make_db(db)

    def boom(table: str) -> None:
        if table == "content_embeddings":
            raise RuntimeError("injected write failure")

    monkeypatch.setattr(archive_mod, "_after_table_read", boom)
    conn = get_connection(db, settings=cfg, read_only=True)
    try:
        with pytest.raises(RuntimeError, match="injected"):
            export_to(conn, "2026-09", tmp_path / "sep.sqlite")
        assert not conn.in_transaction
    finally:
        conn.close()
    assert not (tmp_path / "sep.sqlite").exists()
    assert not (tmp_path / "sep.sqlite-journal").exists()
    monkeypatch.setattr(archive_mod, "_after_table_read", lambda table: None)
    with pytest.raises(sqlite3.OperationalError):
        export_file(db, "2026-09", tmp_path / "missing_dir" / "sep.sqlite")
    assert not (tmp_path / "missing_dir").exists()


# ---------------------------------------------------------------------------------------------
# T17 ~ T19 compression and verification
# ---------------------------------------------------------------------------------------------


def _exported_zst(tmp_path: Path) -> tuple[Path, Path, ArchiveManifest]:
    db = tmp_path / "src.db"
    make_db(db)
    raw = tmp_path / "sep.sqlite"
    manifest = export_file(db, "2026-09", raw)
    zst = tmp_path / "sep.sqlite.zst"
    compress_archive(raw, zst)
    return raw, zst, manifest


def test_t17_compress_round_trip_with_checksum_and_size(tmp_path: Path) -> None:
    raw, zst, manifest = _exported_zst(tmp_path)
    params = zstd.get_frame_parameters(zst.read_bytes()[:18])
    assert params.content_size == raw.stat().st_size
    assert params.has_checksum
    out = tmp_path / "round.sqlite"
    assert decompress_archive(zst, out) == raw.stat().st_size
    assert out.read_bytes() == raw.read_bytes()
    assert verify_archive_file(out) == manifest


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: b[: len(b) // 2] + bytes([b[len(b) // 2] ^ 0xFF]) + b[len(b) // 2 + 1 :], "checksum|orrupt"),
        (lambda b: b[:-100], "incomplete"),
        (lambda b: b + b"\x00" * 8, "after the end"),
    ],
    ids=["flip", "truncate", "append"],
)
def test_t18_damaged_compressed_file(tmp_path: Path, mutate: Any, message: str) -> None:
    _, zst, _ = _exported_zst(tmp_path)
    zst.write_bytes(mutate(zst.read_bytes()))
    out = tmp_path / "out.sqlite"
    with pytest.raises(ArchiveVerifyError, match=message):
        decompress_archive(zst, out)
    assert not out.exists()


def _edit(path: Path, *sql: str) -> None:
    conn = sqlite3.connect(path)
    try:
        for statement in sql:
            conn.execute(statement)
        conn.commit()
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("value", "contents 해시"),
        ("delete", "건수"),
        ("other_month", "달 밖"),
        ("orphan", "고아"),
        ("missing_key", "필수 키"),
        ("format_version", "형식 버전"),
        ("extra_column", "열 목록"),
        ("not_sqlite", "SQLite"),
    ],
)
def test_t19_verify_archive_file_detects_tampering(tmp_path: Path, case: str, message: str) -> None:
    raw, _, manifest = _exported_zst(tmp_path)
    first = manifest.id_range[0]
    if case == "value":
        _edit(raw, f"UPDATE contents SET title = title || '!' WHERE id = {first}")
    elif case == "delete":
        _edit(raw, f"DELETE FROM content_embeddings WHERE content_id = {first}")
    elif case == "other_month":
        _edit(
            raw,
            "INSERT INTO contents (id, canonical_url, url, source_type, source, source_label, published_date,"
            " published_at, title, clean_content, collected_ymd, created_at, updated_at) VALUES (99999, 'u:x', 'u:x',"
            " 'twitter', 's', 'S', '2026-10-01', '2026-10-01', 't', 'b', '20261001', 'c', 'u')",
        )
        rewrite_manifest(raw)
    elif case == "orphan":
        _edit(raw, "INSERT INTO content_embeddings VALUES (99999, 'gemini-embedding-001', 768, 'h', x'00', 'e')")
        rewrite_manifest(raw)
    elif case == "missing_key":
        _edit(raw, "DELETE FROM archive_meta WHERE key = 'created_by'")
    elif case == "format_version":
        rewrite_manifest(raw, format_version=2)
    elif case == "extra_column":
        _edit(raw, "ALTER TABLE contents ADD COLUMN extra TEXT")
    elif case == "not_sqlite":
        raw.write_bytes(b"not a database" * 100)
    with pytest.raises(ArchiveVerifyError, match=message):
        verify_archive_file(raw)


def test_t19_quick_check_failure_alone_rejects_the_file(tmp_path: Path) -> None:
    """I5-5 F6 (M40): a page that belongs to no b-tree ("never used") leaves every row readable and every hash
    right; only PRAGMA quick_check sees it, and its result must reject the file."""
    db = tmp_path / "src.db"
    make_db(db)
    path = tmp_path / "sep.sqlite"
    export_file(db, "2026-09", path)
    data = bytearray(path.read_bytes())
    page_count = int.from_bytes(data[28:32], "big")
    page_size = len(data) // page_count
    data += bytes(page_size)
    data[28:32] = (page_count + 1).to_bytes(4, "big")  # header database size now includes the orphan page
    path.write_bytes(bytes(data))
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0] == 4  # still readable
        assert "never used" in conn.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        conn.close()
    with pytest.raises(ArchiveVerifyError, match="quick_check"):
        verify_archive_file(path)


def test_t43_compare_with_db_reports_differences(tmp_path: Path) -> None:
    """Library half of T43 (verify --against-db): same month -> same; edited DB -> ids by kind of difference."""
    db = tmp_path / "src.db"
    cfg = make_db(db)
    raw = tmp_path / "sep.sqlite"
    manifest = export_file(db, "2026-09", raw)
    conn = get_connection(db, settings=cfg, read_only=True)
    try:
        same = archive_mod.compare_with_db(conn, raw, manifest)
    finally:
        conn.close()
    assert same.same and same.db_counts == {"contents": 4, "content_embeddings": 4, "content_chunks": 5}

    conn = get_connection(db, settings=cfg)
    try:
        ids = [r[0] for r in conn.execute("SELECT id FROM contents WHERE published_date LIKE '2026-09%' ORDER BY id")]
        conn.execute("UPDATE contents SET title = '수정' WHERE id = ?", (ids[0],))
        conn.execute("DELETE FROM content_chunks WHERE content_id = ? AND chunk_index = 0", (ids[-1],))
        conn.execute("DELETE FROM contents WHERE id = ?", (ids[1],))
        new_id = add_doc(conn, url="https://x.com/new/1", date="2026-09-09")
        conn.commit()
        diff = archive_mod.compare_with_db(conn, raw, manifest)
        assert not conn.in_transaction
    finally:
        conn.close()
    assert not diff.same
    assert diff.only_archive == [ids[1]] and diff.only_db == [new_id]
    assert diff.differ == sorted([ids[0], ids[-1]])


# ---------------------------------------------------------------------------------------------
# T20 ~ T28 GCS store (tests/fake_gcs.py)
# ---------------------------------------------------------------------------------------------


def test_t20_object_names() -> None:
    name = object_name(PREFIX, "2026-09", GEN)
    assert name == f"{PREFIX}/2026-09/part-{GEN}.sqlite.zst"
    assert parse_object_name(PREFIX, name) == ("2026-09", GEN)
    assert parse_object_name(PREFIX + "/", name) == ("2026-09", GEN)
    for bad in (
        f"{PREFIX}/2026-09/part-0.sqlite.zst",
        f"{PREFIX}/2026-09/part-012.sqlite.zst",
        f"{PREFIX}/2026-09/part-abc.sqlite.zst",
        f"{PREFIX}/2026-13/part-5.sqlite.zst",
        f"{PREFIX}/2026-09/part-local-abc.sqlite.zst",
        f"{PREFIX}/2026-09/part-5.sqlite",
        f"{PREFIX}/2026-09/part-5.sqlite.zst\n",
        "other/2026-09/part-5.sqlite.zst",
        f"{PREFIX}/x/2026-09/part-5.sqlite.zst",
        SNAP_BLOB,
    ):
        assert parse_object_name(PREFIX, bad) is None, bad
    for bad_generation in (0, -1, None, True):
        with pytest.raises(ArchiveError):
            object_name(PREFIX, "2026-09", bad_generation)  # type: ignore[arg-type]


def _store_setup(tmp_path: Path, month: str = "2026-09") -> tuple[ArchiveStore, Any, Path, ArchiveManifest]:
    db = tmp_path / "src.db"
    cfg = make_db(db) if not db.exists() else archive_settings(db)
    raw = tmp_path / f"{month}.sqlite"
    manifest = export_file(db, month, raw)
    zst = tmp_path / f"{month}.sqlite.zst"
    compress_archive(raw, zst)
    client = FakeStorageClient()
    return ArchiveStore(cfg, client), client.bucket("test-bucket"), zst, manifest


def test_t21_upload_creates_new_object_with_metadata(tmp_path: Path) -> None:
    store, bucket, zst, manifest = _store_setup(tmp_path)
    outcome = store.upload_part(zst, manifest)
    name = object_name(PREFIX, "2026-09", GEN)
    assert (outcome.action, outcome.name, outcome.object_generation) == ("uploaded", name, 1)
    assert outcome.crc32c == crc32c_b64(zst.read_bytes()) and outcome.size == zst.stat().st_size
    stored = bucket.get_blob(name)
    raw_size = (tmp_path / "2026-09.sqlite").stat().st_size
    assert stored.metadata == manifest.object_metadata(raw_size)
    assert stored.metadata["content-sha256"] == manifest.content_sha256
    assert stored.metadata["raw-bytes"] == str(raw_size)
    assert stored.metadata["tns-archive-format"] == "tns-month-archive/1"
    assert stored.content_type == "application/octet-stream"
    assert bucket.upload_requests[-1]["if_generation_match"] == 0
    assert bucket.upload_calls == [(name, 0)]
    assert len(json.dumps(stored.metadata)) < 1024


def test_t22_same_content_already_present_is_not_overwritten(tmp_path: Path) -> None:
    store, bucket, zst, manifest = _store_setup(tmp_path)
    store.upload_part(zst, manifest)
    name = object_name(PREFIX, "2026-09", GEN)
    data = bucket.objects[name].data
    outcome = store.upload_part(zst, manifest)
    assert (outcome.action, outcome.object_generation) == ("already_present", 1)
    assert bucket.generation_of(name) == 1 and bucket.objects[name].data == data
    assert [c[1] for c in bucket.upload_calls] == [0, 0]


def test_t23_different_content_conflict_keeps_existing_object(tmp_path: Path) -> None:
    store, bucket, zst, manifest = _store_setup(tmp_path)
    name = object_name(PREFIX, "2026-09", GEN)
    bucket.put_bytes(name, b"other", metadata={"content-sha256": "0" * 64})
    with pytest.raises(ArchiveObjectConflictError) as excinfo:
        store.upload_part(zst, manifest)
    assert excinfo.value.remote_sha256 == "0" * 64
    assert bucket.objects[name].data == b"other" and bucket.generation_of(name) == 1


def test_t24_lost_response_412_is_already_present(tmp_path: Path) -> None:
    store, bucket, zst, manifest = _store_setup(tmp_path)
    bucket.fail_upload_after_store = True
    outcome = store.upload_part(zst, manifest)
    assert outcome.action == "already_present"
    assert bucket.generation_of(object_name(PREFIX, "2026-09", GEN)) == 1
    # A non-412 upload error propagates.
    bucket.upload_error = RuntimeError("network down")
    with pytest.raises(RuntimeError, match="network"):
        store.upload_part(zst, replace(manifest, month="2026-10"))


def test_t25_no_source_generation_never_uploads(tmp_path: Path) -> None:
    store, bucket, zst, manifest = _store_setup(tmp_path)
    for bad in (None, 0):
        with pytest.raises(ArchiveError, match="source_generation"):
            store.upload_part(zst, replace(manifest, source_generation=bad))
    assert bucket.upload_requests == [] and bucket.objects == {}


@pytest.mark.parametrize("case", ["ok", "bytes", "crc32c", "metadata", "name_generation", "expected", "missing"])
def test_t26_verify_part(tmp_path: Path, case: str) -> None:
    store, bucket, zst, manifest = _store_setup(tmp_path)
    store.upload_part(zst, manifest)
    name = object_name(PREFIX, "2026-09", GEN)
    version = bucket.objects[name]
    expected = manifest
    if case == "bytes":  # a different (valid) archive with matching crc32c: caught by the manifest/metadata checks
        db = tmp_path / "src.db"
        other = export_file(db, "2026-10", tmp_path / "oct.sqlite")
        compress_archive(tmp_path / "oct.sqlite", tmp_path / "oct.zst")
        version.data = (tmp_path / "oct.zst").read_bytes()
        version.crc32c = crc32c_b64(version.data)
        assert other.month == "2026-10"
    elif case == "crc32c":
        version.crc32c = crc32c_b64(b"something else")
    elif case == "metadata":
        version.metadata = dict(version.metadata or {}, contents="999")
    elif case == "name_generation":
        name = object_name(PREFIX, "2026-09", GEN + 1)
        bucket.put_bytes(name, version.data, metadata=version.metadata)
    elif case == "expected":
        expected = replace(manifest, hashes=dict(manifest.hashes, content_sha256="f" * 64))
    elif case == "missing":
        name = object_name(PREFIX, "2026-08", GEN)
    work = tmp_path / "work"
    work.mkdir()
    if case == "ok":
        seen: list[str] = []
        verified = store.verify_part(name, work, expected=expected, inspect=lambda p, m: seen.append(m.month))
        assert verified.manifest.content_sha256 == manifest.content_sha256 and seen == ["2026-09"]
        assert verified.raw_bytes == (tmp_path / "2026-09.sqlite").stat().st_size
    else:
        with pytest.raises(ArchiveVerifyError):
            store.verify_part(name, work, expected=expected)
    assert list(work.iterdir()) == []


def test_t27_list_parts(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store, bucket, _, _ = _store_setup(tmp_path)
    names = [
        object_name(PREFIX, "2026-10", 7),
        object_name(PREFIX, "2026-09", 9),
        object_name(PREFIX, "2026-09", 8),
        object_name(PREFIX, "2025-11", 8),
    ]
    for n in names:
        bucket.put_bytes(n, b"x", metadata={"month": n.split("/")[-2]})
    bucket.put_bytes(f"{PREFIX}/2026-09/notes.txt", b"x")
    bucket.put_bytes(f"{PREFIX}-old/2026-09/part-1.sqlite.zst", b"x")
    bucket.put_bytes(SNAP_BLOB, b"snapshot")
    with caplog.at_level("WARNING", logger="app.db.archive"):
        parts = store.list_parts()
    assert [(p.month, p.source_generation) for p in parts] == [
        ("2025-11", 8),
        ("2026-09", 8),
        ("2026-09", 9),
        ("2026-10", 7),
    ]
    assert parts[0].metadata == {"month": "2025-11"} and parts[0].size == 1 and parts[0].object_generation == 1
    assert "notes.txt" in caplog.text and "-old" not in caplog.text
    assert [p.month for p in store.list_parts(months=["2026-09", "2026-12"])] == ["2026-09", "2026-09"]
    assert store.list_parts(months=[]) == []


def test_t28_no_delete_rewrite_or_compose_and_snapshot_untouched(tmp_path: Path) -> None:
    for module in ("archive.py", "archive_cli.py"):
        path = Path(archive_mod.__file__).with_name(module)
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8")
        for needle in (".delete(", "rewrite(", "compose("):
            assert needle not in source, (module, needle)
    store, bucket, zst, manifest = _store_setup(tmp_path)
    bucket.put_bytes(SNAP_BLOB, b"snapshot bytes")
    store.upload_part(zst, manifest)
    assert bucket.generation_of(SNAP_BLOB) == 1 and bucket.objects[SNAP_BLOB].data == b"snapshot bytes"
    with pytest.raises(ValueError, match="snapshot object"):
        ArchiveStore(replace(store.settings, gcs_archive_prefix="search_db"), FakeStorageClient())


# ---------------------------------------------------------------------------------------------
# T29 ~ T35 restore
# ---------------------------------------------------------------------------------------------


def restore(
    target: Path, archives: list[tuple[Path, ArchiveManifest]], *, policy: str = "abort", **kwargs: Any
) -> tuple[Any, Any]:
    """plan_restore + apply_restore on an app connection to target (returns plan, report or raises)."""
    cfg = archive_settings(target)
    if not target.exists():
        init_db(target, settings=cfg)
    conn = get_connection(target, settings=cfg)
    try:
        plan = plan_restore(
            conn,
            archives,
            embedding_model=kwargs.pop("embedding_model", MODEL),
            embedding_dim=kwargs.pop("embedding_dim", 768),
            policy=policy,
            allow_model_mismatch=kwargs.pop("allow_model_mismatch", False),
        )
        report = apply_restore(conn, plan, **kwargs)
        return plan, report
    finally:
        conn.close()


def fts_ids(db: Path, query: str) -> tuple[list[int], list[int]]:
    conn = sqlite3.connect(db)
    try:
        tri = [
            r[0] for r in conn.execute("SELECT rowid FROM contents_fts WHERE contents_fts MATCH ? ORDER BY 1", (query,))
        ]
        word = [
            r[0]
            for r in conn.execute(
                "SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH ? ORDER BY 1", (query,)
            )
        ]
        return tri, word
    finally:
        conn.close()


def fts_integrity(db: Path) -> None:
    conn = sqlite3.connect(db)
    try:
        conn.execute("INSERT INTO contents_fts(contents_fts) VALUES ('integrity-check')")
        conn.execute("INSERT INTO contents_fts_word(contents_fts_word) VALUES ('integrity-check')")
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        conn.close()


def month_hash(db: Path, manifest: ArchiveManifest) -> str:
    conn = sqlite3.connect(db)
    try:
        ids_sql = "SELECT id FROM main.contents WHERE substr(published_date, 1, 7) = ?"
        hashes = compute_hashes(conn, manifest.columns, content_ids_sql=ids_sql, params=(manifest.month,))
        return manifest_hashes(hashes)["content_sha256"]
    finally:
        conn.close()


def _source_with_archive(
    tmp_path: Path, month: str = "2026-09", docs: list[dict[str, Any]] | None = None
) -> tuple[Path, Path, ArchiveManifest]:
    db = tmp_path / "src.db"
    make_db(db, docs)
    raw = tmp_path / f"{month}.sqlite"
    return db, raw, export_file(db, month, raw)


def test_t29_restore_into_empty_db(tmp_path: Path) -> None:
    _, raw, manifest = _source_with_archive(tmp_path)
    target = tmp_path / "view.db"
    plan, report = restore(target, [(raw, manifest)])
    assert plan.files[0].counts == {
        "new": 4,
        "identical": 0,
        "changed": 0,
        "id_taken": 0,
        "url_elsewhere": 0,
        "superseded": 0,
    }
    assert (report.written_rows, report.new_rows, report.replaced_rows) == (4, 4, 0)
    assert report.hash_checked == [raw.name] and report.fts_optimize_seconds is not None
    assert month_hash(target, manifest) == manifest.content_sha256
    hbm_id = _ids(raw, "SELECT id FROM contents WHERE title = 'HBM 공급'")
    assert fts_ids(target, "HBM") == (hbm_id, hbm_id)
    assert len(fts_ids(target, "가나다라")[0]) == 4
    fts_integrity(target)
    conn = sqlite3.connect(target)
    try:
        assert conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'contents'").fetchone()[0] == max(
            manifest.id_range
        )
    finally:
        conn.close()


def test_t30_restoring_again_writes_nothing_and_keeps_marker(tmp_path: Path) -> None:
    _, raw, manifest = _source_with_archive(tmp_path)
    target = tmp_path / "view.db"
    restore(target, [(raw, manifest)])
    remote = RemoteSnapshot(gcs_uri="gs://test-bucket/" + SNAP_BLOB, generation=7, size=1, updated=None)
    write_marker(target, remote)
    assert is_unchanged(target, remote)
    before = (target.stat().st_size, target.stat().st_mtime_ns, file_sha256(target))
    plan, report = restore(target, [(raw, manifest)])
    assert plan.files[0].counts["identical"] == 4 and plan.write_rows == 0
    assert report.written_rows == 0 and report.fts_optimize_seconds is None
    assert report.hash_checked == [raw.name]
    assert (target.stat().st_size, target.stat().st_mtime_ns, file_sha256(target)) == before
    assert is_unchanged(target, remote)


def _conflict_db(tmp_path: Path) -> tuple[Path, Path, ArchiveManifest, dict[str, int]]:
    """§4.4 conflicts: changed x2 (body edit dropping chunks via trigger, title edit), id_taken, url_elsewhere, new."""
    db, raw, manifest = _source_with_archive(tmp_path, docs=STANDARD_DOCS + [{"url": "u:extra", "date": "2026-09-25"}])
    target = tmp_path / "target.db"
    restore(target, [(raw, manifest)])
    ids = _ids(raw, "SELECT id FROM contents ORDER BY id")
    body_id = _ids(raw, "SELECT content_id FROM content_chunks GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1")[0]
    rest = [i for i in ids if i != body_id]
    title_id, taken_id, moved_id = rest[0], rest[1], rest[2]
    conn = get_connection(target, settings=archive_settings(target))
    try:
        conn.execute("UPDATE contents SET clean_content = clean_content || ' 수정본문' WHERE id = ?", (body_id,))
        conn.execute("UPDATE contents SET title = '수정제목' WHERE id = ?", (title_id,))
        conn.execute("UPDATE contents SET canonical_url = 'https://other/taken' WHERE id = ?", (taken_id,))
        url = conn.execute("SELECT canonical_url FROM contents WHERE id = ?", (moved_id,)).fetchone()[0]
        conn.execute("DELETE FROM contents WHERE id = ?", (moved_id,))
        moved_new = add_doc(conn, url=url, date="2026-09-02", doc_id=9000)
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM content_chunks WHERE content_id = ?", (body_id,)).fetchone()[0] == 0
    finally:
        conn.close()
    roles = {"body": body_id, "title": title_id, "taken": taken_id, "moved": moved_id, "moved_new": moved_new}
    return target, raw, manifest, roles


def test_t31_conflicts_abort_skip_replace(tmp_path: Path) -> None:
    target, raw, manifest, roles = _conflict_db(tmp_path)
    before = file_sha256(target)

    with pytest.raises(RestoreConflictError, match="충돌 4건"):
        restore(target, [(raw, manifest)])
    assert file_sha256(target) == before

    cfg = archive_settings(target)
    conn = get_connection(target, settings=cfg, read_only=True)
    try:
        plan = plan_restore(conn, [(raw, manifest)], embedding_model=MODEL, embedding_dim=768)
    finally:
        conn.close()
    rows = plan.files[0].rows
    assert rows["changed"] == sorted([roles["body"], roles["title"]])
    assert rows["id_taken"] == [roles["taken"]] and rows["url_elsewhere"] == [roles["moved"]]
    assert rows["new"] == [] and plan.blocked and plan.blocking_rows == 4

    # skip: nothing to write here (no new rows); the DB stays as it is.
    plan, report = restore(target, [(raw, manifest)], policy="skip")
    assert not plan.blocked and report.written_rows == 0 and report.hash_not_checked == [raw.name]
    assert file_sha256(target) == before

    # replace: the two changed documents come back from the archive, the other two conflicts stay.
    plan, report = restore(target, [(raw, manifest)], policy="replace")
    assert (report.replaced_rows, report.new_rows) == (2, 0)
    conn = sqlite3.connect(target)
    try:
        title = conn.execute("SELECT title FROM contents WHERE id = ?", (roles["title"],)).fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM content_chunks WHERE content_id = ?", (roles["body"],)).fetchone()
        taken = conn.execute("SELECT canonical_url FROM contents WHERE id = ?", (roles["taken"],)).fetchone()[0]
        moved = conn.execute("SELECT COUNT(*) FROM contents WHERE id IN (?, ?)", (roles["moved"], roles["moved_new"]))
        moved_count = moved.fetchone()[0]
    finally:
        conn.close()
    assert title != "수정제목" and chunks[0] == 3
    assert taken == "https://other/taken" and moved_count == 1
    assert fts_ids(target, "수정본문") == ([], []) and fts_ids(target, "수정제목") == ([], [])
    fts_integrity(target)


def test_t31_skip_writes_only_new_rows(tmp_path: Path) -> None:
    target, raw, manifest, roles = _conflict_db(tmp_path)
    conn = get_connection(target, settings=archive_settings(target))
    gone = [i for i in _ids(raw, "SELECT id FROM contents") if i not in roles.values()][0]
    conn.execute("DELETE FROM contents WHERE id = ?", (gone,))
    conn.commit()
    conn.close()
    plan, report = restore(target, [(raw, manifest)], policy="skip")
    assert plan.files[0].rows["new"] == [gone] and report.new_rows == 1 and report.replaced_rows == 0
    conn = sqlite3.connect(target)
    try:
        assert conn.execute("SELECT title FROM contents WHERE id = ?", (roles["title"],)).fetchone()[0] == "수정제목"
        assert conn.execute("SELECT COUNT(*) FROM content_embeddings WHERE content_id = ?", (gone,)).fetchone()[0] == 1
    finally:
        conn.close()
    fts_integrity(target)


def test_t32_two_files_of_the_same_month_newest_wins(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    cfg = make_db(
        src,
        [
            {"url": "u:A", "date": "2026-09-01", "doc_id": 10},
            {"url": "u:B", "date": "2026-09-02", "doc_id": 11, "chunks": 1},
            {"url": "u:C", "date": "2026-09-03", "doc_id": 12},
            {"url": "u:E", "date": "2026-09-04", "doc_id": 50},
        ],
    )
    g1 = export_file(src, "2026-09", tmp_path / "g1.sqlite", source_generation=100)
    conn = get_connection(src, settings=cfg)
    conn.execute("UPDATE contents SET title = 'G2 제목' WHERE id = 11")
    conn.execute("DELETE FROM contents WHERE id IN (12, 50)")
    add_doc(conn, url="u:D", date="2026-09-05", doc_id=60)
    add_doc(conn, url="u:E", date="2026-09-04", doc_id=51)  # same URL, new id (re-collected)
    conn.commit()
    conn.close()
    g2 = export_file(src, "2026-09", tmp_path / "g2.sqlite", source_generation=200)

    target = tmp_path / "view.db"
    plan, report = restore(target, [(tmp_path / "g1.sqlite", g1), (tmp_path / "g2.sqlite", g2)])
    assert [f.manifest.source_generation for f in plan.files] == [200, 100]
    assert plan.files[0].counts["new"] == 4
    assert plan.files[1].rows["new"] == [12] and plan.files[1].rows["superseded"] == [10, 11, 50]
    assert report.hash_checked == ["g2.sqlite"] and report.hash_not_checked == ["g1.sqlite"]
    assert _ids(target, "SELECT id FROM contents ORDER BY id") == [10, 11, 12, 51, 60]
    assert _ids(target, "SELECT title FROM contents WHERE id = 11") == ["G2 제목"]
    fts_integrity(target)

    plan, report = restore(target, [(tmp_path / "g1.sqlite", g1), (tmp_path / "g2.sqlite", g2)])
    assert report.written_rows == 0 and not plan.blocked
    assert plan.files[0].counts["identical"] == 4
    assert plan.files[1].rows["identical"] == [12] and plan.files[1].rows["superseded"] == [10, 11, 50]


def test_t33_schema_and_model_checks(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    db, raw, manifest = _source_with_archive(tmp_path)
    # Archive column missing in the target.
    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE contents ADD COLUMN extra TEXT")
    conn.commit()
    conn.close()
    extra = export_file(db, "2026-09", tmp_path / "extra.sqlite")
    with pytest.raises(RestoreConflictError, match="contents.extra"):
        restore(tmp_path / "a.db", [(tmp_path / "extra.sqlite", extra)])

    # Target-only NOT NULL column without default: refused; with a default: allowed.
    strict = tmp_path / "strict.db"
    schema = SCHEMA_PATH.read_text(encoding="utf-8").replace(
        "    updated_at TEXT NOT NULL\n);", "    updated_at TEXT NOT NULL,\n    must TEXT NOT NULL\n);", 1
    )
    conn = sqlite3.connect(strict)
    conn.executescript(schema)
    conn.close()
    with pytest.raises(RestoreConflictError, match="contents.must"):
        restore(strict, [(raw, manifest)])
    lenient = tmp_path / "lenient.db"
    init_db(lenient, settings=archive_settings(lenient))
    conn = sqlite3.connect(lenient)
    conn.execute("ALTER TABLE contents ADD COLUMN opt TEXT NOT NULL DEFAULT 'd'")
    conn.commit()
    conn.close()
    _, report = restore(lenient, [(raw, manifest)])
    assert report.new_rows == 4 and _ids(lenient, "SELECT DISTINCT opt FROM contents") == ["d"]

    # Embedding model / dimension different from the settings.
    with pytest.raises(RestoreConflictError, match="allow-model-mismatch"):
        restore(tmp_path / "m.db", [(raw, manifest)], embedding_model="other")
    with caplog.at_level("WARNING", logger="app.db.archive"):
        plan, report = restore(tmp_path / "m2.db", [(raw, manifest)], embedding_dim=3072, allow_model_mismatch=True)
    assert report.new_rows == 4 and plan.warnings and "유료" in caplog.text


def test_t34_failure_in_second_file_rolls_back_only_that_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "src.db"
    make_db(db)
    aug = export_file(db, "2026-08", tmp_path / "aug.sqlite", created_at="2026-12-11T00:00:02+00:00")
    sep = export_file(db, "2026-09", tmp_path / "sep.sqlite", created_at="2026-12-11T00:00:01+00:00")
    archives = [(tmp_path / "sep.sqlite", sep), (tmp_path / "aug.sqlite", aug)]

    def fail(label: str, step: str) -> None:
        if label == "sep.sqlite" and step == "embeddings":
            raise RuntimeError("injected failure")

    monkeypatch.setattr(archive_mod, "_before_restore_step", fail)
    target = tmp_path / "view.db"
    cfg = archive_settings(target)
    init_db(target, settings=cfg)
    conn = get_connection(target, settings=cfg)
    try:
        plan = plan_restore(conn, archives, embedding_model=MODEL, embedding_dim=768, policy="abort")
        with pytest.raises(RuntimeError, match="injected"):
            apply_restore(conn, plan)
        # The restoring connection itself: the archive is detached and no transaction is left open.
        assert [r[1] for r in conn.execute("PRAGMA database_list")] == ["main"]
        assert not conn.in_transaction
    finally:
        conn.close()
    assert _ids(target, "SELECT published_date FROM contents") == ["2026-08-31"]
    assert _ids(target, "SELECT COUNT(*) FROM content_embeddings") == [1]

    monkeypatch.setattr(archive_mod, "_before_restore_step", lambda label, step: None)
    plan, report = restore(target, archives)
    assert [f.label for f in plan.files] == ["aug.sqlite", "sep.sqlite"]
    assert plan.files[0].counts["identical"] == 1 and plan.files[1].counts["new"] == 4
    assert report.hash_checked == ["aug.sqlite", "sep.sqlite"]
    fts_integrity(target)


def test_t35_no_conflict_resolution_inserts_in_source() -> None:
    source = Path(archive_mod.__file__).read_text(encoding="utf-8").upper()
    for needle in ("INSERT OR REPLACE", "REPLACE INTO", "INSERT OR IGNORE"):
        assert needle not in source, needle
