"""I5-5 독립 검증(테스트 담당)이 돌연변이 확인에서 찾은 빈틈을 메우는 테스트.

- 412 를 받았는데 기존 객체에 content-sha256 메타데이터가 없거나 다른 키로만 있으면 "같은 내용"이 아니라 충돌이다.
- 올린 직후 객체의 crc32c 가 로컬 파일과 다르면 실패로 보고하고, 객체는 지우지 않는다.
- 복원 쓰기 트랜잭션 안의 "쓴 행 대조"가 어긋나면 그 파일의 쓰기를 모두 되돌린다.
- 복원 뒤 해시 확인은 이번에 쓰지 않은(같음으로 분류된) 행이 바뀐 것도 잡는다.
- 글 행은 같고 임베딩·청크만 다른 글은 "같음"이 아니라 "다름"이다(replace 로 되돌아온다).
- export --db 는 내보내는 동안 DB 파일이 바뀌면(마커 지문 불일치) 만든 part-<G> 파일을 지우고 실패한다.
No real GCS or Gemini call (tests/fake_gcs.py, arbitrary embedding bytes).
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

import app.db.archive as archive_mod
import tests.fake_gcs as fake_gcs_mod
from app.db.archive import ArchiveObjectConflictError, ArchiveVerifyError, RestoreConflictError, object_name
from app.db.connection import get_connection, init_db
from app.db.pull_snapshot_cli import RemoteSnapshot, write_marker
from app.db.snapshot import compress_file
from tests.fake_gcs import FakeStorageClient
from tests.test_archive import (
    GEN,
    PREFIX,
    SNAP_BLOB,
    _ids,
    _source_with_archive,
    _store_setup,
    archive_settings,
    make_db,
    restore,
)
from tests.test_archive_cli import CLI_DOCS, CliEnv


@pytest.mark.parametrize(
    "metadata",
    [None, {}, {"Content-Sha256": "x"}, {"content_sha256": "x"}],
    ids=["no_metadata", "empty", "other_case", "underscore"],
)
def test_412_without_content_sha256_metadata_is_a_conflict(tmp_path: Path, metadata: dict[str, str] | None) -> None:
    store, bucket, zst, manifest = _store_setup(tmp_path)
    name = object_name(PREFIX, "2026-09", GEN)
    if metadata is not None and "x" in metadata.values():
        metadata = {k: manifest.content_sha256 for k in metadata}  # right value under a key that is not ours
    bucket.put_bytes(name, b"someone else's object", metadata=metadata)
    with pytest.raises(ArchiveObjectConflictError) as excinfo:
        store.upload_part(zst, manifest)
    assert excinfo.value.remote_sha256 is None
    assert bucket.objects[name].data == b"someone else's object" and bucket.generation_of(name) == 1
    assert [r["if_generation_match"] for r in bucket.upload_requests] == [0]


def test_crc32c_mismatch_right_after_upload_fails_and_keeps_the_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, bucket, zst, manifest = _store_setup(tmp_path)
    monkeypatch.setattr(fake_gcs_mod, "crc32c_b64", lambda data: "AAAAAA==")  # server reports another checksum
    with pytest.raises(ArchiveVerifyError, match="crc32c"):
        store.upload_part(zst, manifest)
    name = object_name(PREFIX, "2026-09", GEN)
    assert name in bucket.objects and bucket.generation_of(name) == 1  # left for a human, never deleted


def test_written_row_check_rolls_back_the_whole_file(tmp_path: Path) -> None:
    _, raw, manifest = _source_with_archive(tmp_path)
    target = tmp_path / "view.db"
    init_db(target, settings=archive_settings(target))
    conn = sqlite3.connect(target)
    conn.execute(
        "CREATE TRIGGER tamper AFTER INSERT ON content_embeddings BEGIN "
        "UPDATE content_embeddings SET embedded_at = 'tampered' WHERE content_id = NEW.content_id; END"
    )
    conn.commit()
    conn.close()
    with pytest.raises(ArchiveVerifyError, match="쓴 행 대조"):
        restore(target, [(raw, manifest)])
    assert _ids(target, "SELECT COUNT(*) FROM contents") == [0]
    assert _ids(target, "SELECT COUNT(*) FROM content_embeddings") == [0]
    assert _ids(target, "SELECT COUNT(*) FROM contents_fts") == [0]


def test_post_restore_hash_check_sees_a_changed_row_that_was_not_written(tmp_path: Path) -> None:
    _, raw, manifest = _source_with_archive(tmp_path)
    target = tmp_path / "view.db"
    restore(target, [(raw, manifest)])
    gone, other = _ids(raw, "SELECT id FROM contents ORDER BY id")[:2]
    conn = get_connection(target, settings=archive_settings(target))
    conn.execute("DELETE FROM contents WHERE id = ?", (gone,))
    conn.execute(
        f"CREATE TRIGGER tamper AFTER INSERT ON contents BEGIN "
        f"UPDATE contents SET title = title || '!' WHERE id = {int(other)}; END"
    )
    conn.commit()
    conn.close()
    with pytest.raises(ArchiveVerifyError, match="복원 뒤"):
        restore(target, [(raw, manifest)])


def test_same_document_whose_embedding_or_chunks_differ_is_changed(tmp_path: Path) -> None:
    _, raw, manifest = _source_with_archive(tmp_path)
    target = tmp_path / "view.db"
    restore(target, [(raw, manifest)])
    chunked = _ids(raw, "SELECT content_id FROM content_chunks GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1")[0]
    other = [i for i in _ids(raw, "SELECT id FROM contents ORDER BY id") if i != chunked][0]
    conn = get_connection(target, settings=archive_settings(target))
    conn.execute("DELETE FROM content_chunks WHERE content_id = ?", (chunked,))  # contents row untouched
    conn.execute("UPDATE content_embeddings SET embedding = zeroblob(1536) WHERE content_id = ?", (other,))
    conn.commit()
    conn.close()
    with pytest.raises(RestoreConflictError, match="충돌 2건"):
        restore(target, [(raw, manifest)])
    plan, report = restore(target, [(raw, manifest)], policy="replace")
    assert plan.files[0].rows["changed"] == sorted([chunked, other]) and report.replaced_rows == 2
    assert report.hash_checked == [raw.name]
    assert _ids(target, f"SELECT COUNT(*) FROM content_chunks WHERE content_id = {int(chunked)}") == [3]


# ---------------------------------------------------------------------------------------------
# CLI: export --db re-checks the snapshot marker after exporting
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def cli_env(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> CliEnv:
    """Same set-up as test_archive_cli.env (a small DB, its zstd snapshot in fake GCS at generation GEN)."""
    src = tmp_path / "src.db"
    make_db(src, CLI_DOCS)
    compress_file(src, tmp_path / "snap.zst", "zstd")
    client = FakeStorageClient()
    bucket = client.bucket("test-bucket")
    bucket._last_generation[SNAP_BLOB] = GEN - 1
    bucket.put_bytes(SNAP_BLOB, (tmp_path / "snap.zst").read_bytes())
    (tmp_path / "snap.zst").unlink()
    out, work = tmp_path / "out", tmp_path / "work"
    work.mkdir()
    cfg = archive_settings(tmp_path / "local" / "news_search.db")
    return CliEnv(tmp_path, src, client, bucket, cfg, out, work, capsys)


def test_export_removes_its_file_when_the_db_changes_during_the_export(
    cli_env: CliEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = cli_env
    write_marker(env.src, RemoteSnapshot(gcs_uri=f"gs://test-bucket/{SNAP_BLOB}", generation=GEN, size=1, updated=None))

    def touch(table: str) -> None:
        if table == "content_chunks":  # inside the export: the DB file changes behind the marker
            st = env.src.stat()
            os.utime(env.src, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    monkeypatch.setattr(archive_mod, "_after_table_read", touch)
    assert env.run("export", "--db", str(env.src), "--months", "2026-11", *env.dirs) == 1
    assert not env.out.exists() or not list(env.out.rglob("*.sqlite.zst"))
    assert "내보내는 동안 DB 가 바뀌었습니다" in env.output()


def test_export_refuses_a_value_whose_storage_class_differs_from_the_column_affinity(tmp_path: Path) -> None:
    """A TEXT column holding an INTEGER (possible after a schema edit) becomes TEXT in the archive's table:
    the re-hash of the closed file must catch that and leave no file behind."""
    src = tmp_path / "src.db"
    cfg = make_db(src, [{"url": "u:a", "date": "2026-09-01"}])
    conn = sqlite3.connect(src)
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'contents'").fetchone()[0]
    assert "title TEXT" in sql
    conn.execute("PRAGMA writable_schema = ON")
    conn.execute("UPDATE sqlite_master SET sql = ? WHERE name = 'contents'", (sql.replace("title TEXT", "title ANY", 1),))
    conn.commit()
    conn.close()
    conn = sqlite3.connect(src)
    conn.execute("UPDATE contents SET title = 12345")
    conn.execute("PRAGMA writable_schema = ON")
    conn.execute("UPDATE sqlite_master SET sql = ? WHERE name = 'contents'", (sql,))
    conn.commit()
    conn.close()
    conn = sqlite3.connect(src)
    assert conn.execute("SELECT typeof(title) FROM contents").fetchone()[0] == "integer"
    conn.close()

    dest = tmp_path / "a.sqlite"
    conn = get_connection(src, settings=cfg, read_only=True)
    try:
        with pytest.raises(ArchiveVerifyError, match="contents"):
            archive_mod.export_month(conn, "2026-09", dest, source_generation=GEN, source_blob=SNAP_BLOB)
    finally:
        conn.close()
    assert not dest.exists()
