"""I5-5 §7.1 T36 ~ T46: the archive CLI (app.db.archive_cli) and scripts/archive_db.sh.

GCS is tests/fake_gcs.py holding a zstd snapshot of a small init_db DB; ``today`` is injected (2026-12-11, UTC).
No real GCS, no Gemini, no network.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import pytest
from google.auth.exceptions import DefaultCredentialsError

from app.config import Settings
from app.db.archive import decompress_archive, read_manifest
from app.db.archive_cli import main
from app.db.connection import get_connection
from app.db.pull_snapshot_cli import RemoteSnapshot, write_marker
from app.db.snapshot import compress_file
from tests.fake_gcs import FakeGcsBucket, FakeStorageClient, crc32c_b64
from tests.test_archive import GEN, PREFIX, SNAP_BLOB, archive_settings, make_db

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
ARCHIVE_SCRIPT = PROJECT_ROOT / "scripts" / "archive_db.sh"
PULL_SCRIPT = PROJECT_ROOT / "scripts" / "pull_prod_db.sh"
TODAY = dt.date(2026, 12, 11)
CLOSED = ["2025-11", "2026-10", "2026-11"]

CLI_DOCS: list[dict[str, Any]] = [
    {"url": "u:n1", "date": "2025-11-03"},
    {"url": "u:o1", "date": "2026-10-01", "chunks": 1},
    {"url": "u:o2", "date": "2026-10-31", "source_type": "news"},
    {"url": "u:v1", "date": "2026-11-01", "source_type": "telegram", "chunks": 2},
    {"url": "u:v2", "date": "2026-11-15"},
    {"url": "u:v3", "date": "2026-11-30", "title": "HBM 공급"},
    {"url": "u:d1", "date": "2026-12-02"},
]


@dataclass
class CliEnv:
    tmp: Path
    src: Path
    client: FakeStorageClient
    bucket: FakeGcsBucket
    cfg: Settings
    out: Path
    work: Path
    capsys: pytest.CaptureFixture[str]

    @property
    def dirs(self) -> list[str]:
        return ["--out-dir", str(self.out), "--work-dir", str(self.work)]

    def run(self, *argv: str, confirm: Callable[[str], bool] | None = None, settings: Settings | None = None) -> int:
        return main(list(argv), storage_client=self.client, today=TODAY, settings=settings or self.cfg, confirm=confirm)

    def output(self) -> str:
        """The log text of the last commands (stderr). Their stdout must be empty: only results go there."""
        captured = self.capsys.readouterr()
        assert captured.out == "", captured.out
        return captured.err

    def stdout(self) -> str:
        """The results of the last commands (stdout: list table / JSON); logs are discarded."""
        return self.capsys.readouterr().out

    def archive_objects(self) -> list[str]:
        return sorted(n for n in self.bucket.objects if n.startswith(PREFIX + "/"))

    def name(self, month: str, generation: int = GEN) -> str:
        return f"{PREFIX}/{month}/part-{generation}.sqlite.zst"


@pytest.fixture
def env(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> CliEnv:
    src = tmp_path / "src.db"
    make_db(src, CLI_DOCS)
    compress_file(src, tmp_path / "snap.zst", "zstd")  # every connection to src is closed
    client = FakeStorageClient()
    bucket = client.bucket("test-bucket")
    bucket._last_generation[SNAP_BLOB] = GEN - 1  # the snapshot object gets a realistic generation (GEN)
    bucket.put_bytes(SNAP_BLOB, (tmp_path / "snap.zst").read_bytes())
    (tmp_path / "snap.zst").unlink()
    out, work = tmp_path / "out", tmp_path / "work"
    work.mkdir()
    cfg = archive_settings(tmp_path / "local" / "news_search.db")
    return CliEnv(tmp_path, src, client, bucket, cfg, out, work, capsys)


def _local_copies(out: Path) -> list[str]:
    return sorted(str(p.relative_to(out)) for p in out.rglob("*.sqlite.zst")) if out.exists() else []


def _manifest_of(zst: Path, tmp: Path) -> Any:
    raw = tmp / (zst.name + ".check.sqlite")
    decompress_archive(zst, raw)
    try:
        return read_manifest(raw)
    finally:
        raw.unlink()


# ---------------------------------------------------------------------------------------------
# T36 ~ T39 upload / export
# ---------------------------------------------------------------------------------------------


def test_t36_upload_dry_run(env: CliEnv) -> None:
    env.bucket.put_bytes(env.name("2026-10", 5), b"older part", metadata={"content-sha256": "a" * 64})
    before = dict(env.bucket.objects)
    assert env.run("upload", "--closed", "-n", *env.dirs) == 0
    out = env.output()
    assert "dry-run" in out and f"generation {GEN}" in out and "UTC 2026-12-11, 유예 5일" in out
    # The plan table lists exactly the closed months (no 2026-12); read the rows, not the line prefix (wall clock).
    assert re.findall(r"(?<![\d-])(\d{4}-\d{2}) +(?:[\d,]+|-) +(?:[\d,]+|-) +(?:[\d,]+|-) +(?:\S+ MiB|-) ", out) == CLOSED
    assert re.search(r"2026-10 .*이미 보관됨, 건너뜀 \(part-5\.sqlite\.zst\)", out)
    assert len(re.findall(r"새로 올림$", out, re.M)) == 2
    assert _local_copies(env.out) == [f"2025-11/part-{GEN}.sqlite.zst", f"2026-11/part-{GEN}.sqlite.zst"]
    assert env.bucket.objects == before and env.bucket.upload_requests == []
    assert list(env.work.iterdir()) == []

    # An explicit range shows months without documents as "0건".
    assert env.run("upload", "--months", "2026-09..2026-11", "-n", *env.dirs) == 0
    assert re.search(r"2026-09 .*0건, 건너뜀", env.output())


def test_t37_upload_then_rerun_and_include_archived(env: CliEnv) -> None:
    snapshot = env.bucket.objects[SNAP_BLOB]
    assert env.run("upload", "--closed", "-y", *env.dirs) == 0
    out = env.output()
    assert env.archive_objects() == [env.name(m) for m in CLOSED]
    for month in CLOSED:
        meta = env.bucket.objects[env.name(month)].metadata or {}
        assert meta["month"] == month and meta["source-generation"] == str(GEN)
        local = env.out / month / f"part-{GEN}.sqlite.zst"
        assert meta["content-sha256"] == _manifest_of(local, env.tmp).content_sha256
        assert env.bucket.objects[env.name(month)].data == local.read_bytes()
        assert re.search(rf"{month} part-{GEN}\.sqlite\.zst 올림 → 검증 완료", out)
        assert f"목록: {month} part-{GEN}.sqlite.zst" in out
    assert "완료: 올림 3 · 이미 있음(검증만) 0 · 실패 0" in out
    assert [r["if_generation_match"] for r in env.bucket.upload_requests] == [0, 0, 0]
    assert env.bucket.objects[SNAP_BLOB] is snapshot and env.bucket.generation_of(SNAP_BLOB) == GEN
    assert list(env.work.iterdir()) == []

    assert env.run("upload", "--closed", "-y", *env.dirs) == 0
    out = env.output()
    assert len(re.findall(r"이미 보관됨, 건너뜀", out)) == 3 and "올릴 것이 없습니다" in out
    assert env.archive_objects() == [env.name(m) for m in CLOSED] and len(env.bucket.upload_requests) == 3

    assert env.run("upload", "--closed", "--include-archived", "-y", *env.dirs) == 0
    out = env.output()
    assert len(re.findall(r"같은 내용 있음\(검증만\)", out)) == 3
    assert "완료: 올림 0 · 이미 있음(검증만) 3 · 실패 0" in out
    assert env.archive_objects() == [env.name(m) for m in CLOSED] and len(env.bucket.upload_requests) == 3
    assert list(env.work.iterdir()) == []


def test_t38_same_generation_different_content_blocks_every_month(env: CliEnv) -> None:
    env.bucket.put_bytes(env.name("2026-11"), b"other", metadata={"content-sha256": "0" * 64})
    assert env.run("upload", "--closed", "-y", *env.dirs) == 1
    out = env.output()
    assert re.search(r"2026-11 .*충돌\(같은 generation, 다른 내용\)", out)
    assert "아무 달도 올리지 않았습니다" in out
    assert env.bucket.upload_requests == [] and env.archive_objects() == [env.name("2026-11")]
    assert list(env.work.iterdir()) == []


def test_t39_open_months(env: CliEnv) -> None:
    assert env.run("upload", "--months", "2026-12", "-y", *env.dirs) == 2
    assert "아직 끝나지 않은 달: 2026-12 (UTC 2026-12-11, 유예 5일)" in env.output()
    assert env.run("upload", "--closed", "--allow-open-month", "-y", *env.dirs) == 2
    assert env.run("export", "--db", str(env.src), "--months", "2026-12", *env.dirs) == 2
    assert env.bucket.download_calls == [] and env.bucket.upload_requests == []

    assert env.run("export", "--db", str(env.src), "--months", "2026-12", "--allow-open-month", *env.dirs) == 0
    files = _local_copies(env.out)
    assert len(files) == 1 and re.fullmatch(r"2026-12/part-local-[0-9a-f]{12}\.sqlite\.zst", files[0])
    manifest = _manifest_of(env.out / files[0], env.tmp)
    assert manifest.month_closed is False and manifest.source_generation is None and manifest.source_blob is None
    assert "끝나지 않은 달" in env.output()


def test_t40_export_uses_marker_generation_only_when_unchanged(env: CliEnv) -> None:
    write_marker(env.src, RemoteSnapshot(gcs_uri=f"gs://test-bucket/{SNAP_BLOB}", generation=GEN, size=1, updated=None))
    assert env.run("export", "--db", str(env.src), "--months", "2026-11", *env.dirs) == 0
    local = env.out / "2026-11" / f"part-{GEN}.sqlite.zst"
    manifest = _manifest_of(local, env.tmp)
    assert (manifest.source_generation, manifest.source_blob) == (GEN, SNAP_BLOB)
    assert "받은 뒤 바뀌지 않음" in env.output()

    st = env.src.stat()
    os.utime(env.src, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    out2 = env.tmp / "out2"
    assert env.run("export", "--db", str(env.src), "--months", "2026-11", "--out-dir", str(out2)) == 0
    files = _local_copies(out2)
    assert len(files) == 1 and "part-local-" in files[0]
    assert _manifest_of(out2 / files[0], env.tmp).source_generation is None
    assert "받은 뒤 DB 파일이 바뀜" in env.output()
    assert env.bucket.download_calls == [] and env.bucket.upload_requests == []

    # --closed exports every closed month that has documents.
    out3 = env.tmp / "out3"
    assert env.run("export", "--db", str(env.src), "--closed", "--out-dir", str(out3)) == 0
    assert [f.split("/")[0] for f in _local_copies(out3)] == CLOSED


def test_malformed_published_date_is_reported_and_does_not_block_its_month(env: CliEnv) -> None:
    """I5-5 F3: one "2026-11-05T00:00:00" row: 2026-11 is still exported (without it) and the row is counted."""
    conn = get_connection(env.src, settings=archive_settings(env.src))
    conn.execute("UPDATE contents SET published_date = published_date || 'T00:00:00' WHERE canonical_url = 'u:v2'")
    conn.commit()
    conn.close()
    assert env.run("export", "--db", str(env.src), "--closed", *env.dirs) == 0
    out = env.output()
    assert re.search(r"published_date 가 YYYY-MM-DD 가 아닌 글 1건", out)
    assert [f.split("/")[0] for f in _local_copies(env.out)] == CLOSED
    manifest = _manifest_of(next((env.out / "2026-11").iterdir()), env.tmp)
    assert manifest.counts["contents"] == 2 and manifest.month_closed is True


# ---------------------------------------------------------------------------------------------
# T41 ~ T42 confirmation and refusals
# ---------------------------------------------------------------------------------------------


def test_t41_non_interactive_needs_yes_and_declining_changes_nothing(
    env: CliEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    target = env.tmp / "new.db"
    assert env.run("upload", "--closed", *env.dirs) == 2
    assert "-y/--yes" in env.output()
    assert env.bucket.download_calls == [] and env.bucket.upload_requests == []

    asked: list[str] = []

    def decline(prompt: str) -> bool:
        asked.append(prompt)
        return False

    assert env.run("upload", "--closed", *env.dirs, confirm=decline) == 0
    assert "취소했습니다" in env.output() and env.bucket.upload_requests == [] and env.archive_objects() == []
    assert "3개 보관 파일을 gs://test-bucket/search_db/archive/v1/ 에 새 객체로 올릴까요?" in asked[0]

    assert env.run("upload", "--closed", "-y", *env.dirs) == 0
    env.output()
    restore_args = ["restore", "--months", "2026-11", "--db", str(target), "--work-dir", str(env.work)]
    assert env.run(*restore_args) == 2
    assert not target.exists()
    assert env.run(*restore_args, confirm=decline) == 0
    assert "새 글 3건을 넣습니다 (교체 0건)" in asked[-1]
    assert not target.exists() and "취소했습니다" in env.output()
    assert list(env.work.iterdir()) == []


@pytest.mark.parametrize("how", ["storage_mode", "k_service"])
def test_t42_cloud_run_refuses_upload_and_restore(env: CliEnv, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    settings = env.cfg
    if how == "storage_mode":
        settings = replace(env.cfg, storage_mode="cloud_run_snapshot")
    else:
        monkeypatch.setenv("K_SERVICE", "tech-news-search-api")
    target = env.tmp / "new.db"
    assert env.run("upload", "--closed", "-y", *env.dirs, settings=settings) == 2
    assert (
        env.run(
            "restore", "--months", "2026-11", "--db", str(target), "-y", "--work-dir", str(env.work), settings=settings
        )
        == 2
    )
    assert "로컬 전용" in env.output()
    assert not target.exists() and not env.out.exists() and list(env.work.iterdir()) == []
    assert env.bucket.download_calls == [] and env.bucket.upload_requests == []


# ---------------------------------------------------------------------------------------------
# T43 list / verify
# ---------------------------------------------------------------------------------------------


def test_t43_list_and_verify(env: CliEnv) -> None:
    assert env.run("list") == 0
    assert env.stdout().strip() == "보관 객체 없음"
    assert env.run("upload", "--closed", "-y", *env.dirs) == 0
    env.output()

    assert env.run("list") == 0
    out = env.stdout()
    assert "gs://test-bucket/search_db/archive/v1/  (객체 3개)" in out
    assert all(f"part-{GEN}.sqlite.zst" in line for line in out.splitlines()[2:5])
    assert "합계: 3개 달, 객체 3개, 문서 6 · 임베딩 6 · 청크 3" in out
    assert env.run("list", "--json", "--months", "2026-10,2026-11") == 0
    items = json.loads(env.stdout())
    assert [i["month"] for i in items] == ["2026-10", "2026-11"]
    assert set(items[0]) == {
        "name",
        "month",
        "source_generation",
        "object_generation",
        "size",
        "crc32c",
        "updated",
        "metadata",
    }
    assert items[1]["metadata"]["contents"] == "3" and items[1]["source_generation"] == GEN

    assert env.run("verify", "--months", "2025-11..2026-11", "--work-dir", str(env.work)) == 0
    assert len(re.findall(r"검증 완료", env.output())) == 3
    local = env.out / "2026-11" / f"part-{GEN}.sqlite.zst"
    assert env.run("verify", "--file", str(local), "--work-dir", str(env.work)) == 0
    assert "검증 완료" in env.output()

    assert env.run("verify", "--months", "2026-11", "--against-db", str(env.src), "--work-dir", str(env.work)) == 0
    assert "DB와 같음" in env.output()
    conn = get_connection(env.src, settings=archive_settings(env.src))
    conn.execute("UPDATE contents SET title = '수정' WHERE canonical_url = 'u:v2'")
    conn.commit()
    conn.close()
    assert env.run("verify", "--months", "2026-11", "--against-db", str(env.src), "--work-dir", str(env.work)) == 1
    assert "보관 파일에만 0건 · DB에만 0건 · 내용 다름 1건" in env.output()

    version = env.bucket.objects[env.name("2026-10")]
    data = bytearray(version.data)
    data[len(data) // 2] ^= 0xFF
    version.data = bytes(data)
    version.crc32c = crc32c_b64(version.data)
    assert env.run("verify", "--months", "2025-11..2026-11", "--work-dir", str(env.work)) == 1
    out = env.output()
    assert re.search(rf"{env.name('2026-10')} 실패: ArchiveVerifyError", out) and "검증: 실패 1" in out
    assert env.run("verify", "--months", "2026-01", "--work-dir", str(env.work)) == 1
    assert env.run("verify", "--work-dir", str(env.work)) == 2
    assert list(env.work.iterdir()) == []


def test_list_json_stdout_stays_json_when_foreign_objects_log_warnings(env: CliEnv) -> None:
    """I5-5 F2: objects under the prefix that do not follow the naming rule log a WARNING (stderr), never stdout."""
    assert env.run("upload", "--closed", "-y", *env.dirs) == 0
    env.output()
    foreign = [
        f"{PREFIX}/2026-09/notes.txt",
        f"{PREFIX}/2026-10/part-0.sqlite.zst",
        f"{PREFIX}/2026-13/x",
        f"{PREFIX}/README",
    ]
    for name in foreign:
        env.bucket.put_bytes(name, b"not an archive")

    assert env.run("list", "--json") == 0
    captured = env.capsys.readouterr()
    items = json.loads(captured.out)
    assert [i["month"] for i in items] == CLOSED
    assert captured.err.count("WARNING") == len(foreign) and "notes.txt" in captured.err

    assert env.run("list") == 0
    captured = env.capsys.readouterr()
    assert "WARNING" not in captured.out and "합계: 3개 달, 객체 3개" in captured.out
    assert captured.err.count("WARNING") == len(foreign)


# ---------------------------------------------------------------------------------------------
# T44 restore
# ---------------------------------------------------------------------------------------------


def test_t44_restore_dry_run_then_write_then_nothing_to_write(env: CliEnv) -> None:
    assert env.run("upload", "--closed", "-y", *env.dirs) == 0
    env.output()
    target = env.tmp / "view" / "new.db"
    work = ["--work-dir", str(env.work)]

    assert env.run("restore", "--months", "2026-11", "--db", str(target), "-n", *work) == 0
    out = env.output()
    assert "없음, 새로 만듦" in out and "분류: 새 글 3 · 같음 0" in out and "dry-run" in out
    assert not target.exists() and not target.parent.exists()

    assert env.run("restore", "--months", "2026-10,2026-11", "--db", str(target), "-y", *work) == 0
    out = env.output()
    assert "완료: 5건 넣음 (교체 0건" in out and "해시 확인 완료 2개 파일" in out and "주의:" in out
    conn = sqlite3.connect(target)
    try:
        assert conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM content_chunks").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM contents_fts WHERE contents_fts MATCH 'HBM'").fetchone()[0] == 1
    finally:
        conn.close()

    before = (target.stat().st_size, target.stat().st_mtime_ns)
    assert env.run("restore", "--months", "2026-10,2026-11", "--db", str(target), "-y", *work) == 0
    assert "쓸 행이 없습니다" in env.output()
    assert (target.stat().st_size, target.stat().st_mtime_ns) == before

    # A changed document blocks by default; replace restores it. --object and --file are other sources.
    conn = get_connection(target, settings=archive_settings(target))
    conn.execute("UPDATE contents SET title = '로컬 수정' WHERE canonical_url = 'u:v2'")
    conn.commit()
    conn.close()
    assert env.run("restore", "--object", env.name("2026-11"), "--db", str(target), "-y", *work) == 1
    assert "충돌 1건" in env.output()
    local = env.out / "2026-11" / f"part-{GEN}.sqlite.zst"
    assert env.run("restore", "--file", str(local), "--db", str(target), "--on-conflict", "replace", "-y", *work) == 0
    assert "완료: 0건 넣음 (교체 1건" in env.output()
    conn = sqlite3.connect(target)
    try:
        assert conn.execute("SELECT COUNT(*) FROM contents WHERE title = '로컬 수정'").fetchone()[0] == 0
    finally:
        conn.close()
    assert list(env.work.iterdir()) == []


def test_t44_restore_refuses_damaged_object_without_writing(env: CliEnv) -> None:
    assert env.run("upload", "--closed", "-y", *env.dirs) == 0
    env.output()
    version = env.bucket.objects[env.name("2026-11")]
    version.crc32c = crc32c_b64(b"not the object")
    target = env.tmp / "new.db"
    assert (
        env.run("restore", "--months", "2026-10,2026-11", "--db", str(target), "-y", "--work-dir", str(env.work)) == 1
    )
    assert "crc32c" in env.output() and not target.exists() and list(env.work.iterdir()) == []


# ---------------------------------------------------------------------------------------------
# I5-5 F1: user paths with "%20", "#", "?" reach the right DB file
# ---------------------------------------------------------------------------------------------


def test_db_paths_with_uri_characters_open_the_given_file(env: CliEnv) -> None:
    real = env.tmp / "p%20q" / "src.db"
    real.parent.mkdir()
    env.src.rename(real)
    make_db(env.tmp / "p q" / "src.db", [{"url": "u:decoy", "date": "2026-11-20"}])  # what "%20" decodes to

    assert env.run("export", "--db", str(real), "--months", "2026-11", *env.dirs) == 0
    files = _local_copies(env.out)
    assert len(files) == 1
    assert _manifest_of(env.out / files[0], env.tmp).counts["contents"] == 3  # the decoy month has 1
    env.output()
    local = env.out / files[0]
    assert env.run("verify", "--file", str(local), "--against-db", str(real), "--work-dir", str(env.work)) == 0
    assert "DB와 같음" in env.output()

    before = sorted(p.name for p in env.tmp.iterdir())
    target = env.tmp / "a#old" / "view.db"  # an unquoted URI would open (and create) env.tmp / "a"
    target.parent.mkdir()
    make_db(target, [])
    assert env.run("restore", "--file", str(local), "--db", str(target), "-n", "--work-dir", str(env.work)) == 0
    out = env.output()
    assert "대상 현황: 전체 0 · 임베딩 0" in out and "분류: 새 글 3" in out
    assert sorted(p.name for p in env.tmp.iterdir()) == sorted([*before, "a#old"])


# ---------------------------------------------------------------------------------------------
# T45 ~ T46 wrapper script and credentials
# ---------------------------------------------------------------------------------------------


def _python_selection_block(text: str) -> str:
    match = re.search(r"^if \[ -x .*?^fi$", text, re.M | re.S)
    assert match, "python selection block not found"
    return match.group(0)


def test_t45_archive_script_and_help() -> None:
    """T45 without a .venv-dependent skip: static checks of the script + `python -m app.db.archive_cli --help`."""
    text = ARCHIVE_SCRIPT.read_text(encoding="utf-8")
    mode = stat.S_IMODE(ARCHIVE_SCRIPT.stat().st_mode)
    assert mode & 0o111 == 0o111, oct(mode)
    assert text.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in text
    assert re.search(r'^exec "\$\{PYTHON_BIN\}" -m app\.db\.archive_cli "\$@"$', text, re.M)
    assert _python_selection_block(text) == _python_selection_block(PULL_SCRIPT.read_text(encoding="utf-8"))
    assert 'cd "${BACKEND_DIR}"' in text
    assert subprocess.run(["bash", "-n", str(ARCHIVE_SCRIPT)], capture_output=True, timeout=30).returncode == 0

    env = dict(os.environ, GEMINI_FALLBACK_CONFIG_PATH="", PYTHONDONTWRITEBYTECODE="1")
    env.pop("GEMINI_API_KEY", None)
    result = subprocess.run(
        [sys.executable, "-m", "app.db.archive_cli", "--help"],
        cwd=BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    for command in ("export", "upload", "list", "verify", "restore"):
        assert command in result.stdout
        assert main([command, "--help"]) == 0
    assert main([]) == 2 and main(["unknown"]) == 2


class _NoCredentialsClient:
    def bucket(self, name: str) -> Any:
        raise DefaultCredentialsError("no credentials")


def test_t46_missing_credentials(env: CliEnv) -> None:
    for argv in (["list"], ["upload", "--closed", "-y", *env.dirs], ["verify", "--months", "2026-11"]):
        rc = main(argv, storage_client=_NoCredentialsClient(), today=TODAY, settings=env.cfg)
        assert rc == 1, argv
        assert "gcloud auth application-default login" in env.output()
    assert list(env.work.iterdir()) == []
