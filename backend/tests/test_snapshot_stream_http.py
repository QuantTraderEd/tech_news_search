"""I5-8 §7.1-14: streamed snapshot restore through the real google-cloud-storage client and a local fake GCS server.

The in-memory fake (tests/fake_gcs.py) cannot show what the library does on a dropped connection: it resumes with a
``Range`` request into the same sink and skips its own checksum for partial (206) responses. Here the real client
talks HTTP to a tiny server on 127.0.0.1 (ephemeral port, torn down by the fixture) via ``STORAGE_EMULATOR_HOST``
and ``AnonymousCredentials``; nothing leaves the machine.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import socket
import sqlite3
import struct
import threading
import urllib.parse
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import google_crc32c
import pytest
from google.auth.credentials import AnonymousCredentials
from google.cloud import storage
from google.cloud.storage.exceptions import DataCorruption

from app.config import get_settings
from app.db.connection import init_db
from app.db.snapshot import SnapshotDownloadError, SnapshotManager, compress_file

_BUCKET = "test-bucket"
_BLOB = "search_db/news_search.db.zst"
_GENERATION = 1796880902543999
_CUT = 1_000_000
_SEND_CHUNK = 64 * 1024


@dataclass
class _FaultPlan:
    """Per media request index (0-based): drop the connection after n body bytes, flip the byte at an absolute
    object offset, or answer 200 with the whole object although a Range was asked."""

    cut_after: dict[int, int] = field(default_factory=dict)
    corrupt: dict[int, int] = field(default_factory=dict)
    ignore_range: dict[int, bool] = field(default_factory=dict)
    # Pretend decompressive transcoding (x-goog-stored-content-encoding: gzip), DEV_PLAN_I5_8 §4.4 C9.
    transcode: bool = False


class _FakeGcsServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, data: bytes) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.data = data
        crc = google_crc32c.Checksum(data)
        self.crc32c = base64.b64encode(crc.digest()).decode("ascii")
        self.md5 = base64.b64encode(hashlib.md5(data).digest()).decode("ascii")
        self.plan = _FaultPlan()
        self.media_log: list[dict[str, object]] = []
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def next_media_index(self) -> int:
        with self._lock:
            return len(self.media_log)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _FakeGcsServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - silence the default stderr log
        pass

    def _send_json(self, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith("/download/storage/v1/b/"):
            self._media(parsed)
        elif parsed.path.startswith("/storage/v1/b/") and "/o/" in parsed.path:
            self._metadata(parsed)
        elif parsed.path.startswith("/storage/v1/b/"):
            self._send_json({"kind": "storage#bucket", "name": parsed.path.split("/b/", 1)[1].strip("/")})
        else:
            self.send_error(404)

    def _metadata(self, parsed: urllib.parse.ParseResult) -> None:
        bucket, quoted_name = parsed.path.split("/b/", 1)[1].split("/o/", 1)
        srv = self.server
        self._send_json(
            {
                "kind": "storage#object",
                "name": urllib.parse.unquote(quoted_name),
                "bucket": bucket,
                "generation": str(_GENERATION),
                "metageneration": "1",
                "size": str(len(srv.data)),
                "contentType": "application/octet-stream",
                "updated": "2026-12-10T05:00:00.000Z",
                "crc32c": srv.crc32c,
                "md5Hash": srv.md5,
                "mediaLink": (
                    f"{srv.base_url}/download/storage/v1/b/{bucket}/o/{quoted_name}"
                    f"?generation={_GENERATION}&alt=media"
                ),
            }
        )

    def _media(self, parsed: urllib.parse.ParseResult) -> None:
        srv = self.server
        plan = srv.plan
        data = srv.data
        idx = srv.next_media_index()
        requested = self.headers.get("Range")
        start, status = 0, 200
        if requested and not plan.ignore_range.get(idx):
            start, status = int(requested.split("=", 1)[1].partition("-")[0]), 206
        entry: dict[str, object] = {"range": requested, "status": status, "query": parsed.query, "sent": 0}
        with srv._lock:
            srv.media_log.append(entry)

        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("x-goog-generation", str(_GENERATION))
        self.send_header("x-goog-metageneration", "1")
        self.send_header("x-goog-stored-content-length", str(len(data)))
        self.send_header("x-goog-stored-content-encoding", "gzip" if plan.transcode else "identity")
        self.send_header("x-goog-hash", f"crc32c={srv.crc32c}")
        self.send_header("x-goog-hash", f"md5={srv.md5}")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()

        body = data[start:]
        corrupt_at = plan.corrupt.get(idx)
        if corrupt_at is not None and corrupt_at >= start:
            i = corrupt_at - start
            body = body[:i] + bytes([body[i] ^ 0xFF]) + body[i + 1 :]
        cut = plan.cut_after.get(idx)
        if cut is not None:
            body = body[:cut]
        try:
            for offset in range(0, len(body), _SEND_CHUNK):
                self.wfile.write(body[offset : offset + _SEND_CHUNK])
            entry["sent"] = len(body)
            if cut is not None:
                self.wfile.flush()
                # Abort with RST so the client sees a broken connection, not a clean (short) end of body.
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            pass


def _source_db(path: Path) -> bytes:
    """App-schema DB plus ~2.4 MB of random (incompressible) rows, so the zstd object is larger than _CUT."""
    cfg = replace(get_settings(), storage_mode="local", db_path=path)
    init_db(path, settings=cfg)
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS stream_payload (id INTEGER PRIMARY KEY, b BLOB)")
        rnd = random.Random(14)
        conn.executemany("INSERT INTO stream_payload (b) VALUES (?)", [(rnd.randbytes(1200),) for _ in range(2000)])
        conn.commit()
    finally:
        conn.close()
    return path.read_bytes()  # every connection is closed: reading the file here is harmless


@dataclass
class _Env:
    server: _FakeGcsServer
    client: storage.Client
    source: bytes
    obj: bytes
    tmp_path: Path

    def settings(self, name: str):
        (self.tmp_path / name).mkdir(exist_ok=True)
        return replace(
            get_settings(),
            storage_mode="cloud_run_snapshot",
            db_path=self.tmp_path / name / "news_search.db",
            gcs_bucket_name=_BUCKET,
            gcs_snapshot_blob=_BLOB,
            snapshot_stream_download_enabled=True,
        )


@pytest.fixture
def http_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Env]:
    work = tmp_path / "work"
    work.mkdir()
    source = _source_db(work / "source.db")
    compress_file(work / "source.db", work / "source.db.zst", "zstd")
    obj = (work / "source.db.zst").read_bytes()
    assert len(obj) > 2 * _CUT

    server = _FakeGcsServer(obj)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", server.base_url)
    client = storage.Client(project="test", credentials=AnonymousCredentials())
    try:
        yield _Env(server=server, client=client, source=source, obj=obj, tmp_path=tmp_path)
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _old_db(cfg) -> str:
    """A different live DB that every failed restore must leave byte-for-byte as it was."""
    conn = sqlite3.connect(cfg.db_path)
    try:
        conn.execute("CREATE TABLE old (x)")
        conn.execute("INSERT INTO old VALUES ('old')")
        conn.commit()
    finally:
        conn.close()
    return hashlib.sha256(cfg.db_path.read_bytes()).hexdigest()


def _assert_untouched(cfg, old_sha: str) -> None:
    assert hashlib.sha256(cfg.db_path.read_bytes()).hexdigest() == old_sha
    assert not list(cfg.db_path.parent.glob(".snapshot_*"))
    assert not Path(f"{cfg.db_path}.snapshot.json").exists()


def test_http_normal_download_streams_once_and_matches_source(http_env: _Env) -> None:
    """(a) one 200 response, verified by both the library and the stream checks."""
    cfg = http_env.settings("a")
    status = SnapshotManager(cfg, storage_client=http_env.client).download_snapshot()

    assert (status.action, status.method, status.generation) == ("restored", "stream", _GENERATION)
    assert status.compressed_bytes == len(http_env.obj)
    assert cfg.db_path.read_bytes() == http_env.source
    assert [(e["status"], e["range"]) for e in http_env.server.media_log] == [(200, None)]
    assert not list(cfg.db_path.parent.glob(".snapshot_*"))


def test_http_dropped_connection_resumes_with_range_into_the_same_sink(http_env: _Env) -> None:
    """(b) the library resumes after the drop with Range + generation; the result is still exact."""
    http_env.server.plan = _FaultPlan(cut_after={0: _CUT})
    cfg = http_env.settings("b")
    status = SnapshotManager(cfg, storage_client=http_env.client).download_snapshot()

    assert (status.action, status.method, status.compressed_bytes) == ("restored", "stream", len(http_env.obj))
    assert cfg.db_path.read_bytes() == http_env.source
    first, second = http_env.server.media_log
    assert (first["status"], first["range"], second["status"]) == (200, None, 206)
    resume_at = int(str(second["range"]).removeprefix("bytes=").removesuffix("-"))
    assert 0 < resume_at <= _CUT
    assert f"generation={_GENERATION}" in str(second["query"])


def test_http_corruption_in_resumed_response_is_caught_by_our_crc32c(http_env: _Env) -> None:
    """(c) the library skips its checksum for 206 responses; the stream crc32c check rejects the bytes."""
    http_env.server.plan = _FaultPlan(cut_after={0: _CUT}, corrupt={1: _CUT + 500_000})
    cfg = http_env.settings("c")
    old_sha = _old_db(cfg)

    with pytest.raises(SnapshotDownloadError, match="crc32c mismatch"):
        SnapshotManager(cfg, storage_client=http_env.client).download_snapshot()

    assert [e["status"] for e in http_env.server.media_log] == [200, 206]
    _assert_untouched(cfg, old_sha)


def test_http_corruption_in_single_response_raises_library_data_corruption(http_env: _Env) -> None:
    """(d) an unbroken 200 response is still verified by the library (DataCorruption after all bytes)."""
    http_env.server.plan = _FaultPlan(corrupt={0: 2 * _CUT})
    cfg = http_env.settings("d")
    old_sha = _old_db(cfg)

    with pytest.raises(DataCorruption):
        SnapshotManager(cfg, storage_client=http_env.client).download_snapshot()

    _assert_untouched(cfg, old_sha)


def test_http_server_ignoring_range_after_a_drop_is_rejected(http_env: _Env) -> None:
    """(e) a 200 full body after a resume request would duplicate the head of the stream."""
    http_env.server.plan = _FaultPlan(cut_after={0: _CUT}, ignore_range={1: True})
    cfg = http_env.settings("e")
    old_sha = _old_db(cfg)

    with pytest.raises((DataCorruption, SnapshotDownloadError)):
        SnapshotManager(cfg, storage_client=http_env.client).download_snapshot()

    _assert_untouched(cfg, old_sha)


def test_http_transcoded_response_fails_at_once_without_touching_the_db(http_env: _Env) -> None:
    """§4.4 C9 (added by the I5-8 test pass): a decompressive-transcoding response can only be resumed by seek(0);
    the sink has no seek, so the restore fails immediately (no retry loop) and the live DB stays as it was."""
    http_env.server.plan = _FaultPlan(transcode=True)
    cfg = http_env.settings("t")
    old_sha = _old_db(cfg)

    with pytest.raises(Exception) as excinfo:
        SnapshotManager(cfg, storage_client=http_env.client).download_snapshot()

    assert not isinstance(excinfo.value, (DataCorruption, SnapshotDownloadError)), repr(excinfo.value)
    assert len(http_env.server.media_log) == 1
    _assert_untouched(cfg, old_sha)
