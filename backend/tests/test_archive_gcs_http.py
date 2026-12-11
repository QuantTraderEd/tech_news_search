"""I5-5 §7.1 T47 ~ T49: archive uploads through the real google-cloud-storage client and a local fake GCS server.

The in-memory fake (tests/fake_gcs.py) cannot show what the library puts on the wire: the ``ifGenerationMatch=0``
query, user metadata in multipart and resumable uploads, and its retry after a lost response. Here the real client
talks HTTP to a small JSON/upload/download server on 127.0.0.1 (ephemeral port, torn down by the fixture) via
``STORAGE_EMULATOR_HOST`` and ``AnonymousCredentials``; nothing leaves the machine.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import re
import socket
import sys
import threading
import urllib.parse
from dataclasses import dataclass, replace
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import google_crc32c
import pytest
import zstandard as zstd
from google.auth.credentials import AnonymousCredentials
from google.cloud import storage

from app.db.archive import (
    ArchiveManifest,
    ArchiveObjectConflictError,
    ArchiveStore,
    compress_archive,
    object_name,
)
from tests.test_archive import GEN, PREFIX, archive_settings, export_file, make_db

_BUCKET = "test-bucket"


def _crc(data: bytes) -> str:
    return base64.b64encode(google_crc32c.Checksum(data).digest()).decode("ascii")


class _FakeGcsServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.objects: dict[str, dict[str, Any]] = {}
        self.requests: list[dict[str, Any]] = []
        self.sessions: dict[str, dict[str, Any]] = {}
        self.next_generation = 1796950263206100
        self.drop_next_multipart_response = False
        self.lock = threading.Lock()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Connections this server cut on purpose (lost-response case) end in resets: keep the test output quiet."""
        if not isinstance(sys.exc_info()[1], (ConnectionError, OSError)):
            super().handle_error(request, client_address)

    def put(self, name: str, data: bytes, meta: dict[str, Any]) -> dict[str, Any]:
        self.next_generation += 1
        quoted = urllib.parse.quote(name, safe="")
        resource = {
            "kind": "storage#object",
            "name": name,
            "bucket": _BUCKET,
            "generation": str(self.next_generation),
            "metageneration": "1",
            "size": str(len(data)),
            "crc32c": _crc(data),
            "md5Hash": base64.b64encode(hashlib.md5(data).digest()).decode("ascii"),
            "contentType": meta.get("contentType") or "application/octet-stream",
            "updated": "2026-12-11T05:00:00.000Z",
            "mediaLink": f"{self.base_url}/download/storage/v1/b/{_BUCKET}/o/{quoted}"
            f"?generation={self.next_generation}&alt=media",
        }
        if meta.get("metadata") is not None:
            resource["metadata"] = meta["metadata"]
        self.objects[name] = {"resource": resource, "data": data}
        return resource

    def posts(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "POST"]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _FakeGcsServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - silence the default stderr log
        pass

    def _json(self, code: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _precondition_failed(self) -> None:
        error = {"code": 412, "message": "conditionNotMet", "errors": [{"reason": "conditionNotMet"}]}
        self._json(412, {"error": error})

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        srv = self.server
        srv.requests.append({"method": "GET", "path": url.path, "query": query})
        if match := re.fullmatch(r"/download/storage/v1/b/[^/]+/o/(.+)", url.path):
            obj = srv.objects[urllib.parse.unquote(match.group(1))]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(obj["data"])))
            self.send_header("x-goog-generation", obj["resource"]["generation"])
            self.send_header("x-goog-hash", f"crc32c={obj['resource']['crc32c']}")
            self.send_header("x-goog-stored-content-encoding", "identity")
            self.end_headers()
            self.wfile.write(obj["data"])
        elif match := re.fullmatch(r"/storage/v1/b/[^/]+/o/(.+)", url.path):
            obj = srv.objects.get(urllib.parse.unquote(match.group(1)))
            if obj is None:
                self._json(404, {"error": {"code": 404, "message": "No such object"}})
            else:
                self._json(200, obj["resource"])
        elif re.fullmatch(r"/storage/v1/b/[^/]+/o", url.path):
            prefix = query.get("prefix", [""])[0]
            items = [o["resource"] for n, o in sorted(srv.objects.items()) if n.startswith(prefix)]
            self._json(200, {"kind": "storage#objects", "items": items})
        else:
            self._json(404, {"error": {"code": 404, "message": "unknown path"}})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        body = self._body()
        srv = self.server
        record: dict[str, Any] = {"method": "POST", "path": url.path, "query": query}
        srv.requests.append(record)
        upload_type = query.get("uploadType", [""])[0]
        if_generation_match = query.get("ifGenerationMatch", [None])[0]
        if upload_type == "multipart":
            content_type = self.headers.get("Content-Type", "")
            envelope = b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
            message = BytesParser(policy=HTTP).parsebytes(envelope)
            parts = list(message.iter_parts())
            meta = json.loads(parts[0].get_payload(decode=True))
            data = parts[1].get_payload(decode=True)
            record["object"] = meta
            record["media_content_type"] = parts[1].get_content_type()
            meta.setdefault("contentType", record["media_content_type"])
            with srv.lock:
                if if_generation_match == "0" and meta["name"] in srv.objects:
                    return self._precondition_failed()
                if meta.get("crc32c") and meta["crc32c"] != _crc(data):
                    return self._json(400, {"error": {"code": 400, "message": "crc32c mismatch"}})
                resource = srv.put(meta["name"], data, meta)
                if srv.drop_next_multipart_response:
                    srv.drop_next_multipart_response = False
                    record["dropped_response"] = True
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return None
            return self._json(200, resource)
        if upload_type == "resumable":
            meta = json.loads(body or b"{}")
            meta["name"] = query.get("name", [meta.get("name")])[0]
            record["object"] = meta
            if if_generation_match == "0" and meta["name"] in srv.objects:
                return self._precondition_failed()
            session = f"s{len(srv.sessions) + 1}"
            srv.sessions[session] = {"meta": meta, "data": b"", "if_generation_match": if_generation_match}
            location = f"{srv.base_url}/upload/storage/v1/b/{_BUCKET}/o?uploadType=resumable&upload_id={session}"
            return self._json(200, {}, {"Location": location})
        return self._json(400, {"error": {"code": 400, "message": "unsupported upload"}})

    def do_PUT(self) -> None:  # noqa: N802 - http.server naming
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        body = self._body()
        srv = self.server
        content_range = self.headers.get("Content-Range") or ""
        srv.requests.append({"method": "PUT", "path": url.path, "content_range": content_range, "len": len(body)})
        session = srv.sessions[query["upload_id"][0]]
        session["data"] += body
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range)
        total = match.group(3) if match else None
        if total and total != "*" and len(session["data"]) == int(total):
            with srv.lock:
                if session["if_generation_match"] == "0" and session["meta"]["name"] in srv.objects:
                    return self._precondition_failed()
                return self._json(200, srv.put(session["meta"]["name"], session["data"], session["meta"]))
        self.send_response(308)
        self.send_header("Range", f"bytes=0-{len(session['data']) - 1}")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return None


@dataclass
class _Env:
    server: _FakeGcsServer
    store: ArchiveStore
    zst: Path
    manifest: ArchiveManifest
    tmp_path: Path


@pytest.fixture
def http_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Env]:
    db = tmp_path / "src.db"
    make_db(db)
    raw = tmp_path / "sep.sqlite"
    manifest = export_file(db, "2026-09", raw)
    zst = tmp_path / "sep.sqlite.zst"
    compress_archive(raw, zst)

    server = _FakeGcsServer()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", server.base_url)
    client = storage.Client(project="test", credentials=AnonymousCredentials())
    try:
        store = ArchiveStore(archive_settings(db), client)
        yield _Env(server=server, store=store, zst=zst, manifest=manifest, tmp_path=tmp_path)
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _big_zst(path: Path) -> Path:
    """A zstd frame (with content size) of 9 MiB incompressible bytes: above the client's 8 MiB multipart limit."""
    data = random.Random(47).randbytes(9 * 1024 * 1024)
    path.write_bytes(zstd.ZstdCompressor(level=1, write_content_size=True, write_checksum=True).compress(data))
    assert path.stat().st_size > 8 * 1024 * 1024
    return path


def test_t47_multipart_upload_sends_precondition_and_metadata(http_env: _Env) -> None:
    env = http_env
    name = object_name(PREFIX, "2026-09", GEN)
    outcome = env.store.upload_part(env.zst, env.manifest)
    assert outcome.action == "uploaded" and outcome.name == name

    post = env.server.posts()[-1]
    assert post["query"]["uploadType"] == ["multipart"] and post["query"]["ifGenerationMatch"] == ["0"]
    raw_bytes = (env.tmp_path / "sep.sqlite").stat().st_size
    expected = env.manifest.object_metadata(raw_bytes)
    assert post["object"]["metadata"] == expected
    assert post["media_content_type"] == "application/octet-stream"
    assert env.server.objects[name]["resource"]["metadata"] == expected
    assert outcome.object_generation == int(env.server.objects[name]["resource"]["generation"])

    # Download again through the real client: stream checks + manifest + metadata.
    work = env.tmp_path / "work"
    work.mkdir()
    verified = env.store.verify_part(name, work, expected=env.manifest)
    assert verified.manifest.content_sha256 == env.manifest.content_sha256 and list(work.iterdir()) == []

    again = env.store.upload_part(env.zst, env.manifest)
    assert again.action == "already_present" and again.object_generation == outcome.object_generation
    other = replace(env.manifest, hashes=dict(env.manifest.hashes, content_sha256="e" * 64))
    with pytest.raises(ArchiveObjectConflictError):
        env.store.upload_part(env.zst, other)
    assert env.server.objects[name]["resource"]["generation"] == str(outcome.object_generation)


def test_t47_resumable_upload_sends_precondition_and_metadata(http_env: _Env) -> None:
    env = http_env
    big = _big_zst(env.tmp_path / "big.sqlite.zst")
    manifest = replace(env.manifest, month="2026-10")
    name = object_name(PREFIX, "2026-10", GEN)
    outcome = env.store.upload_part(big, manifest)
    assert outcome.action == "uploaded"

    start = env.server.posts()[-1]
    assert start["query"]["uploadType"] == ["resumable"] and start["query"]["ifGenerationMatch"] == ["0"]
    expected = manifest.object_metadata(9 * 1024 * 1024)
    assert start["object"]["metadata"] == expected
    assert env.server.objects[name]["resource"]["metadata"] == expected
    assert env.server.objects[name]["data"] == big.read_bytes()
    assert [r["method"] for r in env.server.requests if r["method"] == "PUT"] == ["PUT"]

    assert env.store.upload_part(big, manifest).action == "already_present"
    with pytest.raises(ArchiveObjectConflictError):
        env.store.upload_part(big, replace(manifest, hashes=dict(manifest.hashes, content_sha256="d" * 64)))


def test_t48_lost_response_retry_412_is_already_present(http_env: _Env) -> None:
    env = http_env
    env.server.drop_next_multipart_response = True
    outcome = env.store.upload_part(env.zst, env.manifest)
    posts = env.server.posts()
    assert outcome.action == "already_present"
    assert len(posts) == 2 and posts[0].get("dropped_response") and posts[1]["query"]["ifGenerationMatch"] == ["0"]
    assert len(env.server.objects) == 1


def test_t49_list_parts_reads_metadata_from_listing(http_env: _Env) -> None:
    env = http_env
    env.store.upload_part(env.zst, env.manifest)
    env.server.put(f"{PREFIX}/2026-09/readme.txt", b"x", {})
    env.server.put("search_db/news_search.db.zst", b"snapshot", {})
    downloads_before = [r for r in env.server.requests if r["path"].startswith("/download/")]
    parts = env.store.list_parts()
    assert [(p.month, p.source_generation) for p in parts] == [("2026-09", GEN)]
    part = parts[0]
    assert part.metadata["content-sha256"] == env.manifest.content_sha256
    assert part.metadata["contents"] == str(env.manifest.counts["contents"])
    assert part.size == env.zst.stat().st_size and part.crc32c == _crc(env.zst.read_bytes())
    assert part.object_generation and part.updated is not None
    listing = [r for r in env.server.requests if r["method"] == "GET" and r["path"].endswith("/o")][-1]
    assert listing["query"]["prefix"] == [f"{PREFIX}/"]
    assert [r for r in env.server.requests if r["path"].startswith("/download/")] == downloads_before
