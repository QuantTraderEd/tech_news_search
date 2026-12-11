"""A local folder that answers the part of the google-cloud-storage client API ArchiveStore uses (I5-6).

The retention CLI rolls a local DB against this folder instead of GCS, so it never creates a storage client:

    <root>/<object name>                 object bytes (e.g. search_db/archive/v1/2025-11/part-<G>.sqlite.zst)
    <root>/.meta/<object name>.json      generation, size, crc32c (GCS encoding), metadata, updated, content_type

Semantics kept from GCS: ``upload_from_filename(if_generation_match=g)`` raises PreconditionFailed (HTTP 412)
unless the live generation equals ``g`` (0 = must not exist); every write gets a new, larger generation;
``get_blob`` / ``list_blobs`` return handles pinned to the stored metadata; a bare ``blob(name)`` has none.
Writes go to a temp file in the same folder and are renamed into place, data first and metadata last, so an
interrupted upload leaves no listed object. There is no delete / rewrite / compose.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import os
import tempfile
import time
from pathlib import Path
from typing import IO, Any, Iterator

import google_crc32c
from google.api_core.exceptions import NotFound, PreconditionFailed

META_DIR = ".meta"
_CHUNK_BYTES = 1024 * 1024


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _check_name(name: str) -> str:
    parts = name.split("/")
    if not name or name.startswith("/") or any(p in ("", ".", "..") for p in parts) or parts[0] == META_DIR:
        raise ValueError(f"invalid object name: {name!r}")
    return name


def _write_atomic(path: Path, chunks: Iterator[bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            for chunk in chunks:
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class LocalObjectBlob:
    def __init__(self, bucket: LocalObjectBucket, name: str, meta: dict[str, Any] | None = None) -> None:
        self._bucket = bucket
        self.name = _check_name(name)
        self._meta = meta
        self.metadata: dict[str, str] | None = None if meta is None else meta.get("metadata")

    @property
    def generation(self) -> int | None:
        return None if self._meta is None else int(self._meta["generation"])

    @property
    def size(self) -> int | None:
        return None if self._meta is None else int(self._meta["size"])

    @property
    def crc32c(self) -> str | None:
        return None if self._meta is None else self._meta.get("crc32c")

    @property
    def updated(self) -> dt.datetime | None:
        return None if self._meta is None else dt.datetime.fromisoformat(self._meta["updated"])

    @property
    def content_type(self) -> str | None:
        return None if self._meta is None else self._meta.get("content_type")

    def upload_from_filename(
        self, filename: str, *, content_type: str | None = None, if_generation_match: int | None = None
    ) -> None:
        bucket = self._bucket
        current = bucket._read_meta(self.name)
        live = 0 if current is None else int(current["generation"])
        if if_generation_match is not None and live != if_generation_match:
            raise PreconditionFailed(f"412 {self.name}: generation {live} != if_generation_match {if_generation_match}")
        checksum = google_crc32c.Checksum()

        def chunks() -> Iterator[bytes]:
            with open(filename, "rb") as src:
                while chunk := src.read(_CHUNK_BYTES):
                    checksum.update(chunk)
                    yield chunk

        data_path = bucket._data_path(self.name)
        _write_atomic(data_path, chunks())
        generation = max(time.time_ns() // 1000, bucket._last_generation + 1, live + 1)
        bucket._last_generation = generation
        meta = {
            "generation": generation,
            "size": data_path.stat().st_size,
            "crc32c": base64.b64encode(checksum.digest()).decode("ascii"),
            "metadata": None if self.metadata is None else dict(self.metadata),
            "updated": _now_iso(),
            "content_type": content_type,
        }
        bucket._write_meta(self.name, meta)
        self._meta = meta

    def download_to_file(self, file_obj: IO[bytes], **_: Any) -> None:
        if self._bucket._read_meta(self.name) is None:
            raise NotFound(f"{self.name} not found")
        with self._bucket._data_path(self.name).open("rb") as fh:
            while chunk := fh.read(_CHUNK_BYTES):
                file_obj.write(chunk)


class LocalObjectBucket:
    def __init__(self, root: Path, name: str = "local") -> None:
        self.root = Path(root)
        self.name = name
        self._last_generation = 0

    def _data_path(self, name: str) -> Path:
        return self.root / _check_name(name)

    def _meta_path(self, name: str) -> Path:
        return self.root / META_DIR / f"{_check_name(name)}.json"

    def _read_meta(self, name: str) -> dict[str, Any] | None:
        path = self._meta_path(name)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_meta(self, name: str, meta: dict[str, Any]) -> None:
        data = json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
        _write_atomic(self._meta_path(name), iter([data]))

    def blob(self, name: str) -> LocalObjectBlob:
        return LocalObjectBlob(self, name)

    def get_blob(self, name: str) -> LocalObjectBlob | None:
        meta = self._read_meta(name)
        return None if meta is None else LocalObjectBlob(self, name, meta)

    def list_blobs(self, prefix: str = "") -> list[LocalObjectBlob]:
        base = self.root / META_DIR
        if not base.is_dir():
            return []
        blobs = []
        for path in sorted(base.rglob("*.json")):
            if path.name.startswith("."):  # temp files of an interrupted write
                continue
            name = path.relative_to(base).as_posix()[: -len(".json")]
            if name.startswith(prefix):
                blobs.append(LocalObjectBlob(self, name, json.loads(path.read_text(encoding="utf-8"))))
        return blobs


class LocalObjectClient:
    """``storage.Client`` stand-in: every bucket name maps to the same local folder."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._bucket = LocalObjectBucket(self.root)

    def bucket(self, name: str) -> LocalObjectBucket:
        return self._bucket
