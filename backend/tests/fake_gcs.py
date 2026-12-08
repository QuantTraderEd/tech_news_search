"""In-memory fake of the google-cloud-storage client surface used by the backend.

Mirrors the GCS semantics the snapshot generation lock relies on:

- every write creates a new object version with a per-object increasing ``generation`` (1, 2, 3, ...);
- ``bucket.blob(name)`` is a bare handle without metadata (``generation is None``);
- ``bucket.get_blob(name)`` / ``list_blobs()`` return handles pinned to the current version's metadata;
- ``upload_from_filename(..., if_generation_match=g)`` raises ``PreconditionFailed`` (HTTP 412) unless the
  live generation equals ``g`` (``0`` = object must not exist), then updates the handle's generation.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from google.api_core.exceptions import NotFound, PreconditionFailed


@dataclass
class _Version:
    data: bytes
    generation: int
    md5_hash: str
    updated: dt.datetime
    downloads: int = 0


class FakeGcsBlob:
    def __init__(self, bucket: "FakeGcsBucket", name: str, version: _Version | None = None) -> None:
        self._bucket = bucket
        self.name = name
        self._version = version

    # -- metadata (None on a bare bucket.blob() handle, like the real client before reload) --
    @property
    def generation(self) -> int | None:
        return None if self._version is None else self._version.generation

    @property
    def md5_hash(self) -> str | None:
        return None if self._version is None else self._version.md5_hash

    @property
    def etag(self) -> str | None:
        return self.md5_hash

    @property
    def size(self) -> int | None:
        return None if self._version is None else len(self._version.data)

    @property
    def updated(self) -> dt.datetime | None:
        return None if self._version is None else self._version.updated

    @property
    def downloads(self) -> int:
        version = self._version or self._bucket.objects.get(self.name)
        return 0 if version is None else version.downloads

    # -- operations --
    def exists(self) -> bool:
        return self.name in self._bucket.objects

    def reload(self) -> None:
        current = self._bucket.objects.get(self.name)
        if current is None:
            raise NotFound(f"{self.name} not found")
        self._version = current

    def _read(self) -> bytes:
        version = self._version or self._bucket.objects.get(self.name)
        if version is None:
            raise NotFound(f"{self.name} not found")
        version.downloads += 1
        self._bucket.download_calls.append(self.name)
        return version.data

    def download_as_bytes(self) -> bytes:
        return self._read()

    def download_to_filename(self, filename: str) -> None:
        Path(filename).write_bytes(self._read())

    def upload_from_filename(self, filename: str, *, if_generation_match: int | None = None) -> None:
        self._bucket.upload_calls.append((self.name, if_generation_match))
        if self._bucket.before_upload is not None:
            self._bucket.before_upload(self.name)
        if if_generation_match is not None:
            current = self._bucket.objects.get(self.name)
            live = 0 if current is None else current.generation
            if live != if_generation_match:
                raise PreconditionFailed(
                    f"412 conditionNotMet: {self.name} generation {live} != {if_generation_match}"
                )
        self._version = self._bucket._write(self.name, Path(filename).read_bytes())


class FakeGcsBucket:
    def __init__(self, name: str = "test-bucket") -> None:
        self.name = name
        self.objects: dict[str, _Version] = {}
        self._last_generation: dict[str, int] = {}
        self.upload_calls: list[tuple[str, int | None]] = []
        self.download_calls: list[str] = []
        # Called at the start of every upload: lets tests inject a concurrent external write.
        self.before_upload: Callable[[str], None] | None = None

    def _write(self, name: str, data: bytes, md5_hash: str | None = None) -> _Version:
        generation = self._last_generation.get(name, 0) + 1
        self._last_generation[name] = generation
        version = _Version(
            data=data,
            generation=generation,
            md5_hash=md5_hash or hashlib.md5(data).hexdigest(),
            updated=dt.datetime(2026, 12, 8, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=generation),
        )
        self.objects[name] = version
        return version

    # -- test helpers (external writers) --
    def put_bytes(self, name: str, data: bytes, md5_hash: str | None = None) -> FakeGcsBlob:
        return FakeGcsBlob(self, name, self._write(name, data, md5_hash))

    def put_json(self, name: str, payload: object, md5_hash: str | None = None) -> FakeGcsBlob:
        return self.put_bytes(name, json.dumps(payload, ensure_ascii=False).encode("utf-8"), md5_hash)

    def generation_of(self, name: str) -> int:
        version = self.objects.get(name)
        return 0 if version is None else version.generation

    # -- google.cloud.storage.Bucket surface --
    def blob(self, name: str) -> FakeGcsBlob:
        return FakeGcsBlob(self, name)

    def get_blob(self, name: str) -> FakeGcsBlob | None:
        version = self.objects.get(name)
        return None if version is None else FakeGcsBlob(self, name, version)

    def list_blobs(self, prefix: str = "") -> list[FakeGcsBlob]:
        return [
            FakeGcsBlob(self, name, version)
            for name, version in sorted(self.objects.items())
            if name.startswith(prefix)
        ]


class FakeStorageClient:
    def __init__(self) -> None:
        self.buckets: dict[str, FakeGcsBucket] = {}

    def bucket(self, name: str) -> FakeGcsBucket:
        return self.buckets.setdefault(name, FakeGcsBucket(name))
