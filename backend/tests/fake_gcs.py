"""In-memory fake of the google-cloud-storage client surface used by the backend.

Mirrors the GCS semantics the snapshot generation lock relies on:

- every write creates a new object version with a per-object increasing ``generation`` (1, 2, 3, ...);
- ``bucket.blob(name)`` is a bare handle without metadata (``generation is None``);
- ``bucket.get_blob(name)`` / ``list_blobs()`` return handles pinned to the current version's metadata;
- ``upload_from_filename(..., if_generation_match=g)`` raises ``PreconditionFailed`` (HTTP 412) unless the
  live generation equals ``g`` (``0`` = object must not exist), then updates the handle's generation.
- ``crc32c`` metadata uses the real encoding (base64 of the big-endian CRC32C); ``download_to_file`` writes the
  object into the given file object in 8,192-byte chunks, like the real client's single-GET download (I5-8).

Download fault injection (bucket attributes, for the streamed snapshot restore tests):
- ``download_chunks(data) -> chunks``: replaces the chunk list download_to_file writes (truncate, repeat, flip);
- ``download_error``: raised after every chunk was written (mimics the library's ``DataCorruption``);
- ``during_download(name)``: called after the first chunk was written (download_to_filename: after the file is
  written), so tests can look at the temp files that exist mid-download.

Object metadata and upload fault injection (I5-5 archive objects; defaults keep the behaviour above):
- ``blob.metadata`` set on a handle before ``upload_from_filename`` is stored with the object and returned by
  ``get_blob`` / ``list_blobs``; ``content_type`` passed to the upload is stored too (``blob.content_type``);
- ``upload_requests``: every upload as a dict (name, content_type, if_generation_match, metadata);
- ``upload_error``: raised at the start of an upload, before anything is stored;
- ``fail_upload_after_store``: the next upload stores the object and then raises ``PreconditionFailed`` (what the
  real client reports when its response was lost and the retried request met ``ifGenerationMatch=0``); resets itself.
"""

from __future__ import annotations

import json
import base64
import hashlib
import datetime as dt
from typing import IO, Callable, Iterable
from pathlib import Path
from dataclasses import dataclass

import google_crc32c
from google.api_core.exceptions import NotFound, PreconditionFailed

DOWNLOAD_CHUNK_BYTES = 8192  # google-cloud-storage _SINGLE_GET_CHUNK_SIZE


def crc32c_b64(data: bytes) -> str:
    """CRC32C in GCS metadata / x-goog-hash encoding."""
    return base64.b64encode(google_crc32c.Checksum(data).digest()).decode("ascii")


def split_chunks(data: bytes, size: int = DOWNLOAD_CHUNK_BYTES) -> list[bytes]:
    return [data[i : i + size] for i in range(0, len(data), size)]


@dataclass
class _Version:
    data: bytes
    generation: int
    md5_hash: str
    updated: dt.datetime
    crc32c: str | None = None
    downloads: int = 0
    metadata: dict[str, str] | None = None
    content_type: str | None = None


class FakeGcsBlob:
    def __init__(self, bucket: "FakeGcsBucket", name: str, version: _Version | None = None) -> None:
        self._bucket = bucket
        self.name = name
        self._version = version
        self._local_metadata: dict[str, str] | None = None
        self._metadata_set = False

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
    def crc32c(self) -> str | None:
        return None if self._version is None else self._version.crc32c

    @property
    def updated(self) -> dt.datetime | None:
        return None if self._version is None else self._version.updated

    @property
    def metadata(self) -> dict[str, str] | None:
        if self._metadata_set:
            return self._local_metadata
        if self._version is None or self._version.metadata is None:
            return None
        return dict(self._version.metadata)

    @metadata.setter
    def metadata(self, value: dict[str, str] | None) -> None:
        self._local_metadata = None if value is None else dict(value)
        self._metadata_set = True

    @property
    def content_type(self) -> str | None:
        return None if self._version is None else self._version.content_type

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

    def download_as_bytes(self, *, timeout: object = None, retry: object = None) -> bytes:
        self._bucket.request_options.append(("download_as_bytes", self.name, timeout, retry))
        return self._read()

    def download_to_filename(self, filename: str) -> None:
        Path(filename).write_bytes(self._read())
        if self._bucket.during_download is not None:
            self._bucket.during_download(self.name)

    def download_to_file(self, file_obj: IO[bytes], **kwargs: object) -> None:
        bucket = self._bucket
        bucket.download_to_file_calls.append((self.name, file_obj, dict(kwargs)))
        data = self._read()
        chunks = list(bucket.download_chunks(data)) if bucket.download_chunks is not None else split_chunks(data)
        for i, chunk in enumerate(chunks):
            file_obj.write(chunk)
            if i == 0 and bucket.during_download is not None:
                bucket.during_download(self.name)
        if bucket.download_error is not None:
            raise bucket.download_error

    def upload_from_filename(
        self, filename: str, *, content_type: str | None = None, if_generation_match: int | None = None
    ) -> None:
        bucket = self._bucket
        bucket.upload_calls.append((self.name, if_generation_match))
        bucket.upload_requests.append(
            {
                "name": self.name,
                "content_type": content_type,
                "if_generation_match": if_generation_match,
                "metadata": self.metadata,
            }
        )
        if bucket.before_upload is not None:
            bucket.before_upload(self.name)
        if bucket.upload_error is not None:
            raise bucket.upload_error
        if if_generation_match is not None:
            current = self._bucket.objects.get(self.name)
            live = 0 if current is None else current.generation
            if live != if_generation_match:
                raise PreconditionFailed(
                    f"412 conditionNotMet: {self.name} generation {live} != {if_generation_match}"
                )
        metadata = self._local_metadata if self._metadata_set else None
        self._version = bucket._write(
            self.name, Path(filename).read_bytes(), metadata=metadata, content_type=content_type
        )
        self._metadata_set = False
        if bucket.fail_upload_after_store:
            bucket.fail_upload_after_store = False
            raise PreconditionFailed(f"412 conditionNotMet: {self.name} (retry after a lost response)")

    def upload_from_string(
        self, data: bytes | str, content_type: str | None = None, *, timeout: object = None, retry: object = None
    ) -> None:
        self._bucket.request_options.append(("upload_from_string", self.name, timeout, retry))
        raw = data.encode("utf-8") if isinstance(data, str) else data
        self._version = self._bucket._write(self.name, raw, content_type=content_type)


class FakeGcsBucket:
    def __init__(self, name: str = "test-bucket") -> None:
        self.name = name
        self.objects: dict[str, _Version] = {}
        self._last_generation: dict[str, int] = {}
        self.upload_calls: list[tuple[str, int | None]] = []
        self.download_calls: list[str] = []
        # Called at the start of every upload: lets tests inject a concurrent external write.
        self.before_upload: Callable[[str], None] | None = None
        # Download fault injection / observation (see module docstring).
        self.download_chunks: Callable[[bytes], Iterable[bytes]] | None = None
        self.download_error: BaseException | None = None
        self.during_download: Callable[[str], None] | None = None
        self.download_to_file_calls: list[tuple[str, object, dict[str, object]]] = []
        # (method, blob name, timeout, retry) of every download_as_bytes / upload_from_string call.
        self.request_options: list[tuple[str, str, object, object]] = []
        # Upload observation / fault injection (see module docstring).
        self.upload_requests: list[dict[str, object]] = []
        self.upload_error: BaseException | None = None
        self.fail_upload_after_store = False

    def _write(
        self,
        name: str,
        data: bytes,
        md5_hash: str | None = None,
        *,
        metadata: dict[str, str] | None = None,
        content_type: str | None = None,
    ) -> _Version:
        generation = self._last_generation.get(name, 0) + 1
        self._last_generation[name] = generation
        version = _Version(
            data=data,
            generation=generation,
            md5_hash=md5_hash or hashlib.md5(data).hexdigest(),
            # modulo: unchanged for small generations, no overflow for realistic ones (~1.8e15)
            updated=dt.datetime(2026, 12, 8, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=generation % 1_000_000),
            crc32c=crc32c_b64(data),
            metadata=None if metadata is None else dict(metadata),
            content_type=content_type,
        )
        self.objects[name] = version
        return version

    # -- test helpers (external writers) --
    def put_bytes(
        self, name: str, data: bytes, md5_hash: str | None = None, *, metadata: dict[str, str] | None = None
    ) -> FakeGcsBlob:
        return FakeGcsBlob(self, name, self._write(name, data, md5_hash, metadata=metadata))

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
