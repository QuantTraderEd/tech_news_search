"""GCS compressed SQLite snapshot manager for Cloud Run (/tmp) <-> local mode switching."""

from __future__ import annotations

import base64
import datetime as dt
import gzip
import json
import logging
import os
import shutil
import sqlite3
import struct
import tempfile
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, Iterator

import google_crc32c
import zstandard as zstd

from app.config import Settings, get_settings
from app.db.connection import (
    checkpoint_truncate,
    database_page_size,
    db_session,
    init_db,
    optimize_fts,
    vacuum_into,
)

logger = logging.getLogger(__name__)

_STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer

# `<DB>.snapshot.json` records which GCS snapshot generation the DB file at db_path derives from.
# Shared with app.db.pull_snapshot_cli (same file, same keys) so every SnapshotManager instance in a
# process — bootstrap, per-request SyncService, CLI — agrees on the DB's lineage.
SNAPSHOT_MARKER_SUFFIX = ".snapshot.json"

# I5-4: every page of the main database, in page order, as seen by the reading connection's transaction.
# sqlite_dbpage needs SQLITE_ENABLE_DBPAGE_VTAB (on in python:3.14-slim's SQLite 3.46.1, off in Ubuntu's 3.45.1).
_DBPAGE_SQL = "SELECT pgno, data FROM sqlite_dbpage('main') ORDER BY pgno"

# SnapshotStatus.method values of upload_snapshot (how the uploaded file was produced).
UPLOAD_METHOD_DBPAGE = "dbpage"  # pages streamed straight into the compressor, no staging copy (I5-4)
UPLOAD_METHOD_BACKUP = "backup"  # online backup API staging copy, then compressed
UPLOAD_METHOD_VACUUM_INTO = "vacuum_into"  # VACUUM INTO staging copy at the target page size (I2-2), then compressed

# SnapshotStatus.method values of download_snapshot (how the restored DB file was produced, I5-8).
DOWNLOAD_METHOD_STREAM = "stream"  # GCS bytes decompressed on the fly into the temp DB file (no compressed temp file)
DOWNLOAD_METHOD_FILE = "file"  # compressed temp file first, then decompress_file (pre-I5-8)

_GZIP_MAX_OUT_BYTES = 1024 * 1024  # cap on one zlib decompress() output while streaming a gzip snapshot
_SQLITE_MAGIC = b"SQLite format 3\x00"
_SQLITE_HEADER_BYTES = 100


class SnapshotStreamError(RuntimeError):
    """Raised when the sqlite_dbpage page stream is not a gap-free, full-size copy of the database (no upload)."""


class SnapshotDownloadError(RuntimeError):
    """A streamed snapshot restore failed decompression or an integrity check; nothing was restored.

    Deliberately not a ConnectionError/OSError subclass: google-cloud-storage retries (resumes with a Range
    request) on ConnectionError, and a sink that already consumed part of a chunk would then receive those
    bytes twice. Not a ValueError either, so the sync API does not turn a failed reload into HTTP 422.
    """


class LocalOnlyDatabaseError(RuntimeError):
    """The DB carries a local_db_marks row (a local retention roll or archive restore): never a production snapshot.

    Rows are written by ``retention_cli roll`` and ``archive_cli restore`` (I5-6). A DB without the table, or with
    the table empty, uploads exactly as before.
    """


def local_db_marks(db_path: Path) -> list[tuple[str, str]]:
    """(kind, created_at) rows of ``local_db_marks``, read through a read-only SQLite connection ([] without table)."""
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'local_db_marks'"
        ).fetchone()
        if exists is None:
            return []
        return [(str(r[0]), str(r[1])) for r in conn.execute("SELECT kind, created_at FROM local_db_marks ORDER BY kind")]
    finally:
        conn.close()


class SnapshotConflictError(RuntimeError):
    """Raised when the GCS snapshot changed since this DB was restored (HTTP 412 on upload)."""

    def __init__(self, *, gcs_uri: str, expected_generation: int, message: str | None = None) -> None:
        self.gcs_uri = gcs_uri
        self.expected_generation = expected_generation
        super().__init__(
            message
            or (
                f"GCS snapshot {gcs_uri} was updated elsewhere (expected generation {expected_generation}); "
                "upload aborted to avoid overwriting newer data."
            )
        )


@dataclass(frozen=True)
class SnapshotStatus:
    """Result metadata returned by snapshot bootstrap, download, upload, and refresh operations."""

    action: str
    storage_mode: str
    db_path: Path
    gcs_uri: str | None = None
    raw_bytes: int = 0
    compressed_bytes: int = 0
    generation: int | None = None  # GCS generation the DB derives from after the operation (0 = none)
    previous_generation: int | None = None  # Base generation before a refresh/reload
    page_size: int | None = None  # SQLite page size of the uploaded snapshot file
    compacted: bool = False  # True when the snapshot was rebuilt with VACUUM INTO (I2-2)
    method: str | None = None  # Upload: dbpage|backup|vacuum_into (I5-4); download: stream|file (I5-8)


def snapshot_marker_path(db_path: Path) -> Path:
    """Path of the `<DB>.snapshot.json` lineage marker next to db_path."""
    return db_path.with_name(db_path.name + SNAPSHOT_MARKER_SUFFIX)


def _coerce_generation(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def read_snapshot_marker(db_path: Path) -> dict[str, Any] | None:
    """Return the parsed lineage marker for db_path, or None when absent/unreadable."""
    marker = snapshot_marker_path(db_path)
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_snapshot_marker(
    db_path: Path,
    *,
    gcs_uri: str,
    generation: int | None,
    action: str,
    snapshot_size: int | None = None,
    snapshot_updated: Any = None,
) -> None:
    """Atomically record the GCS generation db_path derives from (pull_snapshot_cli compatible keys)."""
    updated = snapshot_updated.isoformat() if isinstance(snapshot_updated, dt.datetime) else snapshot_updated
    payload: dict[str, Any] = {
        "gcs_uri": gcs_uri,
        "generation": generation,
        "snapshot_size": snapshot_size,
        "snapshot_updated": updated,
        "action": action,
        "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    if db_path.is_file():
        st = db_path.stat()
        payload["db_size"] = st.st_size
        payload["db_mtime_ns"] = st.st_mtime_ns

    marker = snapshot_marker_path(db_path)
    fd, tmp_name = tempfile.mkstemp(dir=marker.parent, prefix=".snapshot_marker_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp_name, marker)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _is_precondition_failed(exc: BaseException) -> bool:
    """True for GCS HTTP 412 (if_generation_match mismatch)."""
    if getattr(exc, "code", None) == 412:
        return True
    try:
        from google.api_core.exceptions import PreconditionFailed
    except ImportError:  # pragma: no cover - google-api-core ships with google-cloud-storage
        return False
    return isinstance(exc, PreconditionFailed)


def _detect_compression(blob_name: str) -> str:
    lower = blob_name.lower()
    if lower.endswith(".zst") or lower.endswith(".zstd"):
        return "zstd"
    if lower.endswith(".gz"):
        return "gzip"
    return "none"


def compress_file(src_path: Path, dst_path: Path, compression: str) -> tuple[int, int]:
    """Compress src_path into dst_path using streaming zstd, gzip, or raw copy."""
    raw_size = src_path.stat().st_size

    if compression == "zstd":
        compressor = zstd.ZstdCompressor(level=3)
        with src_path.open("rb") as src_f, dst_path.open("wb") as dst_f:
            compressor.copy_stream(src_f, dst_f, read_size=_STREAM_CHUNK_BYTES)
    elif compression == "gzip":
        with src_path.open("rb") as src_f, gzip.open(dst_path, "wb", compresslevel=6) as dst_f:
            shutil.copyfileobj(src_f, dst_f, length=_STREAM_CHUNK_BYTES)
    elif compression == "none":
        shutil.copyfile(src_path, dst_path)
    else:
        raise ValueError(f"Unsupported snapshot compression: {compression}")

    return raw_size, dst_path.stat().st_size


def dbpage_supported(conn: sqlite3.Connection) -> bool:
    """True when this SQLite build has the sqlite_dbpage virtual table (SQLITE_ENABLE_DBPAGE_VTAB).

    Only "no such table: sqlite_dbpage" means unsupported. Any other OperationalError (database is locked,
    disk I/O error, ...) is re-raised, so a transient failure never silently switches an upload to the
    memory-hungry backup copy.
    """
    try:
        conn.execute("SELECT pgno FROM sqlite_dbpage('main') WHERE pgno = 1").fetchall()
    except sqlite3.OperationalError as exc:
        message = str(exc).lower()
        if "no such table" in message and "sqlite_dbpage" in message:
            return False
        raise
    return True


def sqlite_dbpage_available() -> bool:
    """dbpage_supported() probed on a private in-memory connection (never touches the DB file)."""
    conn = sqlite3.connect(":memory:")
    try:
        return dbpage_supported(conn)
    finally:
        conn.close()


@contextmanager
def _open_compressed_sink(dst_path: Path, compression: str) -> Iterator[BinaryIO]:
    """Writable stream into dst_path with the same codec settings as compress_file (closed on exit)."""
    if compression == "zstd":
        with dst_path.open("wb") as dst_f, zstd.ZstdCompressor(level=3).stream_writer(dst_f, closefd=False) as sink:
            yield sink  # type: ignore[misc]
    elif compression == "gzip":
        with gzip.open(dst_path, "wb", compresslevel=6) as sink:
            yield sink  # type: ignore[misc]
    elif compression == "none":
        with dst_path.open("wb") as sink:
            yield sink
    else:
        raise ValueError(f"Unsupported snapshot compression: {compression}")


def compress_database_pages(conn: sqlite3.Connection, dst_path: Path, compression: str) -> tuple[int, int, int]:
    """Compress every page of conn's main database, as one read transaction sees it, into dst_path.

    Returns (raw_bytes, compressed_bytes, page_size). The decompressed output is a standalone copy of the
    database file at the moment the transaction started: committed frames still in the WAL are included and
    later writes/checkpoints by other connections are not. Pages are read through SQLite (sqlite_dbpage),
    never with open() on the live file: closing any descriptor of that file in this process would drop the
    POSIX locks SQLite holds on it. Raises SnapshotStreamError unless the pages arrive numbered 1..page_count
    without gaps and each is exactly page_size bytes. The read transaction is always ended before returning.
    """
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN")  # deferred: the first read below pins the snapshot until the rollback
    pages = None
    try:
        page_count = int(conn.execute("PRAGMA page_count").fetchone()[0])
        page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
        seen = 0
        with _open_compressed_sink(dst_path, compression) as sink:
            pages = conn.execute(_DBPAGE_SQL)
            for pgno, data in pages:
                seen += 1
                if pgno != seen:
                    raise SnapshotStreamError(f"sqlite_dbpage returned page {pgno} where page {seen} was expected.")
                if data is None or len(data) != page_size:
                    size = None if data is None else len(data)
                    raise SnapshotStreamError(f"sqlite_dbpage page {pgno} has {size} bytes, expected {page_size}.")
                sink.write(data)
        if seen != page_count:
            raise SnapshotStreamError(f"sqlite_dbpage returned {seen} pages, expected page_count {page_count}.")
    finally:
        if pages is not None:
            pages.close()
        conn.rollback()
    return page_size * page_count, dst_path.stat().st_size, page_size


def decompress_file(src_path: Path, dst_path: Path, compression: str) -> tuple[int, int]:
    """Decompress src_path into dst_path using streaming zstd, gzip, or raw copy."""
    compressed_size = src_path.stat().st_size

    if compression == "zstd":
        decompressor = zstd.ZstdDecompressor()
        with src_path.open("rb") as src_f, dst_path.open("wb") as dst_f:
            decompressor.copy_stream(src_f, dst_f, read_size=_STREAM_CHUNK_BYTES)
    elif compression == "gzip":
        with gzip.open(src_path, "rb") as src_f, dst_path.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f, length=_STREAM_CHUNK_BYTES)
    elif compression == "none":
        shutil.copyfile(src_path, dst_path)
    else:
        raise ValueError(f"Unsupported snapshot compression: {compression}")

    return dst_path.stat().st_size, compressed_size


def _remove_wal_sidecars(db_path: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()


class _DecompressingSink:
    """Write-only, non-seekable target for blob.download_to_file(): decompresses into dst as bytes arrive (I5-8).

    The compressed snapshot is never stored. Rules that keep google-cloud-storage's resumable download exact:
    - every exception raised by write() is a SnapshotDownloadError (not retriable by the library), so a chunk that
      was partly consumed is never re-sent into the sink;
    - after one failure every later write() fails too;
    - compressed_bytes and the crc32c cover exactly the chunks write() accepted, i.e. what the library counts as
      downloaded and resumes after.
    There is deliberately no seek()/tell()/fileno(): a decompressive-transcoding response (which the library can
    only resume by seeking back to 0) fails at once instead of being decoded twice.
    """

    def __init__(self, dst: BinaryIO, compression: str) -> None:
        if compression == "zstd":
            self._dec: Any = zstd.ZstdDecompressor().decompressobj()
        elif compression == "gzip":
            self._dec = zlib.decompressobj(wbits=31)  # one gzip member, as compress_file / _open_compressed_sink write
        elif compression == "none":
            self._dec = None
        else:
            raise ValueError(f"Unsupported snapshot compression: {compression}")
        self._dst = dst
        self.compression = compression
        self.compressed_bytes = 0
        self.raw_bytes = 0
        self._crc = google_crc32c.Checksum()
        self._error: BaseException | None = None

    def write(self, data: Any) -> int:
        if self._error is not None:
            raise SnapshotDownloadError(f"snapshot stream already failed: {self._error!r}")
        size = len(data)
        if not size:
            return 0
        try:
            if self.compression == "zstd":
                self._write_zstd(data)
            elif self.compression == "gzip":
                self._write_gzip(bytes(data))
            else:
                self._emit(data)
        except SnapshotDownloadError as exc:
            self._error = exc
            raise
        except Exception as exc:  # zstd.ZstdError, zlib.error, OSError (ENOSPC, EPIPE, ...), ...
            self._error = exc
            raise SnapshotDownloadError(f"snapshot decompression failed: {type(exc).__name__}: {exc}") from exc
        self._crc.update(bytes(data))
        self.compressed_bytes += size
        return size

    def _write_zstd(self, data: Any) -> None:
        if self._dec.eof:
            raise SnapshotDownloadError("bytes after the end of the zstd frame")
        self._emit(self._dec.decompress(data))
        if self._dec.eof and self._dec.unused_data:
            raise SnapshotDownloadError("bytes after the end of the zstd frame")

    def _write_gzip(self, chunk: bytes) -> None:
        if self._dec.eof:
            raise SnapshotDownloadError("bytes after the end of the gzip member")
        while True:
            out = self._dec.decompress(chunk, _GZIP_MAX_OUT_BYTES)
            self._emit(out)
            chunk = self._dec.unconsumed_tail
            if self._dec.eof:
                if chunk or self._dec.unused_data:
                    raise SnapshotDownloadError("bytes after the end of the gzip member")
                return
            if not chunk and len(out) < _GZIP_MAX_OUT_BYTES:
                return  # input consumed and no output left pending

    def _emit(self, out: Any) -> None:
        if out:
            self._dst.write(out)
            self.raw_bytes += len(out)

    @property
    def crc32c(self) -> str:
        """crc32c of the accepted compressed bytes, encoded like GCS object metadata (base64 of big-endian 4 bytes)."""
        return base64.b64encode(self._crc.digest()).decode("ascii")

    def finish(self) -> None:
        """Require the compressed stream to have ended exactly at its end marker, then flush dst."""
        if self._error is not None:
            raise SnapshotDownloadError(f"snapshot stream failed: {self._error!r}")
        if self.compression == "zstd":
            if not self._dec.eof:
                raise SnapshotDownloadError("zstd frame incomplete (the stream ended before the end of the frame)")
            if self._dec.unused_data:
                raise SnapshotDownloadError("bytes after the end of the zstd frame")
        elif self.compression == "gzip" and not self._dec.eof:
            raise SnapshotDownloadError("gzip member incomplete (the stream ended before the end of the member)")
        try:
            self._dst.flush()
        except OSError as exc:
            raise SnapshotDownloadError(f"could not write the restored snapshot: {exc}") from exc


def _check_streamed_download(
    sink: _DecompressingSink, expected_size: Any, expected_crc32c: str | None, gcs_uri: str
) -> None:
    """Compare what the sink accepted with the object metadata captured before the download started.

    The library verifies crc32c only when the whole object arrived in one 200 response; after a resumed (206)
    download it checks nothing, so this check is what catches a corrupted resumed response.
    """
    if expected_size is not None and sink.compressed_bytes != int(expected_size):
        raise SnapshotDownloadError(
            f"received {sink.compressed_bytes} compressed bytes, object size is {int(expected_size)} ({gcs_uri})"
        )
    if expected_crc32c:
        if sink.crc32c != expected_crc32c:
            raise SnapshotDownloadError(
                f"crc32c mismatch: received {sink.crc32c}, object metadata {expected_crc32c} ({gcs_uri})"
            )
    else:
        logger.warning(
            "GCS snapshot %s metadata has no crc32c; streamed download checked by size and stream end only.",
            gcs_uri,
        )


def _verify_restored_sqlite_file(path: Path) -> int:
    """Cheap structural check of a restored temp file before it replaces the DB. Returns its page size.

    Only ever called on the private temp file, never on the live DB: opening and closing a descriptor of a file
    SQLite has open in this process would drop SQLite's POSIX locks on it.
    """
    size = path.stat().st_size
    with path.open("rb") as fh:
        header = fh.read(_SQLITE_HEADER_BYTES)
    if len(header) < _SQLITE_HEADER_BYTES or header[:16] != _SQLITE_MAGIC:
        raise SnapshotDownloadError(f"restored snapshot is not an SQLite database ({size} bytes)")
    page_size = struct.unpack(">H", header[16:18])[0]
    page_size = 65536 if page_size == 1 else page_size
    if page_size < 512 or page_size > 65536 or page_size & (page_size - 1):
        raise SnapshotDownloadError(f"restored snapshot has an invalid SQLite page size {page_size}")
    if size < page_size or size % page_size:
        raise SnapshotDownloadError(f"restored snapshot size {size} is not a whole number of {page_size}-byte pages")
    change_counter, page_count = struct.unpack(">II", header[24:32])
    version_valid_for = struct.unpack(">I", header[92:96])[0]
    # The in-header page count is authoritative only when it is non-zero and the change counter matches
    # version-valid-for (always true for files written by SQLite >= 3.7.0).
    if page_count > 0 and change_counter == version_valid_for and page_count * page_size != size:
        raise SnapshotDownloadError(
            f"restored snapshot size {size} != {page_count} pages x {page_size} bytes (SQLite header)"
        )
    return page_size


class SnapshotManager:
    """Manages downloading and uploading compressed SQLite snapshots to GCS."""

    def __init__(
        self,
        settings: Settings | None = None,
        storage_client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._storage_client = storage_client

    @property
    def gcs_uri(self) -> str:
        return f"gs://{self.settings.gcs_bucket_name}/{self.settings.gcs_snapshot_blob}"

    def _get_bucket(self) -> Any:
        client = self._storage_client
        if client is None:
            from google.cloud import storage

            client = storage.Client()
            self._storage_client = client
        return client.bucket(self.settings.gcs_bucket_name)

    def _get_blob(self) -> Any:
        """Fresh blob handle without generation metadata (used for unconditional/conditional uploads)."""
        return self._get_bucket().blob(self.settings.gcs_snapshot_blob)

    def _fetch_remote_blob(self) -> Any | None:
        """Blob with server metadata (generation pinned), or None when the snapshot does not exist."""
        return self._get_bucket().get_blob(self.settings.gcs_snapshot_blob)

    def remote_generation(self) -> int:
        """Current GCS snapshot generation (0 when the snapshot object does not exist)."""
        blob = self._fetch_remote_blob()
        if blob is None:
            return 0
        generation = _coerce_generation(getattr(blob, "generation", None))
        if generation is None:
            raise RuntimeError(f"GCS snapshot {self.gcs_uri} metadata has no generation.")
        return generation

    def local_generation(self) -> int | None:
        """GCS generation db_path derives from per its marker (0 = started empty, None = unknown)."""
        data = read_snapshot_marker(self.settings.db_path)
        if data is None or data.get("gcs_uri") != self.gcs_uri:
            return None
        return _coerce_generation(data.get("generation"))

    def _record(self, *, generation: int | None, action: str, blob: Any | None = None) -> None:
        write_snapshot_marker(
            self.settings.db_path,
            gcs_uri=self.gcs_uri,
            generation=generation,
            action=action,
            snapshot_size=getattr(blob, "size", None) if blob is not None else None,
            snapshot_updated=getattr(blob, "updated", None) if blob is not None else None,
        )

    def refresh_if_stale(self) -> SnapshotStatus:
        """Reload the GCS snapshot into db_path when its generation differs from the local base.

        Called right before an incremental sync in cloud_run_snapshot mode so a warm instance never
        layers new rows on top of a snapshot that was superseded elsewhere (e.g. a local bulk upload).
        """
        db_path = self.settings.db_path
        if not self.settings.is_cloud_run_snapshot_mode:
            return SnapshotStatus(
                action="skipped_local_mode",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
            )

        local_gen = self.local_generation()
        remote_gen = self.remote_generation()

        if remote_gen == 0 and db_path.is_file():
            if local_gen != 0:
                logger.warning(
                    "GCS snapshot %s is missing (local base generation=%s); keeping local DB %s, "
                    "next upload will create the snapshot.",
                    self.gcs_uri,
                    local_gen,
                    db_path,
                )
                self._record(generation=0, action="remote_missing")
                return SnapshotStatus(
                    action="remote_missing",
                    storage_mode=self.settings.storage_mode,
                    db_path=db_path,
                    gcs_uri=self.gcs_uri,
                    generation=0,
                    previous_generation=local_gen,
                )
            return SnapshotStatus(
                action="up_to_date",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
                gcs_uri=self.gcs_uri,
                generation=0,
                previous_generation=0,
            )

        if local_gen == remote_gen and db_path.is_file():
            return SnapshotStatus(
                action="up_to_date",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
                gcs_uri=self.gcs_uri,
                generation=local_gen,
                previous_generation=local_gen,
            )

        logger.info(
            "GCS snapshot generation changed (local=%s -> remote=%s); reloading %s into %s before sync.",
            local_gen,
            remote_gen,
            self.gcs_uri,
            db_path,
        )
        status = self.download_snapshot()
        logger.info(
            "Reloaded GCS snapshot %s: generation %s -> %s (%s).",
            self.gcs_uri,
            local_gen,
            status.generation,
            status.action,
        )
        return replace(
            status,
            action="reloaded" if status.action == "restored" else status.action,
            previous_generation=local_gen,
        )

    def download_snapshot(self, *, force: bool = False) -> SnapshotStatus:
        """Download and atomically restore the compressed SQLite snapshot to db_path.

        How the restored file is produced (SnapshotStatus.method):
        - "stream" (default, I5-8): blob.download_to_file() feeds a _DecompressingSink that decompresses straight
          into the temp DB file, so no compressed temp file exists (/tmp peak: one DB size on a cold start, old +
          new DB on a reload). Before the temp file replaces the DB, four checks must pass: the received byte
          count and crc32c equal the object metadata captured before the download, the compressed stream ended
          exactly at its end marker, and the file has a consistent SQLite header.
        - "file" (SNAPSHOT_STREAM_DOWNLOAD_ENABLED=false): the compressed object is first saved to a temp file
          and then decompressed (pre-I5-8 behaviour).
        Any failure leaves the DB file, its WAL sidecars and the marker untouched and removes the temp files.
        """
        if not force and not self.settings.is_cloud_run_snapshot_mode:
            return SnapshotStatus(
                action="skipped_local_mode",
                storage_mode=self.settings.storage_mode,
                db_path=self.settings.db_path,
            )

        db_path = self.settings.db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # get_blob() returns metadata (generation) and pins the download to that exact generation,
        # so the generation recorded in the marker always matches the restored bytes.
        blob = self._fetch_remote_blob()

        if blob is None:
            logger.info("GCS snapshot %s not found; initializing empty DB at %s.", self.gcs_uri, db_path)
            init_db(db_path, settings=self.settings)
            self._record(generation=0, action="initialized_empty")
            return SnapshotStatus(
                action="initialized_empty",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
                gcs_uri=self.gcs_uri,
                generation=0,
            )

        compression = _detect_compression(self.settings.gcs_snapshot_blob)
        method = DOWNLOAD_METHOD_STREAM if self.settings.snapshot_stream_download_enabled else DOWNLOAD_METHOD_FILE
        # Capture the expected values BEFORE downloading: download_to_file()/download_to_filename() overwrite
        # blob.crc32c / generation / etag from the last response's headers.
        generation = _coerce_generation(getattr(blob, "generation", None))
        expected_size = getattr(blob, "size", None)
        expected_crc32c = getattr(blob, "crc32c", None)
        started = time.perf_counter()
        download_tmp: Path | None = None
        restored_tmp: Path | None = None

        try:
            logger.info("Downloading GCS snapshot %s -> %s (method=%s)", self.gcs_uri, db_path, method)
            if method == DOWNLOAD_METHOD_STREAM:
                with tempfile.NamedTemporaryFile(
                    dir=db_path.parent,
                    prefix=".snapshot_db_",
                    delete=False,
                ) as db_f:
                    restored_tmp = Path(db_f.name)
                    sink = _DecompressingSink(db_f, compression)
                    # No arguments: same checksum="auto" / DEFAULT_RETRY defaults as download_to_filename.
                    blob.download_to_file(sink)
                    _check_streamed_download(sink, expected_size, expected_crc32c, self.gcs_uri)
                    sink.finish()
                _verify_restored_sqlite_file(restored_tmp)
                raw_bytes, compressed_bytes = restored_tmp.stat().st_size, sink.compressed_bytes
            else:
                with tempfile.NamedTemporaryFile(
                    dir=db_path.parent,
                    prefix=".snapshot_dl_",
                    delete=False,
                ) as dl_f:
                    download_tmp = Path(dl_f.name)

                with tempfile.NamedTemporaryFile(
                    dir=db_path.parent,
                    prefix=".snapshot_db_",
                    delete=False,
                ) as db_f:
                    restored_tmp = Path(db_f.name)

                blob.download_to_filename(str(download_tmp))
                raw_bytes, compressed_bytes = decompress_file(download_tmp, restored_tmp, compression)

            _remove_wal_sidecars(db_path)
            os.replace(restored_tmp, db_path)
            restored_tmp = None  # Moved into final path

            # Ensure newer tables/indexes/triggers are present without losing restored data.
            init_db(db_path, settings=self.settings)
            self._record(generation=generation, action="restored", blob=blob)
            logger.info(
                "Restored snapshot generation %s (%d compressed -> %d raw bytes, method=%s, %.1fs) to %s",
                generation,
                compressed_bytes,
                raw_bytes,
                method,
                time.perf_counter() - started,
                db_path,
            )
            return SnapshotStatus(
                action="restored",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
                gcs_uri=self.gcs_uri,
                raw_bytes=raw_bytes,
                compressed_bytes=compressed_bytes,
                generation=generation,
                method=method,
            )
        finally:
            for tmp_path in (download_tmp, restored_tmp):
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()

    def upload_snapshot(
        self,
        *,
        force: bool = False,
        run_optimize: bool = True,
        compact_page_size: bool | None = None,
    ) -> SnapshotStatus:
        """Compress a consistent copy of the SQLite DB and atomically upload it to GCS.

        How the uploaded file is produced (SnapshotStatus.method; the live DB is never rewritten):
        - "vacuum_into": the page size must be rewritten. compact_page_size None (default, "auto") picks this
          only when the live DB's page size differs from SQLITE_PAGE_SIZE (I2-2 one-time migration: the next
          upload converts a 4 KiB snapshot, later uploads take the paths below); True always picks it (a
          defragmented snapshot even when the page size already matches); False never does. ``VACUUM INTO``
          writes a staging copy at the target page size (read transaction only, writers are not blocked).
        - "backup": SNAPSHOT_DIRECT_COMPRESS_ENABLED=false, or this SQLite build lacks sqlite_dbpage. The online
          backup API writes a byte-for-byte staging copy, which is then compressed (pre-I5-4 behaviour).
        - "dbpage" (otherwise): no staging copy. compress_database_pages() streams every page through SQLite
          inside one read transaction straight into the compressor, so /tmp peaks at DB + compressed file
          instead of DB + staging copy + compressed file (I5-4). A SnapshotStreamError aborts the upload; there
          is deliberately no automatic fallback to "backup" (it needs one more DB size of memory).

        force=False uploads with ``if_generation_match`` set to the DB's base generation (0 when the
        DB started empty or its lineage is unknown, i.e. "create only"), so a snapshot replaced
        elsewhere is never overwritten; GCS answers 412 and SnapshotConflictError is raised.
        force=True (explicit admin overwrite, e.g. from a local shell) uploads unconditionally.
        Either way the new generation is recorded in the marker on success.
        """
        if not force and not self.settings.is_cloud_run_snapshot_mode:
            return SnapshotStatus(
                action="skipped_local_mode",
                storage_mode=self.settings.storage_mode,
                db_path=self.settings.db_path,
            )

        db_path = self.settings.db_path
        if not db_path.is_file():
            raise FileNotFoundError(f"SQLite database does not exist at {db_path}")
        marks = local_db_marks(db_path)
        if marks:
            raise LocalOnlyDatabaseError(
                f"{db_path} is a local-only DB ({', '.join(f'{k} at {t}' for k, t in marks)}); "
                "it is never uploaded as the production snapshot."
            )

        compression = _detect_compression(self.settings.gcs_snapshot_blob)
        staging_db: Path | None = None
        compressed_tmp: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=db_path.parent,
                prefix=".snapshot_upload_",
                delete=False,
            ) as comp_f:
                compressed_tmp = Path(comp_f.name)

            with db_session(db_path, settings=self.settings, commit=True) as src_conn:
                if run_optimize:
                    optimize_fts(src_conn)
                    src_conn.commit()
                prepare_started = time.perf_counter()
                checkpoint_truncate(src_conn)

                target_page_size = int(self.settings.sqlite_page_size)
                compact = (
                    database_page_size(src_conn) != target_page_size
                    if compact_page_size is None
                    else bool(compact_page_size)
                )
                method = self._select_upload_method(src_conn, compact=compact)
                if method == UPLOAD_METHOD_DBPAGE:
                    raw_bytes, compressed_bytes, snapshot_page_size = compress_database_pages(
                        src_conn, compressed_tmp, compression
                    )
                else:
                    # Staging copy (DB-sized file next to the DB) only for the copy-then-compress methods.
                    with tempfile.NamedTemporaryFile(
                        dir=db_path.parent,
                        prefix=".snapshot_stage_",
                        suffix=".db",
                        delete=False,
                    ) as stage_f:
                        staging_db = Path(stage_f.name)
                    if method == UPLOAD_METHOD_VACUUM_INTO:
                        vacuum_into(src_conn, staging_db, page_size=target_page_size)
                    else:
                        dst_conn = sqlite3.connect(str(staging_db))
                        try:
                            src_conn.backup(dst_conn)
                            dst_conn.commit()
                        finally:
                            dst_conn.close()

            if staging_db is not None:
                staging_conn = sqlite3.connect(str(staging_db))
                try:
                    snapshot_page_size = database_page_size(staging_conn)
                finally:
                    staging_conn.close()
                raw_bytes, compressed_bytes = compress_file(staging_db, compressed_tmp, compression)
            prepare_sec = time.perf_counter() - prepare_started

            expected_generation: int | None = None
            if not force:
                expected_generation = self.local_generation() or 0
            blob = self._get_blob()
            logger.info(
                "Uploading SQLite snapshot (%d raw -> %d compressed bytes, page_size=%d, method=%s%s, "
                "prepared in %.1fs) to %s (%s)",
                raw_bytes,
                compressed_bytes,
                snapshot_page_size,
                method,
                ", compacted" if compact else "",
                prepare_sec,
                self.gcs_uri,
                "forced" if expected_generation is None else f"if_generation_match={expected_generation}",
            )
            try:
                if expected_generation is None:
                    blob.upload_from_filename(str(compressed_tmp))
                else:
                    blob.upload_from_filename(str(compressed_tmp), if_generation_match=expected_generation)
            except Exception as exc:
                if expected_generation is not None and _is_precondition_failed(exc):
                    logger.warning(
                        "Snapshot upload rejected: %s changed since base generation %s (HTTP 412).",
                        self.gcs_uri,
                        expected_generation,
                    )
                    raise SnapshotConflictError(
                        gcs_uri=self.gcs_uri,
                        expected_generation=expected_generation,
                    ) from exc
                raise

            new_generation = self._uploaded_generation(blob)
            self._record(generation=new_generation, action="uploaded", blob=blob)
            logger.info(
                "Uploaded snapshot %s: generation %s -> %s",
                self.gcs_uri,
                "forced" if expected_generation is None else expected_generation,
                new_generation,
            )

            return SnapshotStatus(
                action="uploaded",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
                gcs_uri=self.gcs_uri,
                raw_bytes=raw_bytes,
                compressed_bytes=compressed_bytes,
                generation=new_generation,
                previous_generation=expected_generation,
                page_size=snapshot_page_size,
                compacted=compact,
                method=method,
            )
        finally:
            for tmp_path in (staging_db, compressed_tmp):
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()

    def _select_upload_method(self, conn: sqlite3.Connection, *, compact: bool) -> str:
        """Pick how upload_snapshot produces the file (see its docstring; first matching rule wins)."""
        if compact:
            return UPLOAD_METHOD_VACUUM_INTO
        if not self.settings.snapshot_direct_compress_enabled:
            return UPLOAD_METHOD_BACKUP
        if not dbpage_supported(conn):
            if self.settings.is_cloud_run_snapshot_mode:
                logger.warning(
                    "SQLite %s has no sqlite_dbpage; snapshot upload falls back to a full staging copy "
                    "(method=backup, about one more DB size of /tmp memory).",
                    sqlite3.sqlite_version,
                )
            return UPLOAD_METHOD_BACKUP
        return UPLOAD_METHOD_DBPAGE

    def _uploaded_generation(self, blob: Any) -> int | None:
        """Generation of the object just written (upload response metadata, else a metadata re-read)."""
        generation = _coerce_generation(getattr(blob, "generation", None))
        if generation is not None:
            return generation
        try:
            remote = self._fetch_remote_blob()
        except Exception:  # pragma: no cover - best effort; marker falls back to "unknown"
            logger.warning("Could not read generation of uploaded snapshot %s", self.gcs_uri, exc_info=True)
            return None
        return None if remote is None else _coerce_generation(getattr(remote, "generation", None))


def bootstrap_database(
    settings: Settings | None = None,
    *,
    storage_client: Any | None = None,
) -> SnapshotStatus:
    """Initialize local DB or download & restore GCS snapshot depending on STORAGE_MODE."""
    cfg = settings or get_settings()
    if cfg.is_cloud_run_snapshot_mode:
        manager = SnapshotManager(settings=cfg, storage_client=storage_client)
        return manager.download_snapshot()

    init_db(cfg.db_path, settings=cfg)
    return SnapshotStatus(
        action="initialized_local",
        storage_mode=cfg.storage_mode,
        db_path=cfg.db_path,
    )
