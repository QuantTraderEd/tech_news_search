"""GCS compressed SQLite snapshot manager for Cloud Run (/tmp) <-> local mode switching."""

from __future__ import annotations

import gzip
import logging
import os
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import zstandard as zstd

from app.config import Settings, get_settings
from app.db.connection import checkpoint_truncate, db_session, init_db, optimize_fts

logger = logging.getLogger(__name__)

_STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer


@dataclass(frozen=True)
class SnapshotStatus:
    """Result metadata returned by snapshot bootstrap, download, and upload operations."""

    action: str
    storage_mode: str
    db_path: Path
    gcs_uri: str | None = None
    raw_bytes: int = 0
    compressed_bytes: int = 0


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

    def _get_blob(self) -> Any:
        client = self._storage_client
        if client is None:
            from google.cloud import storage

            client = storage.Client()
            self._storage_client = client
        bucket = client.bucket(self.settings.gcs_bucket_name)
        return bucket.blob(self.settings.gcs_snapshot_blob)

    def download_snapshot(self, *, force: bool = False) -> SnapshotStatus:
        """Download and atomically restore the compressed SQLite snapshot to db_path."""
        if not force and not self.settings.is_cloud_run_snapshot_mode:
            return SnapshotStatus(
                action="skipped_local_mode",
                storage_mode=self.settings.storage_mode,
                db_path=self.settings.db_path,
            )

        db_path = self.settings.db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        blob = self._get_blob()

        if not blob.exists():
            logger.info("GCS snapshot %s not found; initializing empty DB at %s.", self.gcs_uri, db_path)
            init_db(db_path, settings=self.settings)
            return SnapshotStatus(
                action="initialized_empty",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
                gcs_uri=self.gcs_uri,
            )

        compression = _detect_compression(self.settings.gcs_snapshot_blob)
        download_tmp: Path | None = None
        restored_tmp: Path | None = None

        try:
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

            logger.info("Downloading GCS snapshot %s -> %s", self.gcs_uri, db_path)
            blob.download_to_filename(str(download_tmp))
            raw_bytes, compressed_bytes = decompress_file(download_tmp, restored_tmp, compression)

            _remove_wal_sidecars(db_path)
            os.replace(restored_tmp, db_path)
            restored_tmp = None  # Moved into final path

            # Ensure newer tables/indexes/triggers are present without losing restored data.
            init_db(db_path, settings=self.settings)
            logger.info(
                "Restored snapshot (%d compressed -> %d raw bytes) to %s",
                compressed_bytes,
                raw_bytes,
                db_path,
            )
            return SnapshotStatus(
                action="restored",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
                gcs_uri=self.gcs_uri,
                raw_bytes=raw_bytes,
                compressed_bytes=compressed_bytes,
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
    ) -> SnapshotStatus:
        """Create a consistent SQLite backup, compress it, and atomically upload to GCS."""
        if not force and not self.settings.is_cloud_run_snapshot_mode:
            return SnapshotStatus(
                action="skipped_local_mode",
                storage_mode=self.settings.storage_mode,
                db_path=self.settings.db_path,
            )

        db_path = self.settings.db_path
        if not db_path.is_file():
            raise FileNotFoundError(f"SQLite database does not exist at {db_path}")

        compression = _detect_compression(self.settings.gcs_snapshot_blob)
        staging_db: Path | None = None
        compressed_tmp: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=db_path.parent,
                prefix=".snapshot_stage_",
                suffix=".db",
                delete=False,
            ) as stage_f:
                staging_db = Path(stage_f.name)

            with tempfile.NamedTemporaryFile(
                dir=db_path.parent,
                prefix=".snapshot_upload_",
                delete=False,
            ) as comp_f:
                compressed_tmp = Path(comp_f.name)

            # Produce a clean, consistent standalone SQLite file using the online backup API.
            with db_session(db_path, settings=self.settings, commit=True) as src_conn:
                if run_optimize:
                    optimize_fts(src_conn)
                    src_conn.commit()
                checkpoint_truncate(src_conn)

                dst_conn = sqlite3.connect(str(staging_db))
                try:
                    src_conn.backup(dst_conn)
                    dst_conn.commit()
                finally:
                    dst_conn.close()

            raw_bytes, compressed_bytes = compress_file(staging_db, compressed_tmp, compression)
            blob = self._get_blob()
            logger.info(
                "Uploading SQLite snapshot (%d raw -> %d compressed bytes) to %s",
                raw_bytes,
                compressed_bytes,
                self.gcs_uri,
            )
            blob.upload_from_filename(str(compressed_tmp))

            return SnapshotStatus(
                action="uploaded",
                storage_mode=self.settings.storage_mode,
                db_path=db_path,
                gcs_uri=self.gcs_uri,
                raw_bytes=raw_bytes,
                compressed_bytes=compressed_bytes,
            )
        finally:
            for tmp_path in (staging_db, compressed_tmp):
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()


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
