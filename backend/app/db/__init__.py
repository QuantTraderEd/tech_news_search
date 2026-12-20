"""Database schema, SQLite WAL connection management, and Cloud Run GCS snapshot helpers."""

from .snapshot import SnapshotStatus, SnapshotManager, SnapshotConflictError, bootstrap_database
from .connection import (
    SCHEMA_PATH,
    init_db,
    merge_fts,
    db_session,
    optimize_fts,
    get_connection,
    checkpoint_truncate,
    maintain_fts_for_sync,
)

__all__ = [
    "SCHEMA_PATH",
    "SnapshotConflictError",
    "SnapshotManager",
    "SnapshotStatus",
    "bootstrap_database",
    "checkpoint_truncate",
    "db_session",
    "get_connection",
    "init_db",
    "maintain_fts_for_sync",
    "merge_fts",
    "optimize_fts",
]
