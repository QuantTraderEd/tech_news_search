-- Unified SQLite schema for News, X(Twitter), and Telegram search + hybrid RAG.

-- 1. Master table storing normalized items from all 3 sources.
CREATE TABLE IF NOT EXISTS contents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_url TEXT NOT NULL UNIQUE,
    url TEXT NOT NULL,
    external_id TEXT,
    source_type TEXT NOT NULL CHECK (source_type IN ('news', 'twitter', 'telegram')),
    source TEXT NOT NULL,
    source_label TEXT NOT NULL,
    source_group TEXT NOT NULL DEFAULT '',
    categories TEXT NOT NULL DEFAULT '[]',
    author TEXT NOT NULL DEFAULT '',
    published_date TEXT NOT NULL,
    published_at TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT,
    clean_content TEXT NOT NULL,
    original_text TEXT NOT NULL DEFAULT '',
    image_urls TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}',
    collected_ymd TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_contents_type_source_date
    ON contents (source_type, source, published_date DESC);

CREATE INDEX IF NOT EXISTS idx_contents_date
    ON contents (published_date DESC, published_at DESC);

CREATE INDEX IF NOT EXISTS idx_contents_collected_ymd
    ON contents (collected_ymd);

-- 2A. Trigram FTS5 index for 3+ character Korean agglutinative & English substring search.
CREATE VIRTUAL TABLE IF NOT EXISTS contents_fts USING fts5(
    title,
    summary,
    clean_content,
    original_text,
    content='contents',
    content_rowid='id',
    tokenize='trigram'
);

-- 2B. Unicode61 FTS5 index for fast, false-positive-free 1-2 character word/prefix search ("AI", "SK", "삼성").
CREATE VIRTUAL TABLE IF NOT EXISTS contents_fts_word USING fts5(
    title,
    summary,
    clean_content,
    original_text,
    content='contents',
    content_rowid='id',
    tokenize='unicode61'
);

-- Triggers keeping both FTS5 indexes synchronized with contents.
CREATE TRIGGER IF NOT EXISTS trg_contents_ai AFTER INSERT ON contents BEGIN
    INSERT INTO contents_fts(rowid, title, summary, clean_content, original_text)
    VALUES (new.id, new.title, new.summary, new.clean_content, new.original_text);

    INSERT INTO contents_fts_word(rowid, title, summary, clean_content, original_text)
    VALUES (new.id, new.title, new.summary, new.clean_content, new.original_text);
END;

CREATE TRIGGER IF NOT EXISTS trg_contents_ad AFTER DELETE ON contents BEGIN
    INSERT INTO contents_fts(contents_fts, rowid, title, summary, clean_content, original_text)
    VALUES ('delete', old.id, old.title, old.summary, old.clean_content, old.original_text);

    INSERT INTO contents_fts_word(contents_fts_word, rowid, title, summary, clean_content, original_text)
    VALUES ('delete', old.id, old.title, old.summary, old.clean_content, old.original_text);
END;

-- Re-index only when an FTS-indexed column (or the rowid link) actually changes. Display-only updates
-- (source_label, metadata, categories, updated_at) and same-value upsert rewrites skip both FTS5 indexes.
-- IS NOT is NULL-safe, so summary NULL -> text and text -> NULL are both detected.
-- Existing databases with an older trg_contents_au are upgraded in place by init_db().
CREATE TRIGGER IF NOT EXISTS trg_contents_au
AFTER UPDATE OF id, title, summary, clean_content, original_text ON contents
WHEN OLD.id IS NOT NEW.id
    OR OLD.title IS NOT NEW.title
    OR OLD.summary IS NOT NEW.summary
    OR OLD.clean_content IS NOT NEW.clean_content
    OR OLD.original_text IS NOT NEW.original_text
BEGIN
    INSERT INTO contents_fts(contents_fts, rowid, title, summary, clean_content, original_text)
    VALUES ('delete', old.id, old.title, old.summary, old.clean_content, old.original_text);
    INSERT INTO contents_fts(rowid, title, summary, clean_content, original_text)
    VALUES (new.id, new.title, new.summary, new.clean_content, new.original_text);

    INSERT INTO contents_fts_word(contents_fts_word, rowid, title, summary, clean_content, original_text)
    VALUES ('delete', old.id, old.title, old.summary, old.clean_content, old.original_text);
    INSERT INTO contents_fts_word(rowid, title, summary, clean_content, original_text)
    VALUES (new.id, new.title, new.summary, new.clean_content, new.original_text);
END;

-- 3. Embedded 768-dim float16 semantic vectors for hybrid RAG (Method A).
CREATE TABLE IF NOT EXISTS content_embeddings (
    content_id INTEGER PRIMARY KEY REFERENCES contents(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dimensions INTEGER NOT NULL DEFAULT 768,
    content_hash TEXT NOT NULL,
    embedding BLOB NOT NULL,
    embedded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_embeddings_model
    ON content_embeddings (model);

-- 3B. Chunk embeddings of long documents (I1-1 phase 2): the part of clean_content after the 1,500 chars the
-- document embedding sees, split at line boundaries. Only offsets are stored (no duplicated text); chunk_hash
-- (chunker version + title + clean_content) detects stale rows. Rows exist only after an explicit embedding run.
CREATE TABLE IF NOT EXISTS content_chunks (
    content_id INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    chunk_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    dimensions INTEGER NOT NULL DEFAULT 768,
    embedding BLOB NOT NULL,
    embedded_at TEXT NOT NULL,
    PRIMARY KEY (content_id, chunk_index)
);

-- Chunk offsets are only valid for the clean_content they were cut from: drop them as soon as the body changes
-- (same-value upsert rewrites are skipped by the WHEN guard, so unchanged documents cost no write).
CREATE TRIGGER IF NOT EXISTS trg_contents_chunks_au
AFTER UPDATE OF clean_content ON contents
WHEN OLD.clean_content IS NOT NEW.clean_content
BEGIN
    DELETE FROM content_chunks WHERE content_id = NEW.id;
END;

-- 4. Per-file fingerprint tracking for incremental sync (catches late manual Telegram uploads into past folders).
CREATE TABLE IF NOT EXISTS synced_files (
    file_key TEXT PRIMARY KEY,
    source_type TEXT NOT NULL CHECK (source_type IN ('news', 'twitter', 'telegram')),
    base_ymd TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    record_count INTEGER NOT NULL DEFAULT 0,
    synced_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_synced_files_ymd_type
    ON synced_files (base_ymd, source_type);

-- 5. High-level sync run history for health/status reporting.
CREATE TABLE IF NOT EXISTS sync_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sync_source TEXT NOT NULL CHECK (sync_source IN ('local', 'gcs')),
    date_range TEXT NOT NULL DEFAULT '',
    content_scope TEXT NOT NULL DEFAULT 'all',
    scanned_files INTEGER NOT NULL DEFAULT 0,
    processed_files INTEGER NOT NULL DEFAULT 0,
    upserted_count INTEGER NOT NULL DEFAULT 0,
    embedded_count INTEGER NOT NULL DEFAULT 0,
    synced_at TEXT NOT NULL
);

-- 6. I5-6 retention roll state (one row). No row = no floor: sync filters nothing (42b4a9a behaviour).
-- floor_date is the first day of a month; the roll only ever raises it (MAX of stored and new value).
CREATE TABLE IF NOT EXISTS retention_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    floor_date TEXT NOT NULL CHECK (floor_date GLOB '[0-9][0-9][0-9][0-9]-[01][0-9]-01'),
    retention_months INTEGER NOT NULL CHECK (retention_months BETWEEN 1 AND 1200),
    updated_at TEXT NOT NULL,
    last_roll_id TEXT,
    last_roll_at TEXT,
    last_roll_summary TEXT NOT NULL DEFAULT '{}'
);

-- 7. I5-6 archive objects seen by the roll (a record / cache: the truth is the GCS object and its metadata).
CREATE TABLE IF NOT EXISTS archive_manifest (
    object_name TEXT PRIMARY KEY,
    month TEXT NOT NULL CHECK (month GLOB '[0-9][0-9][0-9][0-9]-[01][0-9]'),
    source_generation INTEGER NOT NULL,
    object_generation INTEGER,
    selection TEXT NOT NULL CHECK (selection IN ('month', 'subset')),
    contents_count INTEGER NOT NULL,
    embeddings_count INTEGER NOT NULL,
    chunks_count INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    size_bytes INTEGER,
    origin TEXT NOT NULL CHECK (origin IN ('roll_upload', 'roll_verified', 'listed')),
    verified_at TEXT,
    deleted_count INTEGER NOT NULL DEFAULT 0,
    deleted_at TEXT,
    roll_id TEXT,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_archive_manifest_month
    ON archive_manifest (month);

-- 8. I5-6 marks of a local DB that must never become the production snapshot (upload_snapshot refuses it).
-- Written by `retention_cli roll` and `archive_cli restore`; the production DB never gets a row.
CREATE TABLE IF NOT EXISTS local_db_marks (
    kind TEXT PRIMARY KEY CHECK (kind IN ('retention_local_roll', 'archive_restore')),
    created_at TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);
