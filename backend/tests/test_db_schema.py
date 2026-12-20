"""Unit tests for backend configuration, SQLite schema, dual FTS5 triggers, and WAL tuning."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from app.config import (
    TELEGRAM_CHANNEL_META,
    DEFAULT_SYNC_FTS_MERGE_PAGES,
    DEFAULT_SYNC_FTS_MAINTENANCE_MODE,
    get_settings,
    resolve_news_source,
    resolve_twitter_source,
    resolve_telegram_source,
    _parse_sync_fts_merge_pages,
)
from app.db.connection import (
    init_db,
    merge_fts,
    db_session,
    optimize_fts,
    get_connection,
    checkpoint_truncate,
    maintain_fts_for_sync,
)


def _insert_sample_content(
    conn: sqlite3.Connection,
    *,
    canonical_url: str,
    source_type: str,
    source: str,
    source_label: str,
    title: str,
    clean_content: str,
    original_text: str = "",
    summary: str | None = None,
    published_date: str = "2026-12-03",
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO contents (
            canonical_url, url, external_id, source_type, source, source_label,
            source_group, categories, author, published_date, published_at,
            title, summary, clean_content, original_text, image_urls, metadata,
            collected_ymd, created_at, updated_at
        ) VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?
        )
        """,
        (
            canonical_url,
            canonical_url,
            "1001",
            source_type,
            source,
            source_label,
            "media" if source_type == "news" else "1st",
            json.dumps(["반도체"], ensure_ascii=False) if source_type == "news" else "[]",
            "홍길동" if source_type == "news" else f"@{source}",
            published_date,
            f"{published_date}T00:00:00Z",
            title,
            summary,
            clean_content,
            original_text,
            "[]",
            "{}",
            "20261203",
            "2026-12-04T00:00:00Z",
            "2026-12-04T00:00:00Z",
        ),
    )
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def test_settings_defaults_and_mode_switching(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("STORAGE_MODE", "DB_PATH", "API_PORT", "PORT"):
        monkeypatch.delenv(key, raising=False)

    local_cfg = get_settings()
    assert local_cfg.storage_mode == "local"
    assert local_cfg.api_port == 8080
    assert local_cfg.db_path.name == "news_search.db"
    assert not local_cfg.is_cloud_run_snapshot_mode

    monkeypatch.setenv("STORAGE_MODE", "cloud_run_snapshot")
    monkeypatch.setenv("PORT", "9090")
    cloud_cfg = get_settings()
    assert cloud_cfg.is_cloud_run_snapshot_mode
    assert cloud_cfg.db_path == Path("/tmp/news_search.db")
    assert cloud_cfg.api_port == 9090

    monkeypatch.setenv("API_PORT", "8081")
    assert get_settings().api_port == 8081

    monkeypatch.setenv("STORAGE_MODE", "invalid_mode")
    with pytest.raises(ValueError, match="Unsupported STORAGE_MODE"):
        get_settings()


def test_source_resolution_helpers() -> None:
    assert resolve_news_source("ZDNET") == ("zdnet", "ZDNet Korea")
    assert resolve_news_source("thelec") == ("thelec", "디일렉")
    assert resolve_news_source("etnews") == ("etnews", "전자신문")

    assert resolve_twitter_source("Omercheema") == ("omercheema", "@OmerCheema", "OmerCheema", "1st")
    assert resolve_twitter_source("@SemiAnalysis_") == (
        "semianalysis_",
        "@SemiAnalysis_",
        "SemiAnalysis_",
        "1st",
    )
    assert resolve_twitter_source("pequityresearch") == (
        "pequityresearch",
        "@pequityresearch",
        "pequityresearch",
        "2nd",
    )
    assert resolve_twitter_source("NewAnalyst") == ("newanalyst", "@NewAnalyst", "NewAnalyst", "extra")

    assert resolve_telegram_source("samsung_global_ai_sw") == (
        "samsung_global_ai_sw",
        "Samsung Global AI/SW (@Samsung_Global_AI_SW)",
        "Samsung_Global_AI_SW",
    )
    assert resolve_telegram_source("@bumgore") == (
        "bumgore",
        "시장이야기 by 제이슨 (@bumgore)",
        "bumgore",
    )
    assert resolve_telegram_source("fresh_channel") == ("fresh_channel", "@fresh_channel", "fresh_channel")
    assert resolve_telegram_source("Badonions") == ("badonions", "나쁜양파 (@Badonions)", "Badonions")
    assert resolve_telegram_source("@valjuman") == ("valjuman", "지엘리서치 (@valjuman)", "valjuman")
    assert resolve_telegram_source("ahnttena") == ("ahnttena", "안테나 (@ahnttena)", "ahnttena")
    assert resolve_telegram_source("@AhnTtena") == ("ahnttena", "안테나 (@ahnttena)", "ahnttena")
    # Mixed-case handle: lowercase key/source, the real handle in the label and t.me links.
    meritz = ("meritz_tech", "메리츠 Tech (@merITz_tech)", "merITz_tech")
    assert resolve_telegram_source("merITz_tech") == meritz
    assert resolve_telegram_source("meritz_tech") == meritz
    assert resolve_telegram_source("@merITz_tech") == meritz


def test_telegram_channel_meta_keys_match_lowercase_handles() -> None:
    for key, (canonical, label) in TELEGRAM_CHANNEL_META.items():
        assert key == canonical.lower()
        assert label.endswith(f"(@{canonical})")


def test_init_db_creates_schema_wal_triggers_and_is_idempotent(tmp_path: Path) -> None:
    db_file = tmp_path / "test_search.db"
    init_db(db_file)
    # Calling init_db twice must be idempotent.
    init_db(db_file)

    with db_session(db_file) as conn:
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]

        assert str(journal_mode).lower() == "wal"
        assert foreign_keys == 1
        assert busy_timeout == 5000
        # I2-2: new DBs get SQLITE_PAGE_SIZE (default 16 KiB) at creation, before WAL is enabled.
        assert conn.execute("PRAGMA page_size").fetchone()[0] == get_settings().sqlite_page_size

        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {
            "contents",
            "contents_fts",
            "contents_fts_word",
            "content_embeddings",
            "synced_files",
            "sync_history",
        }.issubset(tables)

        triggers = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
        }
        assert {"trg_contents_ai", "trg_contents_ad", "trg_contents_au"}.issubset(triggers)


def test_dual_fts5_triggers_integrity_and_short_token_precision(tmp_path: Path) -> None:
    db_file = tmp_path / "fts_test.db"
    init_db(db_file)

    with db_session(db_file, commit=True) as conn:
        news_id = _insert_sample_content(
            conn,
            canonical_url="https://zdnet.co.kr/view/?no=1",
            source_type="news",
            source="zdnet",
            source_label="ZDNet Korea",
            title="삼성전자 차세대 HBM4 양산 가속",
            summary=None,
            clean_content="엔비디아와 협력하여 AI 가속기용 메모리를 공급합니다.",
        )
        tweet_id = _insert_sample_content(
            conn,
            canonical_url="https://x.com/semianalysis_/status/101",
            source_type="twitter",
            source="semianalysis_",
            source_label="@SemiAnalysis_",
            title="Trainium3 프로파일링 분석",
            summary="* 아마존 Trainium3 성능 분석",
            clean_content="아마존 트레이니엄3 칩 분석입니다.",
            original_text="They said detail about Trainium3 DMA engines without mentioning artificial intelligence.",
        )
        tele_id = _insert_sample_content(
            conn,
            canonical_url="https://t.me/bumgore/55036",
            source_type="telegram",
            source="bumgore",
            source_label="시장이야기 by 제이슨 (@bumgore)",
            title="메모리 마켓 업데이트",
            summary=None,
            clean_content="마이크론 4QFY26 리드스루: DRAM 수급은 CY28까지 타이트합니다.",
        )

        # Trigram FTS5 matches Korean agglutinative substrings & English technical terms.
        tri_nvidia = [
            r["rowid"]
            for r in conn.execute("SELECT rowid FROM contents_fts WHERE contents_fts MATCH '\"엔비디아\"'").fetchall()
        ]
        assert tri_nvidia == [news_id]

        tri_trainium = [
            r["rowid"]
            for r in conn.execute("SELECT rowid FROM contents_fts WHERE contents_fts MATCH '\"Trainium3\"'").fetchall()
        ]
        assert tri_trainium == [tweet_id]

        # Unicode61 FTS5 matches 2-char "AI" and "삼성" accurately without matching "said"/"detail".
        word_ai = [
            r["rowid"]
            for r in conn.execute("SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH '\"AI\"*'").fetchall()
        ]
        assert word_ai == [news_id]

        word_samsung = [
            r["rowid"]
            for r in conn.execute("SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH '\"삼성\"*'").fetchall()
        ]
        assert word_samsung == [news_id]

        # Update summary from NULL -> text and modify clean_content, then verify both FTS indexes reflect the change.
        conn.execute(
            "UPDATE contents SET summary = ?, clean_content = ? WHERE id = ?",
            ("업데이트된 SK하이닉스 요약", "DRAM 계약가격 상승 전망", tele_id),
        )
        word_sk = [
            r["rowid"]
            for r in conn.execute("SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH '\"SK\"*'").fetchall()
        ]
        assert word_sk == [tele_id]

        # Verify embedding cascade delete and FTS5 delete trigger.
        conn.execute(
            """
            INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)
            VALUES (?, 'gemini-embedding-001', 768, 'abc', ?, '2026-12-04T00:00:00Z')
            """,
            (tweet_id, b"\x00" * 16),
        )
        conn.execute("DELETE FROM contents WHERE id = ?", (tweet_id,))

        assert conn.execute("SELECT COUNT(*) FROM content_embeddings WHERE content_id = ?", (tweet_id,)).fetchone()[0] == 0
        assert (
            conn.execute("SELECT COUNT(*) FROM contents_fts WHERE contents_fts MATCH '\"Trainium3\"'").fetchone()[0]
            == 0
        )

        # Built-in FTS5 integrity checks and maintenance helpers must succeed cleanly.
        conn.execute("INSERT INTO contents_fts(contents_fts) VALUES ('integrity-check')")
        conn.execute("INSERT INTO contents_fts_word(contents_fts_word) VALUES ('integrity-check')")
        optimize_fts(conn)
        checkpoint_truncate(conn)


def test_source_type_constraint_and_synced_files(tmp_path: Path) -> None:
    db_file = tmp_path / "constraints.db"
    init_db(db_file)

    with db_session(db_file, commit=True) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            _insert_sample_content(
                conn,
                canonical_url="https://example.com/bad",
                source_type="rss",
                source="blog",
                source_label="Blog",
                title="Invalid",
                clean_content="Should fail check constraint",
            )

        conn.execute(
            """
            INSERT INTO synced_files (file_key, source_type, base_ymd, fingerprint, record_count, synced_at)
            VALUES (?, 'telegram', '20261020', 'md5:abc123', 42, '2026-12-04T00:00:00Z')
            """,
            ("gcs:news_data/20261020/telegram_bumgore_20261020.json",),
        )
        row = conn.execute(
            "SELECT source_type, fingerprint, record_count FROM synced_files WHERE base_ymd = '20261020'"
        ).fetchone()
        assert row["source_type"] == "telegram"
        assert row["fingerprint"] == "md5:abc123"
        assert row["record_count"] == 42


# ---------------------------------------------------------------------------------------------
# I2-4: trg_contents_au fires only for FTS-indexed columns (doc/plans/DEV_PLAN_I2_4_FTS_TRIGGER_EMBEDDING_HASH_20261208.md)
# ---------------------------------------------------------------------------------------------

_LEGACY_AU_TRIGGER = """
CREATE TRIGGER trg_contents_au AFTER UPDATE ON contents BEGIN
    INSERT INTO contents_fts(contents_fts, rowid, title, summary, clean_content, original_text)
    VALUES ('delete', old.id, old.title, old.summary, old.clean_content, old.original_text);
    INSERT INTO contents_fts(rowid, title, summary, clean_content, original_text)
    VALUES (new.id, new.title, new.summary, new.clean_content, new.original_text);

    INSERT INTO contents_fts_word(contents_fts_word, rowid, title, summary, clean_content, original_text)
    VALUES ('delete', old.id, old.title, old.summary, old.clean_content, old.original_text);
    INSERT INTO contents_fts_word(rowid, title, summary, clean_content, original_text)
    VALUES (new.id, new.title, new.summary, new.clean_content, new.original_text);
END
"""


def _fts_fingerprint(conn: sqlite3.Connection) -> tuple:
    """Commit, then snapshot both FTS5 shadow b-tree tables; any FTS write (even delete+reinsert) changes it.

    FTS5 buffers pending terms in memory until the transaction commits, so the commit is required
    for trigger-driven writes to become visible in the *_data tables.
    """
    if conn.in_transaction:
        conn.commit()
    return tuple(
        tuple((r[0], bytes(r[1])) for r in conn.execute(f"SELECT id, block FROM {table} ORDER BY id").fetchall())
        for table in ("contents_fts_data", "contents_fts_word_data")
    )


def _fts_ids(conn: sqlite3.Connection, table: str, query: str) -> list[int]:
    return [int(r[0]) for r in conn.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH ?", (query,)).fetchall()]


def _assert_fts_integrity(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO contents_fts(contents_fts) VALUES ('integrity-check')")
    conn.execute("INSERT INTO contents_fts_word(contents_fts_word) VALUES ('integrity-check')")


def _au_trigger_sql(conn: sqlite3.Connection) -> str:
    return conn.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='trg_contents_au'").fetchone()[0]


def _seed_telegram_doc(conn: sqlite3.Connection) -> int:
    return _insert_sample_content(
        conn,
        canonical_url="https://t.me/valjuman/101",
        source_type="telegram",
        source="valjuman",
        source_label="@valjuman",
        title="HBM4 공급망 점검",
        summary=None,
        clean_content="엔비디아 루빈 플랫폼향 HBM4 12단 퀄 진행 상황입니다.",
        original_text="Rubin HBM4 qualification update",
    )


def test_au_trigger_skips_fts_for_non_indexed_column_updates(tmp_path: Path) -> None:
    db_file = tmp_path / "au_skip.db"
    init_db(db_file)

    with db_session(db_file, commit=True) as conn:
        doc_id = _seed_telegram_doc(conn)
        conn.commit()
        assert _fts_ids(conn, "contents_fts", '"엔비디아"') == [doc_id]
        assert _fts_ids(conn, "contents_fts_word", '"HBM4"') == [doc_id]

        updates = [
            ("UPDATE contents SET source_label = ? WHERE id = ?", ("지엘리서치 (@valjuman)", doc_id)),
            ("UPDATE contents SET metadata = ? WHERE id = ?", (json.dumps({"views": 9999, "forwards": 12}), doc_id)),
            ("UPDATE contents SET updated_at = ? WHERE id = ?", ("2026-12-08T00:00:00Z", doc_id)),
            ("UPDATE contents SET categories = ? WHERE id = ?", (json.dumps(["메모리"], ensure_ascii=False), doc_id)),
            # refresh_source_labels() shape: label + updated_at together.
            (
                "UPDATE contents SET source_label = ?, updated_at = ? WHERE id = ?",
                ("지엘리서치 리서치 (@valjuman)", "2026-12-08T01:00:00Z", doc_id),
            ),
            # Upsert re-processing shape: indexed columns rewritten with identical values (WHEN guard).
            (
                """
                UPDATE contents
                SET title = title, summary = summary, clean_content = clean_content,
                    original_text = original_text, metadata = ?, updated_at = ?
                WHERE id = ?
                """,
                (json.dumps({"views": 10001}), "2026-12-08T02:00:00Z", doc_id),
            ),
        ]
        for sql, params in updates:
            before_fts = _fts_fingerprint(conn)
            before_changes = conn.total_changes
            conn.execute(sql, params)
            # Exactly one row changed (the contents row itself) -> zero trigger-driven FTS5 writes.
            assert conn.total_changes - before_changes == 1, sql
            assert _fts_fingerprint(conn) == before_fts, sql  # commits, then compares shadow tables

        row = conn.execute("SELECT source_label, metadata, categories FROM contents WHERE id = ?", (doc_id,)).fetchone()
        assert row["source_label"] == "지엘리서치 리서치 (@valjuman)"
        assert json.loads(row["metadata"]) == {"views": 10001}
        assert json.loads(row["categories"]) == ["메모리"]

        # Existing search results stay intact and indexes remain consistent.
        assert _fts_ids(conn, "contents_fts", '"엔비디아"') == [doc_id]
        assert _fts_ids(conn, "contents_fts", '"qualification"') == [doc_id]
        assert _fts_ids(conn, "contents_fts_word", '"HBM4"') == [doc_id]
        _assert_fts_integrity(conn)

        # Sanity check of the measurement itself: an indexed-column change does produce FTS writes.
        before_fts = _fts_fingerprint(conn)
        before_changes = conn.total_changes
        conn.execute("UPDATE contents SET title = ? WHERE id = ?", ("HBM4 공급망 재점검", doc_id))
        assert conn.total_changes - before_changes > 1
        assert _fts_fingerprint(conn) != before_fts


def test_au_trigger_reindexes_each_indexed_column_including_null_transitions(tmp_path: Path) -> None:
    db_file = tmp_path / "au_fire.db"
    init_db(db_file)

    with db_session(db_file, commit=True) as conn:
        doc_id = _seed_telegram_doc(conn)

        def both(query: str) -> tuple[list[int], list[int]]:
            return _fts_ids(conn, "contents_fts", query), _fts_ids(conn, "contents_fts_word", query)

        # title
        conn.execute("UPDATE contents SET title = ? WHERE id = ?", ("마이크론 실적 프리뷰", doc_id))
        assert both('"마이크론"') == ([doc_id], [doc_id])
        assert both('"공급망"') == ([], [])
        _assert_fts_integrity(conn)

        # summary NULL -> text
        conn.execute("UPDATE contents SET summary = ? WHERE id = ?", ("SK하이닉스 점유율 확대 요약", doc_id))
        assert both('"점유율"') == ([doc_id], [doc_id])
        _assert_fts_integrity(conn)

        # summary text -> text
        conn.execute("UPDATE contents SET summary = ? WHERE id = ?", ("삼성전자 파운드리 수율 요약", doc_id))
        assert both('"파운드리"') == ([doc_id], [doc_id])
        assert both('"점유율"') == ([], [])
        _assert_fts_integrity(conn)

        # summary text -> NULL
        conn.execute("UPDATE contents SET summary = NULL WHERE id = ?", (doc_id,))
        assert both('"파운드리"') == ([], [])
        _assert_fts_integrity(conn)

        # clean_content
        conn.execute("UPDATE contents SET clean_content = ? WHERE id = ?", ("TSMC CoWoS 증설 계획입니다.", doc_id))
        assert both('"CoWoS"') == ([doc_id], [doc_id])
        assert both('"엔비디아"') == ([], [])
        _assert_fts_integrity(conn)

        # original_text
        conn.execute("UPDATE contents SET original_text = ? WHERE id = ?", ("Broadcom Tomahawk roadmap", doc_id))
        assert both('"Tomahawk"') == ([doc_id], [doc_id])
        assert both('"qualification"') == ([], [])
        _assert_fts_integrity(conn)

        # Display-only update after indexed edits keeps the index consistent ('delete' uses indexed values).
        conn.execute("UPDATE contents SET source_label = ? WHERE id = ?", ("지엘리서치 (@valjuman)", doc_id))
        conn.execute("UPDATE contents SET title = ? WHERE id = ?", ("파운드리 2나노 수주", doc_id))
        assert both('"2나노"') == ([doc_id], [doc_id])
        assert both('"마이크론"') == ([], [])
        _assert_fts_integrity(conn)

        # rowid relink keeps external-content FTS5 consistent.
        conn.execute("UPDATE contents SET id = ? WHERE id = ?", (doc_id + 100, doc_id))
        assert both('"Tomahawk"') == ([doc_id + 100], [doc_id + 100])
        _assert_fts_integrity(conn)


def test_init_db_upgrades_legacy_au_trigger_and_is_mtime_idempotent(tmp_path: Path) -> None:
    import os

    db_file = tmp_path / "legacy.db"
    init_db(db_file)

    # Recreate a pre-I2-4 database: legacy column-agnostic trigger + existing indexed rows.
    with db_session(db_file, commit=True) as conn:
        conn.execute("DROP TRIGGER trg_contents_au")
        conn.execute(_LEGACY_AU_TRIGGER)
        doc_id = _seed_telegram_doc(conn)
    with db_session(db_file) as conn:
        legacy_sql = _au_trigger_sql(conn)
        assert "UPDATE OF" not in legacy_sql
        before_changes = conn.total_changes
        conn.execute("UPDATE contents SET source_label = ? WHERE id = ?", ("x", doc_id))
        # Legacy trigger rewrites both FTS5 indexes on a label-only update (trigger-driven FTS writes).
        assert conn.total_changes - before_changes > 1
        conn.rollback()

    init_db(db_file)

    with db_session(db_file, commit=True) as conn:
        upgraded_sql = _au_trigger_sql(conn)
        assert "AFTER UPDATE OF id, title, summary, clean_content, original_text ON contents" in upgraded_sql
        assert "OLD.summary IS NOT NEW.summary" in upgraded_sql
        triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()}
        assert triggers == {"trg_contents_ai", "trg_contents_ad", "trg_contents_au", "trg_contents_chunks_au"}

        before_fts = _fts_fingerprint(conn)
        before_changes = conn.total_changes
        conn.execute("UPDATE contents SET source_label = ? WHERE id = ?", ("지엘리서치 (@valjuman)", doc_id))
        assert conn.total_changes - before_changes == 1
        assert _fts_fingerprint(conn) == before_fts
        conn.execute("UPDATE contents SET clean_content = ? WHERE id = ?", ("마이크론 HBM3E 증산", doc_id))
        assert _fts_ids(conn, "contents_fts", '"마이크론"') == [doc_id]
        assert _fts_ids(conn, "contents_fts_word", '"HBM3E"') == [doc_id]
        _assert_fts_integrity(conn)

    # Subsequent init_db() calls on an up-to-date DB must not write anything (I2-3 /stats cache key).
    init_db(db_file)
    wal_file = Path(f"{db_file}-wal")

    def file_state() -> tuple:
        st = os.stat(db_file)
        wal = os.stat(wal_file) if wal_file.exists() else None
        return (st.st_size, st.st_mtime_ns, None if wal is None else (wal.st_size, wal.st_mtime_ns))

    before_state = file_state()
    with db_session(db_file) as conn:
        before_version = _au_trigger_sql(conn)
    init_db(db_file)
    init_db(db_file)
    assert file_state() == before_state
    with db_session(db_file) as conn:
        assert _au_trigger_sql(conn) == before_version


def test_trigger_ddl_normalization_matches_sqlite_master(tmp_path: Path) -> None:
    from app.db.connection import (
        SCHEMA_PATH,
        _reconcile_triggers,
        _schema_trigger_ddl,
        _normalize_trigger_sql,
    )

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    expected = _schema_trigger_ddl(schema_sql)
    assert set(expected) == {"trg_contents_ai", "trg_contents_ad", "trg_contents_au", "trg_contents_chunks_au"}

    db_file = tmp_path / "norm.db"
    init_db(db_file)
    with db_session(db_file) as conn:
        for name, ddl in expected.items():
            stored = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (name,)).fetchone()[0]
            assert _normalize_trigger_sql(stored) == _normalize_trigger_sql(ddl)
        # Fresh DB: nothing to reconcile.
        assert _reconcile_triggers(conn, schema_sql) == []


# ---------------------------------------------------------------------------------------------
# I5-5 F1: read-only connections quote the path in their file: URI
# ---------------------------------------------------------------------------------------------

# (folder name, sibling that an unquoted "file:<path>?mode=ro" would open instead, relative to tmp_path)
_SPECIAL_DIRS = [
    ("p%20q", "p q/src.db"),
    ("a#old", "a"),
    ("a?b", "a"),
    ("with space", None),
    ("한글 폴더", None),
    ("x%41#y?z 가", "xA"),
]


def _make_value_db(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.execute("INSERT INTO t VALUES (?)", (value,))
        conn.commit()
    finally:
        conn.close()


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.mark.parametrize(("folder", "decoy"), _SPECIAL_DIRS, ids=[d for d, _ in _SPECIAL_DIRS])
def test_read_only_connection_opens_the_exact_path(tmp_path: Path, folder: str, decoy: str | None) -> None:
    real = tmp_path / folder / "src.db"
    _make_value_db(real, "real")
    if decoy is not None:
        _make_value_db(tmp_path / decoy, "decoy")
    for target in (real, str(real)):
        conn = get_connection(target, read_only=True)
        try:
            assert conn.execute("SELECT v FROM t").fetchone()[0] == "real"
            assert Path(conn.execute("PRAGMA database_list").fetchone()[2]) == real.resolve()
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                conn.execute("INSERT INTO t VALUES ('write')")
        finally:
            conn.close()
    with db_session(real, read_only=True) as conn:
        assert conn.execute("SELECT v FROM t").fetchone()[0] == "real"


@pytest.mark.parametrize(("folder", "decoy"), _SPECIAL_DIRS, ids=[d for d, _ in _SPECIAL_DIRS])
def test_read_only_connection_to_a_missing_file_creates_nothing(
    tmp_path: Path, folder: str, decoy: str | None
) -> None:
    (tmp_path / folder).mkdir()
    before = _tree(tmp_path)
    with pytest.raises(sqlite3.OperationalError):
        conn = get_connection(tmp_path / folder / "missing.db", read_only=True)
        try:
            conn.execute("SELECT 1 FROM sqlite_master").fetchall()
        finally:
            conn.close()
    assert _tree(tmp_path) == before


def test_read_only_connection_accepts_a_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_value_db(tmp_path / "rel dir#1" / "src.db", "real")
    monkeypatch.chdir(tmp_path)
    for target in ("rel dir#1/src.db", Path("rel dir#1/src.db")):
        conn = get_connection(target, read_only=True)
        try:
            assert conn.execute("SELECT v FROM t").fetchone()[0] == "real"
        finally:
            conn.close()


# ---------------------------------------------------------------------------------------------
# I5-4 follow-up: bounded incremental FTS5 merge and post-sync maintenance configuration
# ---------------------------------------------------------------------------------------------


def test_sync_fts_maintenance_settings_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("SYNC_FTS_MAINTENANCE_MODE", "SYNC_FTS_MERGE_PAGES"):
        monkeypatch.delenv(key, raising=False)

    defaults = get_settings()
    assert defaults.sync_fts_maintenance_mode == DEFAULT_SYNC_FTS_MAINTENANCE_MODE == "merge"
    assert defaults.sync_fts_merge_pages == DEFAULT_SYNC_FTS_MERGE_PAGES == 256

    # Empty / whitespace values fall back to defaults.
    monkeypatch.setenv("SYNC_FTS_MAINTENANCE_MODE", "   ")
    monkeypatch.setenv("SYNC_FTS_MERGE_PAGES", "")
    empty_cfg = get_settings()
    assert empty_cfg.sync_fts_maintenance_mode == "merge"
    assert empty_cfg.sync_fts_merge_pages == 256

    # Case-insensitive modes and inclusive page boundaries (1 and 10000).
    for raw_mode, expected_mode in (("MERGE", "merge"), (" Optimize ", "optimize"), ("NONE", "none")):
        monkeypatch.setenv("SYNC_FTS_MAINTENANCE_MODE", raw_mode)
        assert get_settings().sync_fts_maintenance_mode == expected_mode
    monkeypatch.setenv("SYNC_FTS_MAINTENANCE_MODE", "merge")

    for raw_pages, expected_pages in (("1", 1), (" 256 ", 256), ("10000", 10000)):
        monkeypatch.setenv("SYNC_FTS_MERGE_PAGES", raw_pages)
        assert get_settings().sync_fts_merge_pages == expected_pages
    monkeypatch.delenv("SYNC_FTS_MERGE_PAGES", raising=False)

    # Unsupported modes are rejected.
    for bad_mode in ("auto", "full", "incremental"):
        monkeypatch.setenv("SYNC_FTS_MAINTENANCE_MODE", bad_mode)
        with pytest.raises(ValueError, match="Unsupported SYNC_FTS_MAINTENANCE_MODE"):
            get_settings()
    monkeypatch.delenv("SYNC_FTS_MAINTENANCE_MODE", raising=False)

    # Non-positive, out-of-range, and non-integer page counts are rejected.
    for bad_pages in ("0", "-1", "-10", "10001", "abc", "12.5", "true"):
        monkeypatch.setenv("SYNC_FTS_MERGE_PAGES", bad_pages)
        with pytest.raises(ValueError, match="Unsupported SYNC_FTS_MERGE_PAGES"):
            get_settings()

    # Direct parser rejects bool even though bool subclasses int in Python.
    for bad_bool in (True, False):
        with pytest.raises(ValueError, match="Unsupported SYNC_FTS_MERGE_PAGES"):
            _parse_sync_fts_merge_pages(bad_bool)


def test_merge_fts_empty_single_and_multi_commit_integrity_and_search(tmp_path: Path) -> None:
    db_file = tmp_path / "merge_fts.db"
    init_db(db_file)

    with db_session(db_file, commit=False) as conn:
        # Empty table: no-op without error.
        with conn:
            merge_fts(conn, pages=256)
        _assert_fts_integrity(conn)

        # Single row commit + merge_fts.
        with conn:
            first_id = _insert_sample_content(
                conn,
                canonical_url="https://example.com/single",
                source_type="news",
                source="zdnet",
                source_label="ZDNet Korea",
                title="엔비디아 단일 테스트",
                clean_content="HBM4 단일 문서 본문입니다.",
            )
        with conn:
            merge_fts(conn, pages=256)
        _assert_fts_integrity(conn)
        assert _fts_ids(conn, "contents_fts", '"엔비디아"') == [first_id]
        assert _fts_ids(conn, "contents_fts_word", '"HBM4"') == [first_id]

        # 25 separate transactions to build multiple FTS5 level-0 segments, followed by merge_fts.
        expected_ids = [first_id]
        for idx in range(25):
            with conn:
                doc_id = _insert_sample_content(
                    conn,
                    canonical_url=f"https://example.com/multi/{idx}",
                    source_type="news",
                    source="zdnet",
                    source_label="ZDNet Korea",
                    title=f"엔비디아 멀티 커밋 {idx}",
                    clean_content=f"삼성전자 HBM4 파운드리 테스트 문서 {idx}",
                )
                expected_ids.append(doc_id)
        with conn:
            merge_fts(conn, pages=256)

        _assert_fts_integrity(conn)
        tri_after_merge = sorted(_fts_ids(conn, "contents_fts", '"엔비디아"'))
        word_after_merge = sorted(_fts_ids(conn, "contents_fts_word", '"HBM4"'))
        assert tri_after_merge == sorted(expected_ids)
        assert word_after_merge == sorted(expected_ids)

        # Search results must match full optimize_fts identically.
        with conn:
            optimize_fts(conn)
        assert sorted(_fts_ids(conn, "contents_fts", '"엔비디아"')) == tri_after_merge
        assert sorted(_fts_ids(conn, "contents_fts_word", '"HBM4"')) == word_after_merge


@pytest.mark.parametrize("bad_pages", [0, -1, -64, True, False, "256", 1.5, None])
def test_merge_fts_rejects_non_positive_and_non_integer_pages(tmp_path: Path, bad_pages: object) -> None:
    db_file = tmp_path / "merge_bad_pages.db"
    init_db(db_file)

    with db_session(db_file) as conn:
        with pytest.raises(ValueError, match="merge_fts pages must be a positive integer"):
            merge_fts(conn, pages=bad_pages)  # type: ignore[arg-type]


def test_merge_fts_does_not_rewrite_bottom_level_segment_after_optimize(tmp_path: Path) -> None:
    db_file = tmp_path / "merge_no_rewrite.db"
    init_db(db_file)

    with db_session(db_file, commit=False) as conn:
        # Build a multi-level optimized base segment (mirrors production DB after prior optimizes).
        for batch in range(3):
            with conn:
                for idx in range(50):
                    doc_num = batch * 100 + idx
                    _insert_sample_content(
                        conn,
                        canonical_url=f"https://example.com/base/{doc_num}",
                        source_type="news",
                        source="zdnet",
                        source_label="ZDNet Korea",
                        title=f"엔비디아 HBM4 베이스 문서 {doc_num}",
                        clean_content=f"삼성전자 파운드리 AI 메모리 본문 내용 {doc_num} " * 20,
                    )
            with conn:
                optimize_fts(conn)

        base_segments: dict[str, tuple[int, dict[int, bytes]]] = {}
        for table in ("contents_fts", "contents_fts_word"):
            segids = [int(r[0]) for r in conn.execute(f"SELECT DISTINCT segid FROM {table}_idx")]
            pages = {int(r[0]): bytes(r[1]) for r in conn.execute(f"SELECT id, block FROM {table}_data WHERE id > 10")}
            assert len(segids) == 1
            assert len(pages) > 0
            base_segments[table] = (segids[0], pages)

        # 25 incremental commits + merge_fts must keep the bottom-level segment and its pages intact.
        for step in range(25):
            with conn:
                _insert_sample_content(
                    conn,
                    canonical_url=f"https://example.com/inc/{step}",
                    source_type="news",
                    source="zdnet",
                    source_label="ZDNet Korea",
                    title=f"증분 커밋 문서 {step}",
                    clean_content=f"TSMC CoWoS 증분 테스트 본문 {step}",
                )
            with conn:
                merge_fts(conn, pages=256)

        _assert_fts_integrity(conn)
        for table, (base_segid, orig_pages) in base_segments.items():
            cur_segids = {int(r[0]) for r in conn.execute(f"SELECT DISTINCT segid FROM {table}_idx")}
            cur_pages = {int(r[0]): bytes(r[1]) for r in conn.execute(f"SELECT id, block FROM {table}_data WHERE id > 10")}
            assert base_segid in cur_segids, f"{table} bottom segment {base_segid} was rewritten by merge_fts"
            # Without merge_fts (no-op), 25 commits leave ~11 unmerged segments; bounded merge compacts upper levels.
            assert len(cur_segids) <= 4, f"{table} upper-level segments were not merged (segids={sorted(cur_segids)})"
            for page_id, block in orig_pages.items():
                assert cur_pages.get(page_id) == block, f"{table} base page {page_id} changed during merge_fts"

        # Sanity check: full optimize_fts does rewrite the bottom-level segment into a new segid.
        with conn:
            optimize_fts(conn)
        for table, (base_segid, _orig_pages) in base_segments.items():
            after_opt_segids = {int(r[0]) for r in conn.execute(f"SELECT DISTINCT segid FROM {table}_idx")}
            assert base_segid not in after_opt_segids


def test_maintain_fts_for_sync_dispatches_by_mode_and_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.db as db_pkg
    from app.db import connection as conn_module

    assert db_pkg.merge_fts is merge_fts
    assert db_pkg.maintain_fts_for_sync is maintain_fts_for_sync

    db_file = tmp_path / "maintain_dispatch.db"
    init_db(db_file)

    calls: list[tuple[str, int | None]] = []
    real_merge = conn_module.merge_fts
    real_optimize = conn_module.optimize_fts

    def spy_merge(conn: sqlite3.Connection, *, pages: int = DEFAULT_SYNC_FTS_MERGE_PAGES) -> None:
        calls.append(("merge", pages))
        real_merge(conn, pages=pages)

    def spy_optimize(conn: sqlite3.Connection) -> None:
        calls.append(("optimize", None))
        real_optimize(conn)

    monkeypatch.setattr(conn_module, "merge_fts", spy_merge)
    monkeypatch.setattr(conn_module, "optimize_fts", spy_optimize)

    with db_session(db_file, commit=False) as conn:
        with conn:
            _insert_sample_content(
                conn,
                canonical_url="https://example.com/dispatch",
                source_type="news",
                source="zdnet",
                source_label="ZDNet Korea",
                title="분기 테스트",
                clean_content="엔비디아 HBM4 본문",
            )

        with conn:
            assert maintain_fts_for_sync(conn, mode="merge", merge_pages=128) == "merge"
        assert calls == [("merge", 128)]

        with conn:
            assert maintain_fts_for_sync(conn, mode="optimize", merge_pages=128) == "optimize"
        assert calls == [("merge", 128), ("optimize", None)]

        before_none = _fts_fingerprint(conn)
        with conn:
            assert maintain_fts_for_sync(conn, mode="none", merge_pages=128) == "none"
        assert calls == [("merge", 128), ("optimize", None)]
        assert _fts_fingerprint(conn) == before_none

        with pytest.raises(ValueError, match="Unsupported FTS maintenance mode"):
            maintain_fts_for_sync(conn, mode="auto")
