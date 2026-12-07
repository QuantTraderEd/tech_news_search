"""Unit tests for backend configuration, SQLite schema, dual FTS5 triggers, and WAL tuning."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from app.config import (
    TELEGRAM_CHANNEL_META,
    get_settings,
    resolve_news_source,
    resolve_telegram_source,
    resolve_twitter_source,
)
from app.db.connection import checkpoint_truncate, db_session, init_db, optimize_fts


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
