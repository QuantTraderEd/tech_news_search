"""Unit & integration tests for Stage 4 Hybrid RAG (float16 embedder, RRF retriever, grounded URL mapping, SSE API)."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
from typing import Any, Iterator
from pathlib import Path
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import get_settings
from app.rag.service import RagService, extract_cited_indices
from app.rag.embedder import (
    GeminiEmbedder,
    pack_embedding,
    unpack_embedding,
    build_embedding_text,
    compute_content_hash,
    compute_embedding_hash,
)
from app.db.connection import init_db, db_session
from app.rag.retriever import HybridRetriever, extract_rag_keywords
from app.search.repository import SearchFilters


def _topic_embed_fn(texts: list[str], task_type: str) -> list[list[float]]:
    """Deterministic 8-dim semantic embedder mapping DRAM vs AI-eval topics cleanly."""
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        v = [0.05] * 8
        # Topic 0: DRAM / memory pricing
        if any(k in low for k in ("dram", "디램", "메모리", "memory", "hbm", "가격", "pricing")):
            v[0] = 1.0
            v[1] = 0.6
        # Topic 1: AI model evaluation / benchmarks / distillation
        if any(k in low for k in ("평가", "benchmark", "gpqa", "leaderboard", "eval", "모델", "model", "distill")):
            v[2] = 1.0
            v[3] = 0.7
        # Topic 2: Battery / EV
        if any(k in low for k in ("배터리", "battery", "전고체")):
            v[4] = 1.0
        vectors.append(v)
    return vectors


def _seed_rag_db(tmp_path: Path):
    base = get_settings()
    cfg = replace(
        base,
        storage_mode="local",
        db_path=tmp_path / "rag_test.db",
        gemini_api_key=None,
        gemini_fallback_config_path=None,
        gemini_embedding_dim=8,
    )
    init_db(cfg.db_path, settings=cfg)

    rows = [
        (
            "https://t.me/bumgore/55036",
            "https://t.me/bumgore/55036",
            "55036",
            "telegram",
            "bumgore",
            "시장이야기 by 제이슨 (@bumgore)",
            "telegram",
            "[]",
            "@bumgore",
            "2026-10-29",
            "2026-10-29T23:15:18+00:00",
            "메모리 마켓 업데이트 — DRAM 수급 타이트",
            None,
            "마이크론 4QFY26 리드스루: DRAM 수급은 CY28까지 타이트하며 계약가격 강세가 지속됩니다.",
            "",
            "[]",
            json.dumps({"views": 4360, "forwards": 54}),
            "20261029",
        ),
        (
            "https://x.com/artificialanlys/status/9002",
            "https://x.com/artificialanlys/status/9002",
            "9002",
            "twitter",
            "artificialanlys",
            "@artificialanlys",
            "1st",
            "[]",
            "@artificialanlys",
            "2026-11-23",
            "2026-11-23T12:00:00.000Z",
            "Frontier LLM GPQA benchmark update",
            None,
            "GPQA Diamond leaderboard evals show frontier reasoning scores climbing rapidly.",
            "GPQA Diamond leaderboard evals show frontier reasoning scores climbing rapidly.",
            "[]",
            "{}",
            "20261124",
        ),
        (
            "https://t.me/d_ticker/3941",
            "https://t.me/d_ticker/3941",
            "3941",
            "telegram",
            "d_ticker",
            "딘스티커 (@d_ticker)",
            "telegram",
            "[]",
            "@d_ticker",
            "2026-10-05",
            "2026-10-05T15:01:31+00:00",
            "액센츄어 AI 모델 안전성 평가 사업 본격화",
            None,
            "앤스로픽과 협력해 기업용 AI 모델 안전성 평가 사업을 확대한다.",
            "",
            "[]",
            json.dumps({"views": 8429, "forwards": 101}),
            "20261005",
        ),
        (
            "https://www.thelec.kr/news/articleView.html?idxno=99",
            "https://www.thelec.kr/news/articleView.html?idxno=99",
            None,
            "news",
            "thelec",
            "디일렉",
            "media",
            json.dumps(["배터리"], ensure_ascii=False),
            "이기종",
            "2026-11-10",
            "2026-11-10",
            "전고체 배터리 파일럿 라인 증설",
            None,
            "차세대 전고체 배터리 생산 라인이 내년 가동될 예정이다.",
            "",
            "[]",
            "{}",
            "20261110",
        ),
    ]

    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for row in rows:
            conn.execute(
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
                    ?, '2026-12-04T00:00:00Z', '2026-12-04T00:00:00Z'
                )
                """,
                row,
            )

    return cfg


def test_pack_unpack_embedding_float16_normalization() -> None:
    rng = np.random.default_rng(7)
    vec = rng.standard_normal(768).astype(np.float32)
    blob = pack_embedding(vec)
    assert len(blob) == 768 * 2

    restored = unpack_embedding(blob, dimensions=768)
    assert restored.dtype == np.float32
    assert abs(float(np.linalg.norm(restored)) - 1.0) < 0.01

    expected_unit = vec / np.linalg.norm(vec)
    cos_sim = float(np.dot(restored, expected_unit))
    assert cos_sim > 0.999

    # Zero vector stays finite (all zeros, no NaNs)
    zero_restored = unpack_embedding(pack_embedding(np.zeros(8, dtype=np.float32)), dimensions=8)
    assert np.all(zero_restored == 0.0)


def test_extract_rag_keywords_natural_language() -> None:
    core1, exp1 = extract_rag_keywords("DRAM 가격 추이 및 분석")
    assert core1 == ["DRAM", "가격"]
    assert "디램" in exp1 and "DRAM" in exp1 and "가격" in exp1

    core2, _ = extract_rag_keywords("AI 모델 평가 글 분석")
    assert core2 == ["AI", "모델", "평가"]

    core3, exp3 = extract_rag_keywords("엔비디아의 HBM 공급망 동향 알려줘")
    assert "엔비디아" in core3
    assert "HBM" in core3
    assert "NVIDIA" in exp3


def test_embedder_incremental_hash_dedup_and_retry_backoff(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)

    attempts = {"calls": 0}
    sleeps: list[float] = []

    class _Fake429Error(Exception):
        code = 429
        details = {
            "error": {
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "2s"}
                ]
            }
        }

    def flaky_embed_fn(texts: list[str], task_type: str) -> list[list[float]]:
        attempts["calls"] += 1
        if attempts["calls"] == 1:
            raise _Fake429Error("quota burst")
        return _topic_embed_fn(texts, task_type)

    embedder = GeminiEmbedder(
        settings=cfg,
        embed_fn=flaky_embed_fn,
        sleep_fn=lambda sec: sleeps.append(sec),
    )

    # First pass embeds all 4 docs (batch 1 retries once with server delay 2s + 1s margin = 3.0s)
    st1 = embedder.embed_pending(batch_size=2)
    assert st1.embedded_count == 4
    assert st1.skipped_unchanged == 0
    assert st1.failed_batches == 0
    assert sleeps == [3.0]

    # Second pass skips every unchanged row without making any API call
    calls_before = attempts["calls"]
    st2 = embedder.embed_pending(batch_size=2)
    assert st2.embedded_count == 0
    assert st2.skipped_unchanged == 4
    assert attempts["calls"] == calls_before

    # Modifying 1 doc's content invalidates only its content_hash
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            "UPDATE contents SET clean_content = ? WHERE source = 'bumgore'",
            ("DRAM 계약가격이 4분기에도 두 자릿수 상승할 전망입니다.",),
        )
    st3 = embedder.embed_pending(batch_size=10)
    assert st3.embedded_count == 1
    assert st3.skipped_unchanged == 3


def _counting_embedder(cfg) -> tuple[GeminiEmbedder, dict[str, int]]:
    counter = {"calls": 0, "texts": 0}

    def embed_fn(texts: list[str], task_type: str) -> list[list[float]]:
        counter["calls"] += 1
        counter["texts"] += len(texts)
        return _topic_embed_fn(texts, task_type)

    return GeminiEmbedder(settings=cfg, embed_fn=embed_fn, sleep_fn=lambda _sec: None), counter


def _embedding_rows(cfg) -> dict[int, tuple[str, bytes, str]]:
    with db_session(cfg.db_path, settings=cfg) as conn:
        return {
            int(r["content_id"]): (r["content_hash"], bytes(r["embedding"]), r["embedded_at"])
            for r in conn.execute("SELECT content_id, content_hash, embedding, embedded_at FROM content_embeddings")
        }


def _set_label(cfg, source: str, label: str) -> None:
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        cur = conn.execute("UPDATE contents SET source_label = ? WHERE source = ?", (label, source))
        assert cur.rowcount == 1


def test_embedder_label_only_change_skips_reembedding(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)
    embedder, counter = _counting_embedder(cfg)

    st1 = embedder.embed_pending(batch_size=10)
    assert st1.embedded_count == 4
    stored = _embedding_rows(cfg)

    # Stored hash is label-independent; the text sent to Gemini still carries the display label.
    with db_session(cfg.db_path, settings=cfg) as conn:
        row = conn.execute("SELECT * FROM contents WHERE source = 'bumgore'").fetchone()
    body = {k: row[k] for k in ("title", "summary", "clean_content", "original_text")}
    assert stored[int(row["id"])][0] == compute_embedding_hash(**body)
    assert build_embedding_text(**body, source_label=row["source_label"]).startswith("[시장이야기 by 제이슨 (@bumgore)]")

    # Rename display labels (e.g. config.py alias polish) without touching the body.
    _set_label(cfg, "bumgore", "지엘리서치 (@valjuman)")
    _set_label(cfg, "d_ticker", "@d_ticker")
    calls_before = counter["calls"]
    st2 = embedder.embed_pending(batch_size=10)
    assert st2.api_calls == 0
    assert st2.embedded_count == 0
    assert st2.candidates == 0
    assert st2.skipped_unchanged == 4
    assert counter["calls"] == calls_before
    assert _embedding_rows(cfg) == stored


def test_embedder_migrates_legacy_label_hashes_without_api_calls(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)
    embedder, counter = _counting_embedder(cfg)
    assert embedder.embed_pending(batch_size=10).embedded_count == 4

    # Rewrite every stored hash into the pre-I2-4 format: sha256 of the label-prefixed text.
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        rows = conn.execute("SELECT * FROM contents").fetchall()
        legacy = {}
        for r in rows:
            text = build_embedding_text(
                title=r["title"],
                summary=r["summary"],
                clean_content=r["clean_content"],
                original_text=r["original_text"],
                source_label=r["source_label"],
            )
            legacy[int(r["id"])] = compute_content_hash(text)
            conn.execute(
                "UPDATE content_embeddings SET content_hash = ? WHERE content_id = ?",
                (legacy[int(r["id"])], int(r["id"])),
            )
    before = _embedding_rows(cfg)
    assert {cid: h for cid, (h, _, _) in before.items()} == legacy

    calls_before = counter["calls"]
    st = embedder.embed_pending(batch_size=10)
    assert st.api_calls == 0
    assert st.embedded_count == 0
    assert st.skipped_unchanged == 4
    assert counter["calls"] == calls_before

    after = _embedding_rows(cfg)
    with db_session(cfg.db_path, settings=cfg) as conn:
        for r in conn.execute("SELECT * FROM contents").fetchall():
            cid = int(r["id"])
            expected = compute_embedding_hash(
                title=r["title"],
                summary=r["summary"],
                clean_content=r["clean_content"],
                original_text=r["original_text"],
            )
            assert after[cid][0] == expected != legacy[cid]
            # Vector BLOB and embedded_at are untouched: only the hash was migrated in place.
            assert after[cid][1:] == before[cid][1:]

    # After migration, label renames remain free.
    _set_label(cfg, "bumgore", "지엘리서치 (@valjuman)")
    st2 = embedder.embed_pending(batch_size=10)
    assert st2.api_calls == 0
    assert st2.embedded_count == 0
    assert st2.skipped_unchanged == 4
    assert counter["calls"] == calls_before
    assert _embedding_rows(cfg) == after


def test_embedder_reembeds_on_real_body_changes_including_legacy_rows(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)
    embedder, counter = _counting_embedder(cfg)
    assert embedder.embed_pending(batch_size=10).embedded_count == 4

    # title change -> exactly one re-embedding
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE contents SET title = ? WHERE source = 'artificialanlys'", ("GPQA leaderboard shake-up",))
    st1 = embedder.embed_pending(batch_size=10)
    assert (st1.embedded_count, st1.api_calls, st1.skipped_unchanged) == (1, 1, 3)

    # clean_content change -> exactly one re-embedding
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            "UPDATE contents SET clean_content = ? WHERE source = 'thelec'",
            ("전고체 배터리 양산 일정이 1년 앞당겨졌다.",),
        )
    st2 = embedder.embed_pending(batch_size=10)
    assert (st2.embedded_count, st2.api_calls, st2.skipped_unchanged) == (1, 1, 3)

    # Legacy-hash row whose body also changed matches neither hash -> re-embedded, not migrated.
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        r = conn.execute("SELECT * FROM contents WHERE source = 'd_ticker'").fetchone()
        legacy_hash = compute_content_hash(
            build_embedding_text(
                title=r["title"],
                summary=r["summary"],
                clean_content=r["clean_content"],
                original_text=r["original_text"],
                source_label=r["source_label"],
            )
        )
        conn.execute("UPDATE content_embeddings SET content_hash = ? WHERE content_id = ?", (legacy_hash, r["id"]))
        conn.execute("UPDATE contents SET clean_content = ? WHERE id = ?", ("AI 모델 평가 인증 사업 확대.", r["id"]))
    texts_before = counter["texts"]
    st3 = embedder.embed_pending(batch_size=10)
    assert (st3.embedded_count, st3.api_calls, st3.skipped_unchanged) == (1, 1, 3)
    assert counter["texts"] - texts_before == 1
    with db_session(cfg.db_path, settings=cfg) as conn:
        r2 = conn.execute("SELECT * FROM contents WHERE id = ?", (r["id"],)).fetchone()
        stored_hash = conn.execute(
            "SELECT content_hash FROM content_embeddings WHERE content_id = ?", (r["id"],)
        ).fetchone()[0]
    assert stored_hash == compute_embedding_hash(
        title=r2["title"],
        summary=r2["summary"],
        clean_content=r2["clean_content"],
        original_text=r2["original_text"],
    )


def test_hybrid_retriever_semantic_plus_fts_and_filters(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)
    embedder = GeminiEmbedder(settings=cfg, embed_fn=_topic_embed_fn)
    embedder.embed_pending()

    retriever = HybridRetriever(settings=cfg, embedder=embedder)

    # Korean query "AI 모델 평가 글 분석" must retrieve BOTH English GPQA tweet (via vector!) AND Korean d_ticker telegram
    docs, kw = retriever.retrieve("AI 모델 평가 글 분석", top_k=3)
    assert "모델" in kw and "평가" in kw
    top_two_sources = {d.source for d in docs[:2]}
    assert top_two_sources == {"artificialanlys", "d_ticker"}
    assert docs[0].vector_score is not None and docs[0].vector_score > 0.7

    # DRAM query with telegram channel filter restricts strictly to @bumgore
    dram_docs, _ = retriever.retrieve(
        "DRAM 가격 추이 및 분석",
        filters=SearchFilters(source_type="telegram", telegram_channel="bumgore"),
        top_k=5,
    )
    assert len(dram_docs) == 1
    assert dram_docs[0].source == "bumgore"
    assert dram_docs[0].url == "https://t.me/bumgore/55036"


_FTS_PLAN_FILTER_CASES: dict[str, dict[str, Any]] = {
    "no filter": {},
    "one source type": {"source_type": "telegram"},
    "one source type + dates": {"source_type": "telegram", "date_from": "2026-10-01", "date_to": "2026-12-22"},
    "dates": {"date_from": "2026-10-01", "date_to": "2026-12-22"},
    "one medium": {"media": "thelec"},
    "one X account": {"twitter_user": "artificialanlys"},
    "one channel": {"telegram_channel": "bumgore"},
    "one medium + dates": {"media": "thelec", "date_from": "2026-10-01", "date_to": "2026-12-22"},
    "one X account + dates": {"twitter_user": "artificialanlys", "date_from": "2026-10-01", "date_to": "2026-12-22"},
    "one channel + dates": {"telegram_channel": "bumgore", "date_from": "2026-10-01", "date_to": "2026-12-22"},
    "one channel + date_from": {"telegram_channel": "bumgore", "date_from": "2026-10-01"},
    "one channel + date_to": {"telegram_channel": "bumgore", "date_to": "2026-12-22"},
    "two channels + dates": {
        "telegram_channel": "bumgore,d_ticker",
        "date_from": "2026-10-01",
        "date_to": "2026-12-22",
    },
    "channel and medium + dates": {
        "telegram_channel": "bumgore",
        "media": "thelec",
        "date_from": "2026-10-01",
        "date_to": "2026-12-22",
    },
    "one medium + category + dates": {
        "media": "thelec",
        "category": "배터리",
        "date_from": "2026-10-01",
        "date_to": "2026-12-22",
    },
    "one channel + dates + has_summary": {
        "telegram_channel": "bumgore",
        "date_from": "2026-10-01",
        "date_to": "2026-12-22",
        "has_summary": True,
    },
}


def _fts_candidate_plans(
    cfg, monkeypatch: pytest.MonkeyPatch, question: str, filter_kwargs: dict[str, Any]
) -> list[tuple[str, str]]:
    """Run ``retrieve()`` and return (sql, first query plan step) of every keyword candidate statement it executed."""
    recorded: list[tuple[str, str]] = []

    class _Recording(sqlite3.Connection):
        def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
            if "ORDER BY bm25(" in sql:
                plan = super().execute("EXPLAIN QUERY PLAN " + sql, parameters).fetchone()
                recorded.append((sql, plan["detail"]))
            return super().execute(sql, parameters)

    @contextmanager
    def _recording_session(*_args: Any, **_kwargs: Any) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(cfg.db_path, factory=_Recording)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    monkeypatch.setattr("app.rag.retriever.db_session", _recording_session)
    # No API key: the embedder is not configured, so retrieve() answers from the keyword candidates alone.
    retriever = HybridRetriever(settings=cfg, embedder=GeminiEmbedder(settings=cfg))
    retriever.retrieve(question, filters=SearchFilters(**filter_kwargs))
    return recorded


@pytest.mark.parametrize(("question", "fts_table"), [("HBM", "contents_fts"), ("AI", "contents_fts_word")])
@pytest.mark.parametrize("filter_kwargs", _FTS_PLAN_FILTER_CASES.values(), ids=_FTS_PLAN_FILTER_CASES.keys())
def test_fts_candidate_statements_scan_the_fts_table_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, question: str, fts_table: str, filter_kwargs: dict[str, Any]
) -> None:
    """The keyword candidate query drives from the FTS table under each filter combination listed above.

    With ``contents`` as the outer loop SQLite re-runs the MATCH once per row of the filtered source and period; a
    plain JOIN is planned that way for exactly one outlet / account / channel plus a date bound. These terms get no
    dictionary guard clause; the guarded statements are covered by the next test.
    """
    cfg = _seed_rag_db(tmp_path)
    plans = _fts_candidate_plans(cfg, monkeypatch, question, filter_kwargs)

    assert len(plans) == 1
    assert plans[0][1].startswith(f"SCAN {fts_table} VIRTUAL TABLE"), plans[0][1]


@pytest.mark.parametrize("case", ["one channel + dates", "one medium + category + dates"])
def test_guarded_fts_candidate_statements_scan_the_fts_table_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Same plan when a dictionary guard (whole-word / excluded forms) adds its own FTS subquery to the statement.

    "Intel" expands to a whole-word trigram term (Intel) and a short term with excluded forms (인텔, not 인텔리전스),
    so both statements run and both are guarded.
    """
    cfg = _seed_rag_db(tmp_path)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        # The guards are built from the tokens present in the index; without these they collapse to a constant.
        conn.execute("UPDATE contents SET clean_content = clean_content || ' Intel 인텔' WHERE source = 'bumgore'")
    plans = _fts_candidate_plans(cfg, monkeypatch, "Intel", _FTS_PLAN_FILTER_CASES[case])

    assert len(plans) == 2
    (trigram_sql, trigram_step), (word_sql, word_step) = plans
    assert "c.id IN (SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH ?)" in trigram_sql
    assert "c.id NOT IN (SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH ?)" in word_sql
    assert trigram_step.startswith("SCAN contents_fts VIRTUAL TABLE"), (trigram_step, word_step)
    assert word_step.startswith("SCAN contents_fts_word VIRTUAL TABLE"), (trigram_step, word_step)


def test_rag_service_citation_parsing_and_strict_db_url_integrity(tmp_path: Path) -> None:
    assert extract_cited_indices("분석 [1] 및 [2, 3] 그리고 잘못된 [99] 재인용 [1]", max_index=3) == [1, 2, 3]

    cfg = _seed_rag_db(tmp_path)
    embedder = GeminiEmbedder(settings=cfg, embed_fn=_topic_embed_fn)
    embedder.embed_pending()

    def fake_generate(system_prompt: str, user_prompt: str) -> str:
        # Confirm URLs are NOT required in LLM output; LLM only cites [1] and an out-of-range [99]
        assert "[1]" in user_prompt
        return "### AI 모델 평가 동향\n- 벤치마크와 안전성 평가가 동시에 확대되고 있습니다 [1][99]."

    rag = RagService(settings=cfg, embedder=embedder, generate_fn=fake_generate)
    res = rag.ask("AI 모델 평가 글 분석", top_k=3)

    assert res.retrieved_count == 3
    assert res.cited_count == 1
    assert res.references[0].ref_index == 1
    assert res.references[0].cited is True
    assert res.references[1].cited is False
    # All URLs strictly match SQLite DB records (zero fabricated links)
    valid_urls = {
        "https://t.me/bumgore/55036",
        "https://x.com/artificialanlys/status/9002",
        "https://t.me/d_ticker/3941",
        "https://www.thelec.kr/news/articleView.html?idxno=99",
    }
    assert all(ref.url in valid_urls for ref in res.references)
    assert all(len(ref.relevant_text) > 0 for ref in res.references)


def test_rag_api_json_sse_stream_zero_results_auth_and_sync_embed(tmp_path: Path) -> None:
    base = get_settings()
    cfg = replace(
        base,
        storage_mode="local",
        db_path=tmp_path / "rag_api.db",
        mcp_local_data_dir=tmp_path / "mcp_data",
        telegram_local_data_dir=tmp_path / "tele_data",
        gemini_api_key=None,
        gemini_fallback_config_path=None,
        gemini_embedding_dim=8,
        app_access_token="rag-secret",
    )
    cfg.mcp_local_data_dir.mkdir(parents=True)
    (cfg.telegram_local_data_dir / "20261029").mkdir(parents=True)

    (cfg.mcp_local_data_dir / "artificialanlys_posts.json").write_text(
        json.dumps(
            {
                "data": [
                    {
                        "url": "https://x.com/artificialanlys/status/777",
                        "id": "777",
                        "created_at": "2026-11-23T12:00:00.000Z",
                        "text": "New GPQA benchmark leaderboard compares frontier AI models.",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (cfg.telegram_local_data_dir / "20261029" / "telegram_bumgore_20261029.json").write_text(
        json.dumps(
            [
                {
                    "id": 55036,
                    "date": "2026-10-29T23:15:18+00:00",
                    "text": "메모리 마켓 업데이트\n\nDRAM 계약가격 상승 및 CY28까지 수급 타이트.",
                    "views": 4360,
                    "forwards": 54,
                    "url": "https://t.me/bumgore/55036",
                    "has_media": False,
                    "media_type": None,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    embedder = GeminiEmbedder(settings=cfg, embed_fn=_topic_embed_fn)
    rag_service = RagService(
        settings=cfg,
        embedder=embedder,
        generate_fn=lambda sys_p, usr_p: "### DRAM 가격 분석\n- 수급 타이트가 지속됩니다 [1].",
        stream_fn=lambda sys_p, usr_p: iter(["### DRAM 가격 분석\n", "- 수급 타이트가 지속됩니다 [1]."]),
    )

    app = create_app(settings=cfg, embedder=embedder, rag_service=rag_service)
    headers = {"X-Access-Token": "rag-secret"}

    with TestClient(app) as client:
        # Unauthenticated RAG request blocked with 401
        assert client.post("/api/v1/rag/ask", json={"question": "DRAM 가격 추이 및 분석"}).status_code == 401

        # Sync + incremental embedding in one call
        sync_res = client.post("/api/v1/sync", json={"source": "local", "embed": True}, headers=headers)
        assert sync_res.status_code == 200
        assert sync_res.json()["inserted_count"] == 2
        assert sync_res.json()["embedded_count"] == 2

        stats = client.get("/api/v1/stats", headers=headers).json()
        assert stats["totals"]["embedded"] == 2

        # 1. JSON RAG query
        rag_res = client.post(
            "/api/v1/rag/ask",
            json={"question": "DRAM 가격 추이 및 분석", "source_type": "telegram"},
            headers=headers,
        )
        assert rag_res.status_code == 200
        data = rag_res.json()
        assert "DRAM 가격 분석" in data["answer"]
        assert data["cited_count"] == 1
        assert data["references"][0]["url"] == "https://t.me/bumgore/55036"
        assert data["references"][0]["cited"] is True
        assert "DRAM" in data["references"][0]["relevant_text"]
        assert data["truncated"] is False
        assert data["finish_reason"] is None

        # 2. SSE streaming RAG query
        sse_res = client.post(
            "/api/v1/rag/ask",
            json={"question": "DRAM 가격 추이 및 분석", "source_type": "telegram", "stream": True},
            headers=headers,
        )
        assert sse_res.status_code == 200
        assert "text/event-stream" in sse_res.headers["content-type"]
        body = sse_res.text
        assert "event: references" in body
        assert "https://t.me/bumgore/55036" in body
        assert "event: delta" in body
        assert "event: done" in body
        assert '"cited_indices": [1]' in body
        assert '"truncated": false' in body

        # 3. Zero-result filter short-circuits cleanly without error
        empty_res = client.post(
            "/api/v1/rag/ask",
            json={"question": "DRAM 가격 추이", "date_from": "2020-01-01", "date_to": "2020-01-02"},
            headers=headers,
        )
        assert empty_res.status_code == 200
        assert empty_res.json()["retrieved_count"] == 0
        assert empty_res.json()["references"] == []


def test_rag_api_returns_503_when_gemini_key_missing(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)
    app = create_app(settings=cfg)

    with TestClient(app) as client:
        res = client.post("/api/v1/rag/ask", json={"question": "DRAM 가격 추이 및 분석"})
        assert res.status_code == 503
        assert "GEMINI_API_KEY" in res.json()["detail"]


def test_embedder_omits_auto_truncate_for_developer_api_mode(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)
    captured: dict[str, object] = {}

    class _FakeEmbedding:
        values = [0.5] * 8

    class _FakeResponse:
        embeddings = [_FakeEmbedding()]

    class _FakeModels:
        def embed_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return _FakeResponse()

    class _FakeClient:
        models = _FakeModels()

    embedder = GeminiEmbedder(settings=cfg, genai_client=_FakeClient())
    vec = embedder.embed_query("DRAM 가격 추이")
    assert vec.size == 8
    assert getattr(captured["config"], "auto_truncate") is None
    assert getattr(captured["config"], "task_type") == "RETRIEVAL_QUERY"
    assert getattr(captured["config"], "output_dimensionality") == 8


# ---------------------------------------------------------------------------------------------
# Generation config & truncation detection (doc/analysis/ANALYSIS_RAG_ANSWER_TRUNCATION_20261207.md)
# ---------------------------------------------------------------------------------------------


def _fake_chunk(text: str | None, finish_reason=None, usage: dict | None = None) -> SimpleNamespace:
    candidates = [SimpleNamespace(finish_reason=finish_reason)] if finish_reason is not None else []
    return SimpleNamespace(
        text=text,
        candidates=candidates,
        usage_metadata=SimpleNamespace(**usage) if usage else None,
    )


class _FakeGenModels:
    """Fake `client.models` for generation: records configs, replays canned chunks."""

    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self.chunks = chunks
        self.configs: list[object] = []

    def generate_content_stream(self, *, model, contents, config):
        self.configs.append(config)
        return iter(self.chunks)

    def generate_content(self, *, model, contents, config):
        self.configs.append(config)
        last = self.chunks[-1]
        text = "".join(c.text or "" for c in self.chunks)
        return SimpleNamespace(text=text, candidates=last.candidates, usage_metadata=last.usage_metadata)


def _rag_with_fake_client(tmp_path: Path, chunks: list[SimpleNamespace], **settings_overrides):
    overrides = {"gemini_rag_max_output_tokens": 8192, "gemini_rag_thinking_level": "low", **settings_overrides}
    cfg = replace(_seed_rag_db(tmp_path), **overrides)
    embedder = GeminiEmbedder(settings=cfg, embed_fn=_topic_embed_fn)
    embedder.embed_pending()
    models = _FakeGenModels(chunks)
    rag = RagService(settings=cfg, embedder=embedder, genai_client=SimpleNamespace(models=models))
    return rag, models


_USAGE = {"prompt_token_count": 5640, "thoughts_token_count": 1338, "candidates_token_count": 706}


def test_rag_generation_config_uses_settings_output_cap_and_thinking_level(tmp_path: Path) -> None:
    from google.genai import types

    chunks = [_fake_chunk("### 요약\n- 강세 [1]", types.FinishReason.STOP, _USAGE)]
    rag, models = _rag_with_fake_client(tmp_path, chunks)
    list(rag.ask_stream("DRAM 가격 추이 및 분석", top_k=3))

    config = models.configs[0]
    assert config.max_output_tokens == 8192
    assert config.thinking_config.thinking_level == types.ThinkingLevel.LOW

    # Empty thinking level -> no thinking_config (model default)
    rag_default, models_default = _rag_with_fake_client(
        tmp_path / "default", chunks, gemini_rag_thinking_level=None, gemini_rag_max_output_tokens=4096
    )
    rag_default.ask("DRAM 가격 추이 및 분석", top_k=3)
    assert models_default.configs[0].max_output_tokens == 4096
    assert models_default.configs[0].thinking_config is None


def test_rag_stream_done_flags_max_tokens_truncation(tmp_path: Path, caplog) -> None:
    from google.genai import types

    chunks = [
        _fake_chunk("### DRAM 가격\n- 계약가 상승 [1]"),
        _fake_chunk(" 및 장기 역사적 평균(약 5", types.FinishReason.MAX_TOKENS, _USAGE),
    ]
    rag, _ = _rag_with_fake_client(tmp_path, chunks)
    with caplog.at_level("WARNING", logger="app.rag.service"):
        events = list(rag.ask_stream("DRAM 가격 추이 및 분석", top_k=3))

    names = [name for name, _ in events]
    assert names[0] == "references" and names[-1] == "done"
    done = events[-1][1]
    assert done["finish_reason"] == "MAX_TOKENS"
    assert done["truncated"] is True
    assert done["cited_indices"] == [1]
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("MAX_TOKENS" in msg and "thoughts_tokens=1338" in msg for msg in messages)


def test_rag_stream_done_reports_normal_stop(tmp_path: Path, caplog) -> None:
    from google.genai import types

    chunks = [_fake_chunk("### 요약\n"), _fake_chunk("- 수급 타이트 [1].", types.FinishReason.STOP, _USAGE)]
    rag, _ = _rag_with_fake_client(tmp_path, chunks)
    with caplog.at_level("WARNING", logger="app.rag.service"):
        done = list(rag.ask_stream("DRAM 가격 추이 및 분석", top_k=3))[-1][1]

    assert done["finish_reason"] == "STOP"
    assert done["truncated"] is False
    assert not caplog.records


def test_rag_ask_json_reports_truncation_and_injected_generators_stay_untruncated(tmp_path: Path) -> None:
    from google.genai import types

    chunks = [_fake_chunk("### 요약\n- 강세 [1] 그리고", types.FinishReason.MAX_TOKENS, _USAGE)]
    rag, _ = _rag_with_fake_client(tmp_path, chunks)
    res = rag.ask("DRAM 가격 추이 및 분석", top_k=3)
    assert res.finish_reason == "MAX_TOKENS"
    assert res.truncated is True
    assert res.to_dict()["truncated"] is True

    # Injected text-only generators carry no finish reason -> never flagged as truncated.
    cfg = _seed_rag_db(tmp_path / "injected")
    embedder = GeminiEmbedder(settings=cfg, embed_fn=_topic_embed_fn)
    embedder.embed_pending()
    injected = RagService(settings=cfg, embedder=embedder, stream_fn=lambda s, u: iter(["답변 [1]"]))
    done = list(injected.ask_stream("DRAM 가격 추이 및 분석", top_k=3))[-1][1]
    assert done["finish_reason"] is None
    assert done["truncated"] is False


def test_rag_ask_raises_with_finish_reason_when_thinking_consumes_whole_budget(tmp_path: Path) -> None:
    from google.genai import types

    rag, _ = _rag_with_fake_client(tmp_path, [_fake_chunk(None, types.FinishReason.MAX_TOKENS, _USAGE)])
    try:
        rag.ask("DRAM 가격 추이 및 분석", top_k=3)
    except RuntimeError as exc:
        assert "MAX_TOKENS" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError for an empty MAX_TOKENS response")


def test_settings_parse_rag_output_tokens_and_thinking_level(monkeypatch) -> None:
    import pytest

    monkeypatch.delenv("GEMINI_RAG_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.delenv("GEMINI_RAG_THINKING_LEVEL", raising=False)
    cfg = get_settings()
    assert cfg.gemini_rag_max_output_tokens == 8192
    assert cfg.gemini_rag_thinking_level == "low"

    monkeypatch.setenv("GEMINI_RAG_MAX_OUTPUT_TOKENS", "4096")
    monkeypatch.setenv("GEMINI_RAG_THINKING_LEVEL", " HIGH ")
    cfg = get_settings()
    assert cfg.gemini_rag_max_output_tokens == 4096
    assert cfg.gemini_rag_thinking_level == "high"

    for model_default in ("", "default"):
        monkeypatch.setenv("GEMINI_RAG_THINKING_LEVEL", model_default)
        assert get_settings().gemini_rag_thinking_level is None

    monkeypatch.setenv("GEMINI_RAG_THINKING_LEVEL", "turbo")
    with pytest.raises(ValueError, match="GEMINI_RAG_THINKING_LEVEL"):
        get_settings()


# ---------------------------------------------------------------------------------------------
# Per-request RAG summary log
# ---------------------------------------------------------------------------------------------


def _rag_summaries(caplog) -> list[tuple[str, str]]:
    return [
        (rec.levelname, rec.getMessage())
        for rec in caplog.records
        if rec.name == "app.rag.service" and rec.getMessage().startswith("RAG request:")
    ]


def test_rag_summary_log_for_completed_stream(tmp_path: Path, caplog) -> None:
    from google.genai import types

    chunks = [_fake_chunk("### 요약\n"), _fake_chunk("- 수급 타이트 [1].", types.FinishReason.STOP, _USAGE)]
    rag, _ = _rag_with_fake_client(tmp_path, chunks)
    with caplog.at_level("INFO", logger="app.rag.service"):
        list(rag.ask_stream("DRAM 가격 추이 및 분석", top_k=3))

    [(level, msg)] = _rag_summaries(caplog)
    assert level == "INFO"
    for part in (
        "status=ok",
        "mode=stream",
        "finish_reason=STOP",
        "truncated=False",
        "docs=3",
        "cited=1",
        f"answer_chars={len('### 요약\n- 수급 타이트 [1].')}",
        "prompt_tokens=5640",
        "thoughts_tokens=1338",
        "output_tokens=706",
        "thinking_level=low",
        "max_output_tokens=8192",
        "question='DRAM 가격 추이 및 분석'",
    ):
        assert part in msg, part
    assert "first_delta_ms=None" not in msg and "retrieve_ms=None" not in msg


def test_rag_summary_log_for_mid_stream_error_and_client_abort(tmp_path: Path, caplog) -> None:
    def failing_stream(sys_p: str, usr_p: str):
        yield "부분 답변"
        raise RuntimeError("quota exceeded")

    cfg = _seed_rag_db(tmp_path)
    embedder = GeminiEmbedder(settings=cfg, embed_fn=_topic_embed_fn)
    embedder.embed_pending()

    rag = RagService(settings=cfg, embedder=embedder, stream_fn=failing_stream)
    with caplog.at_level("INFO", logger="app.rag.service"):
        events = []
        try:
            for event in rag.ask_stream("DRAM 가격 추이 및 분석", top_k=3):
                events.append(event)
        except RuntimeError:
            pass
        else:  # pragma: no cover
            raise AssertionError("stream error must propagate to the SSE route")
    assert [name for name, _ in events] == ["references", "delta"]
    [(level, msg)] = _rag_summaries(caplog)
    assert level == "ERROR"
    assert "status=error" in msg and "error=RuntimeError: quota exceeded" in msg and "answer_chars=5" in msg

    caplog.clear()
    rag = RagService(settings=cfg, embedder=embedder, stream_fn=lambda s, u: iter(["첫 조각", "두번째"]))
    with caplog.at_level("INFO", logger="app.rag.service"):
        gen = rag.ask_stream("DRAM 가격 추이 및 분석", top_k=3)
        assert next(gen)[0] == "references"
        assert next(gen)[0] == "delta"
        gen.close()  # client disconnected / pressed stop
    [(level, msg)] = _rag_summaries(caplog)
    assert level == "INFO"
    assert "status=aborted" in msg and f"answer_chars={len('첫 조각')}" in msg


def test_rag_summary_log_for_json_mode_and_no_docs(tmp_path: Path, caplog) -> None:
    from google.genai import types

    rag, _ = _rag_with_fake_client(tmp_path, [_fake_chunk("답변 [1]", types.FinishReason.MAX_TOKENS, _USAGE)])
    with caplog.at_level("INFO", logger="app.rag.service"):
        rag.ask("DRAM 가격 추이 및 분석", top_k=3)
        empty = rag.ask(
            "DRAM 가격 추이",
            filters=SearchFilters(date_from="2020-01-01", date_to="2020-01-02"),
            top_k=3,
        )
    assert empty.retrieved_count == 0
    summaries = _rag_summaries(caplog)
    assert [level for level, _ in summaries] == ["WARNING", "INFO"]
    assert "status=ok mode=json finish_reason=MAX_TOKENS truncated=True" in summaries[0][1]
    assert "status=no_docs mode=json" in summaries[1][1] and "docs=0" in summaries[1][1]


def test_configure_app_logging_is_idempotent() -> None:
    import logging

    from app.main import configure_app_logging

    configure_app_logging()
    configure_app_logging()
    app_logger = logging.getLogger("app")
    handlers = [h for h in app_logger.handlers if getattr(h, "_tech_news_app_handler", False)]
    assert len(handlers) == 1
    assert app_logger.getEffectiveLevel() <= logging.INFO
    assert app_logger.propagate is True


def test_embed_pending_fast_scan_and_paged_max_items(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)
    embedder, counter = _counting_embedder(cfg)

    # Page 1: embed 2 of 4 missing docs using fast_scan.
    st1 = embedder.embed_pending(batch_size=2, max_items=2, fast_scan=True)
    assert st1.embedded_count == 2
    assert st1.has_more is True
    assert st1.remaining_candidates == 2
    assert st1.stopped_reason == "max_items"

    # Page 2: remaining 2 docs finish cleanly.
    st2 = embedder.embed_pending(batch_size=2, max_items=2, fast_scan=True)
    assert st2.embedded_count == 2
    assert st2.has_more is False
    assert st2.remaining_candidates == 0
    assert st2.stopped_reason == "completed"

    # Update 1 doc's body + updated_at, and 1 doc's label-only + updated_at.
    future_ts = "2099-01-01T00:00:00Z"
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            "UPDATE contents SET clean_content = ?, updated_at = ? WHERE source = 'thelec'",
            ("전고체 배터리 파일럿 라인 가동 개시.", future_ts),
        )
        conn.execute(
            "UPDATE contents SET source_label = ?, updated_at = ? WHERE source = 'bumgore'",
            ("표시명 변경 테스트 (@bumgore)", future_ts),
        )

    calls_before = counter["calls"]
    st3 = embedder.embed_pending(batch_size=10, fast_scan=True)
    assert st3.embedded_count == 1
    assert st3.api_calls == 1
    assert counter["calls"] == calls_before + 1
    assert st3.skipped_unchanged == 1  # only the updated label-only row was inspected; untouched rows skipped by SQL
    assert st3.has_more is False
    assert st3.remaining_candidates == 0


def test_embed_pending_fail_fast_429_and_time_budget(tmp_path: Path, monkeypatch) -> None:
    from app.rag import embedder as embedder_module

    cfg = _seed_rag_db(tmp_path)
    sleeps: list[float] = []
    calls = {"n": 0}

    class _Fake429Error(Exception):
        code = 429
        details = {
            "error": {
                "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"}]
            }
        }

    def rate_limited_fn(texts: list[str], task_type: str) -> list[list[float]]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise _Fake429Error("RESOURCE_EXHAUSTED")
        return _topic_embed_fn(texts, task_type)

    embedder = GeminiEmbedder(
        settings=cfg,
        embed_fn=rate_limited_fn,
        sleep_fn=lambda sec: sleeps.append(sec),
    )

    # Batch 1 commits 2 docs; Batch 2 hits 429 -> returns immediately with 0 server sleep & retry_after_sec=13.0.
    st1 = embedder.embed_pending(batch_size=2, fail_fast_on_rate_limit=True, fast_scan=True)
    assert sleeps == []
    assert st1.embedded_count == 2
    assert st1.failed_batches == 0
    assert st1.error is None
    assert st1.retry_after_sec == 13.0
    assert st1.stopped_reason == "rate_limited"
    assert st1.has_more is True
    assert st1.remaining_candidates == 2

    # Next page embeds the remaining 2 docs cleanly.
    st2 = embedder.embed_pending(batch_size=2, fail_fast_on_rate_limit=True, fast_scan=True)
    assert (st2.embedded_count, st2.has_more, st2.remaining_candidates, st2.retry_after_sec) == (2, False, 0, None)

    # Time budget test on a fresh DB: stops after batch 1 when clock passes budget.
    cfg2 = _seed_rag_db(tmp_path / "budget")
    emb2, counter2 = _counting_embedder(cfg2)
    ticks = iter([50.0, 56.0, 56.5])
    monkeypatch.setattr(embedder_module.time, "perf_counter", lambda: next(ticks, 57.0))

    st_budget = emb2.embed_pending(batch_size=2, time_budget_sec=5.0, fast_scan=True)
    assert st_budget.embedded_count == 2
    assert counter2["calls"] == 1
    assert st_budget.stopped_reason == "time_budget"
    assert st_budget.has_more is True
    assert st_budget.remaining_candidates == 2


def _write_telegram_day(cfg, ymd: str, channel: str, msg_id: int, text: str) -> None:
    day_dir = cfg.telegram_local_data_dir / ymd
    day_dir.mkdir(parents=True, exist_ok=True)
    (day_dir / f"telegram_{channel}_{ymd}.json").write_text(
        json.dumps(
            [
                {
                    "id": msg_id,
                    "date": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}T09:00:00+00:00",
                    "text": text,
                    "views": 10,
                    "forwards": 1,
                    "url": f"https://t.me/{channel}/{msg_id}",
                    "has_media": False,
                    "media_type": None,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_sync_invalidates_rag_vector_cache_only_for_real_runs(tmp_path: Path, monkeypatch) -> None:
    base = get_settings()
    cfg = replace(
        base,
        storage_mode="local",
        db_path=tmp_path / "rag_cache_sync.db",
        mcp_local_data_dir=tmp_path / "mcp_data",
        telegram_local_data_dir=tmp_path / "tele_data",
        gemini_api_key=None,
        gemini_fallback_config_path=None,
        gemini_embedding_dim=8,
    )
    cfg.mcp_local_data_dir.mkdir(parents=True)
    _write_telegram_day(cfg, "20261029", "bumgore", 55036, "메모리 마켓 업데이트\n\nDRAM 계약가격 상승 및 수급 타이트.")

    embedder = GeminiEmbedder(settings=cfg, embed_fn=_topic_embed_fn)
    rag_service = RagService(
        settings=cfg,
        embedder=embedder,
        generate_fn=lambda sys_p, usr_p: "### DRAM\n- 요약 [1].",
    )
    invalidations: list[int] = []
    original_invalidate = rag_service.invalidate_cache

    def _counting_invalidate() -> None:
        invalidations.append(1)
        original_invalidate()

    monkeypatch.setattr(rag_service, "invalidate_cache", _counting_invalidate)
    app = create_app(settings=cfg, embedder=embedder, rag_service=rag_service)
    cache = rag_service.retriever.vector_cache

    with TestClient(app) as client:
        preview = client.post("/api/v1/sync", json={"source": "local", "dry_run": True, "embed": True})
        assert preview.status_code == 200 and preview.json()["dry_run"] is True
        assert invalidations == []

        assert client.post("/api/v1/sync", json={"source": "local", "embed": True}).status_code == 200
        assert invalidations == [1]

        first = client.post("/api/v1/rag/ask", json={"question": "DRAM 가격 추이", "source_type": "telegram"}).json()
        assert [r["url"] for r in first["references"]] == ["https://t.me/bumgore/55036"]
        assert cache.stats.builds == 1

        assert client.post("/api/v1/sync", json={"dry_run": True}).status_code == 200
        assert invalidations == [1]

        # New channel synced + embedded: the very next RAG request must see it (no stale vector cache).
        _write_telegram_day(cfg, "20261030", "d_ticker", 3941, "HBM 메모리 DRAM 가격 강세 지속")
        assert client.post("/api/v1/sync", json={"source": "local", "embed": True}).status_code == 200
        assert invalidations == [1, 1]
        second = client.post(
            "/api/v1/rag/ask",
            json={"question": "DRAM 가격 추이", "telegram_channel": "d_ticker"},
        ).json()
        assert [r["url"] for r in second["references"]] == ["https://t.me/d_ticker/3941"]
        assert second["references"][0]["vector_score"] is not None  # served by the (reloaded) vector cache
        assert cache.stats.builds == 2
