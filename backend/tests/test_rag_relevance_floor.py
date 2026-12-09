"""I1 follow-up: relevance floor that demotes far-off keyword-only (FTS-only) candidates in HybridRetriever."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import app.rag.retriever as retriever_module
from app.config import Settings, get_settings
from app.db.connection import db_session, init_db
from app.rag.embedder import pack_embedding
from app.rag.retriever import HybridRetriever, below_relevance_floor

DIM = 8
TODAY = date(2026, 12, 9)
_AXES = [np.eye(DIM, dtype=np.float32)[k] for k in range(DIM)]
_QUERY = _AXES[0]
# FTS-only docs outrank every vector-only doc at this weight, so they reach the top_k cut.
_LOW_VECTOR_WEIGHT = 0.5


class _FixedEmbedder:
    def __init__(self, vector: np.ndarray, *, configured: bool = True) -> None:
        self.vector = np.asarray(vector, dtype=np.float32)
        self.configured = configured

    def is_configured(self) -> bool:
        return self.configured

    def embed_query(self, _question: str) -> np.ndarray:
        return self.vector


def _blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    v = (1.0 - t) * a + t * b
    return (v / np.linalg.norm(v)).astype(np.float32)


def _settings(db_path: Path, **overrides: Any) -> Settings:
    return replace(
        get_settings(),
        storage_mode="local",
        db_path=db_path,
        gemini_api_key=None,
        gemini_fallback_config_path=None,
        gemini_embedding_dim=DIM,
        rag_recency_enabled=True,
        rag_dedup_enabled=True,
        rag_relevance_floor_enabled=True,
        rag_relevance_floor_margin=0.10,
        **overrides,
    )


def _insert(conn: sqlite3.Connection, n: int, *, published: str, title: str, body: str,
            vector: np.ndarray | None = None) -> int:
    cur = conn.execute(
        """
        INSERT INTO contents (
            canonical_url, url, external_id, source_type, source, source_label, source_group, categories,
            author, published_date, published_at, title, summary, clean_content, original_text, image_urls,
            metadata, collected_ymd, created_at, updated_at
        ) VALUES (?, ?, ?, 'news', 'thelec', 'thelec', 'media', '[]', '', ?, ?, ?, NULL, ?, '', '[]', '{}',
                  '20261209', '2026-12-09T00:00:00Z', '2026-12-09T00:00:00Z')
        """,
        (f"https://example.com/{n}", f"https://example.com/{n}", str(n), published, published, title, body),
    )
    doc_id = int(cur.lastrowid)
    if vector is not None:
        conn.execute(
            """
            INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)
            VALUES (?, 'test-model', ?, 'h', ?, '2026-12-09T00:00:00Z')
            """,
            (doc_id, int(vector.size), pack_embedding(vector)),
        )
    return doc_id


def _seed(tmp_path: Path, **overrides: Any) -> tuple[Settings, dict[str, int]]:
    """Eight vector docs close to the query (no keyword) + three keyword-only hits for "솔리다임".

    With candidate_pool=4 / top_k=3 the vector pool is 6 docs, so its weakest member has cosine ~0.970 and the
    floor sits at ~0.870: ``fts_near`` (cosine ~0.919) stays, ``fts_far`` (~0.316) is demoted, ``fts_novec`` has
    no stored vector and is never judged. Docs are 5 days apart so no pair is a near-duplicate.
    """
    cfg = _settings(tmp_path / "floor.db", **overrides)
    init_db(cfg.db_path, settings=cfg)
    ids: dict[str, int] = {}
    start = date(2026, 9, 1)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for k, t in enumerate([0.05, 0.08, 0.11, 0.14, 0.17, 0.20, 0.23, 0.26]):
            ids[f"vec{k}"] = _insert(conn, k, published=(start + timedelta(days=5 * k)).isoformat(),
                                     title=f"메모리 업황 {k}", body=f"메모리 업황 {k}",
                                     vector=_blend(_QUERY, _AXES[1 + k % 7], t))
        ids["fts_far"] = _insert(conn, 20, published="2026-11-20", title="솔리다임 솔리다임 솔리다임",
                                 body="솔리다임 솔리다임 솔리다임", vector=_blend(_QUERY, _AXES[3], 0.75))
        ids["fts_near"] = _insert(conn, 21, published="2026-11-25", title="솔리다임 공장",
                                  body="솔리다임 공장 증설", vector=_blend(_QUERY, _AXES[5], 0.30))
        ids["fts_novec"] = _insert(conn, 22, published="2026-11-30", title="낸드 업황", body="솔리다임 언급")
    return cfg, ids


def _retriever(cfg: Settings, **kwargs: Any) -> HybridRetriever:
    return HybridRetriever(settings=cfg, embedder=_FixedEmbedder(_QUERY), today_fn=lambda: TODAY, **kwargs)


def _ask(retriever: HybridRetriever, **kwargs: Any) -> list[int]:
    docs, _ = retriever.retrieve("솔리다임", top_k=3, candidate_pool=4, vector_weight=_LOW_VECTOR_WEIGHT, **kwargs)
    return [d.id for d in docs]


# ----------------------------------------------------------------------------------------------
# below_relevance_floor()
# ----------------------------------------------------------------------------------------------


def test_below_relevance_floor_only_judges_fts_only_docs_with_comparable_vectors() -> None:
    query = _QUERY
    vectors = {
        1: _blend(query, _AXES[1], 0.10),  # vector candidate, cos ~0.994
        2: _blend(query, _AXES[2], 0.20),  # vector candidate (weakest), cos ~0.970
        3: _blend(query, _AXES[3], 0.30),  # FTS-only, cos ~0.919 -> above 0.870
        4: _blend(query, _AXES[4], 0.75),  # FTS-only, cos ~0.316 -> below
        5: np.ones(4, dtype=np.float32) / 2.0,  # FTS-only, other dimension -> no evidence
    }
    vector_scores = {1: 0.994, 2: 0.970}
    ranked = [1, 2, 3, 4, 5, 6]  # 6: FTS-only without a stored vector
    assert below_relevance_floor(ranked, vectors, query, vector_scores, margin=0.10) == {4}
    # A wider margin keeps it; a margin of 0 demotes every FTS-only doc under the weakest vector candidate.
    assert below_relevance_floor(ranked, vectors, query, vector_scores, margin=0.70) == set()
    assert below_relevance_floor(ranked, vectors, query, vector_scores, margin=0.0) == {3, 4}
    # No vector evidence (FTS-only retrieval) -> nothing to compare against.
    assert below_relevance_floor(ranked, vectors, query, {}, margin=0.10) == set()


# ----------------------------------------------------------------------------------------------
# HybridRetriever.retrieve()
# ----------------------------------------------------------------------------------------------


def test_far_keyword_only_hit_is_demoted_and_switches_restore_the_old_order(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    retriever = _retriever(cfg)

    before = _ask(retriever, relevance_floor=False)
    assert before == [ids["fts_far"], ids["fts_near"], ids["fts_novec"]]

    after = _ask(retriever)
    assert after == [ids["fts_near"], ids["fts_novec"], ids["vec0"]]

    # The env setting and the per-call override both switch it off; the result is then the old one.
    assert _ask(_retriever(replace(cfg, rag_relevance_floor_enabled=False))) == before
    assert _ask(_retriever(replace(cfg, rag_relevance_floor_enabled=False)), relevance_floor=True) == after
    # A margin wide enough to cover the far hit changes nothing either.
    assert _ask(_retriever(replace(cfg, rag_relevance_floor_margin=0.7))) == before


def test_relevance_floor_scores_are_unchanged_and_sql_fallback_agrees(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    cached = _retriever(cfg)
    uncached = _retriever(cfg, cache_enabled=False)
    got = cached.retrieve("솔리다임", top_k=3, candidate_pool=4, vector_weight=_LOW_VECTOR_WEIGHT)[0]
    raw = cached.retrieve("솔리다임", top_k=3, candidate_pool=4, vector_weight=_LOW_VECTOR_WEIGHT,
                          relevance_floor=False)[0]
    fallback = uncached.retrieve("솔리다임", top_k=3, candidate_pool=4, vector_weight=_LOW_VECTOR_WEIGHT)[0]
    assert [d.id for d in fallback] == [d.id for d in got]
    # Demotion moves documents; it never rewrites their scores.
    by_id = {d.id: d for d in raw}
    for doc in got:
        if doc.id in by_id:
            assert (doc.rrf_score, doc.vector_score, doc.fts_rank) == (
                by_id[doc.id].rrf_score, by_id[doc.id].vector_score, by_id[doc.id].fts_rank
            )


def test_relevance_floor_needs_a_question_embedding(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    fts_only = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(_QUERY, configured=False),
                               today_fn=lambda: TODAY)
    docs, _ = fts_only.retrieve("솔리다임", top_k=3, candidate_pool=4)
    assert ids["fts_far"] in {d.id for d in docs}


def test_demoted_docs_still_fill_slots_the_pool_cannot_fill(tmp_path: Path, monkeypatch) -> None:
    cfg, ids = _seed(tmp_path)
    retriever = _retriever(cfg)
    assert _ask(retriever, relevance_floor=False) == [ids["fts_far"], ids["fts_near"], ids["fts_novec"]]

    # Pretend the whole pool but one doc is below the floor (cannot happen with real pools, which hold at least
    # 2 * top_k vector candidates): the result still has top_k docs, the demoted ones last in their rank order.
    keep = ids["vec0"]
    monkeypatch.setattr(retriever_module, "below_relevance_floor",
                        lambda ids_, *_a, **_k: {i for i in ids_ if i != keep})
    assert _ask(retriever) == [keep, ids["fts_far"], ids["fts_near"]]


# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------


def test_settings_parse_relevance_floor_env(monkeypatch) -> None:
    monkeypatch.delenv("RAG_RELEVANCE_FLOOR_ENABLED", raising=False)
    monkeypatch.delenv("RAG_RELEVANCE_FLOOR_MARGIN", raising=False)
    cfg = get_settings()
    assert (cfg.rag_relevance_floor_enabled, cfg.rag_relevance_floor_margin) == (True, 0.10)

    monkeypatch.setenv("RAG_RELEVANCE_FLOOR_ENABLED", "off")
    monkeypatch.setenv("RAG_RELEVANCE_FLOOR_MARGIN", "0.15")
    cfg = get_settings()
    assert (cfg.rag_relevance_floor_enabled, cfg.rag_relevance_floor_margin) == (False, 0.15)

    for name, bad in [("RAG_RELEVANCE_FLOOR_ENABLED", "maybe"), ("RAG_RELEVANCE_FLOOR_MARGIN", "-0.1"),
                      ("RAG_RELEVANCE_FLOOR_MARGIN", "abc")]:
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError):
            get_settings()
        monkeypatch.delenv(name)
