"""I1-1 phase 2: long-document chunk embeddings (content_chunks) in splitting, storage, retrieval and prompts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import re
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.config import Settings, get_settings
from app.db.connection import db_session, init_db
from app.db.optimize_cli import database_fingerprint
from app.ingestion.sync_service import SyncService
from app.rag import chunks as chunks_module
from app.rag.chunks import (
    CHUNK_MAX_CHARS,
    CHUNK_MIN_DOC_CHARS,
    CHUNK_OVERLAP_CHARS,
    HEAD_EMBEDDED_CHARS,
    MAX_CHUNKS_PER_DOC,
    ChunkBest,
    ChunkMatch,
    chunk_spans,
    compute_chunk_hash,
    embed_pending_chunks,
    fuse_chunk_scores,
    plan_pending_chunks,
)
from app.rag.embedder import EmbeddingRateLimitError, GeminiEmbedder
from app.rag.excerpt import BODY_EXCERPT_CHARS, EXCERPT_NOTE, GAP_MARKER, TAIL_MARKER, span_excerpt
from app.rag.retriever import HybridRetriever
from app.rag.service import _build_user_prompt
from app.rag.vector_cache import VectorIndexCache
from app.search.repository import SearchFilters

DIM = 64
# Made-up concept words: the query uses the Latin spelling, documents the Hangul one, so FTS never matches them and
# the ranking below is purely the vector ranking. The hash embedder maps both spellings to the same reserved axis.
_CONCEPTS = {"zorblax": 0, "크낙스": 0, "vimtrek": 1, "빔트렉": 1}
QUESTION = "zorblax vimtrek"
_WORD_RE = re.compile(r"[0-9a-z가-힣]+")


def _hash_vector(text: str) -> list[float]:
    """Deterministic bag-of-words embedding: concept words on axes 0/1, other words hashed onto axes 2..63."""
    vec = np.zeros(DIM, dtype=np.float32)
    for token in _WORD_RE.findall(text.lower()):
        axis = _CONCEPTS.get(token)
        if axis is None:
            axis = 2 + int(hashlib.sha1(token.encode("utf-8")).hexdigest()[:8], 16) % (DIM - 2)
        vec[axis] += 1.0
    if not vec.any():
        vec[DIM - 1] = 1.0
    return vec.tolist()


class _Calls:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def __call__(self, texts: list[str], task_type: str) -> list[list[float]]:
        self.batches.append(list(texts))
        return [_hash_vector(t) for t in texts]

    @property
    def texts(self) -> int:
        return sum(len(b) for b in self.batches)


def _settings(db_path: Path, **overrides: Any) -> Settings:
    return replace(
        get_settings(),
        storage_mode="local",
        db_path=db_path,
        gemini_api_key=None,
        gemini_fallback_config_path=None,
        gemini_embedding_model="test-model",
        gemini_embedding_dim=DIM,
        rag_recency_enabled=False,
        rag_dedup_enabled=False,
        rag_chunks_enabled=True,
        rag_chunk_score_margin=0.0,
        rag_chunk_embed_on_sync=False,
        **overrides,
    )


def _embedder(cfg: Settings, calls: _Calls | None = None) -> GeminiEmbedder:
    return GeminiEmbedder(settings=cfg, embed_fn=calls or _Calls(), sleep_fn=lambda _s: None)


_FILLER = "가나다라 마바사 아자차 카타파 하늘색 바다색 산들바람 노을빛 은하수 별빛 구름결 물결무늬".split()


def _filler_text(n_chars: int, seed: int) -> str:
    rng = random.Random(seed)
    lines: list[str] = []
    total = 0
    while total < n_chars:
        line = " ".join(rng.choice(_FILLER) for _ in range(rng.randint(6, 12))) + "."
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _insert(conn: sqlite3.Connection, n: int, *, title: str, body: str, source_type: str = "news",
            source: str = "thelec", published: str = "2026-12-01") -> int:
    cur = conn.execute(
        """
        INSERT INTO contents (
            canonical_url, url, external_id, source_type, source, source_label, source_group, categories,
            author, published_date, published_at, title, summary, clean_content, original_text, image_urls,
            metadata, collected_ymd, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'g', '[]', '', ?, ?, ?, NULL, ?, '', '[]', '{}', '20261209',
                  '2026-12-09T00:00:00Z', '2026-12-09T00:00:00Z')
        """,
        (f"https://example.com/{n}", f"https://example.com/{n}", str(n), source_type, source, source, published,
         published, title, body),
    )
    return int(cur.lastrowid)


def _long_tail_body() -> str:
    """2,600+ chars: a 1,700-char filler head, then a paragraph dense with the concept words, then filler."""
    tail = "\n".join(
        ["크낙스 빔트렉 공정 전환 일정이 공개됐다."]
        + ["크낙스 라인과 빔트렉 패키징이 함께 증설된다.", "빔트렉 수율은 크낙스 대비 높다."] * 12
    )
    return f"{_filler_text(1700, seed=7)}\n{tail}\n{_filler_text(600, seed=8)}"


def _seed(tmp_path: Path, **overrides: Any) -> tuple[Settings, dict[str, int]]:
    """8 short docs that mention one concept word (moderate cosine) + the long doc whose tail is on topic."""
    cfg = _settings(tmp_path / "chunks.db", **overrides)
    init_db(cfg.db_path, settings=cfg)
    ids: dict[str, int] = {}
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for k in range(8):
            ids[f"short{k}"] = _insert(
                conn,
                k,
                title=f"단신 {k}",
                body=f"크낙스 {_filler_text(60, seed=100 + k)}",
                published=f"2026-11-{10 + k}",
            )
        ids["long"] = _insert(conn, 50, title="장문 리포트", body=_long_tail_body(), source_type="telegram",
                              source="bumgore")
        ids["long_other"] = _insert(conn, 51, title="다른 장문", body=_filler_text(2600, seed=9))
    stats = _embedder(cfg).embed_pending(cfg.db_path)
    assert stats.embedded_count == 10
    return cfg, ids


def _chunk_rows(conn: sqlite3.Connection, doc_id: int) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM content_chunks WHERE content_id = ?", (doc_id,)).fetchone()[0])


def _retriever(cfg: Settings, *, cache: bool = True) -> HybridRetriever:
    return HybridRetriever(settings=cfg, embedder=_embedder(cfg), cache_enabled=cache)


def _retrieve(retriever: HybridRetriever, question: str = QUESTION, **kwargs: Any) -> list[dict[str, Any]]:
    docs, _ = retriever.retrieve(question, top_k=3, candidate_pool=4, **kwargs)
    return [dataclasses.asdict(d) for d in docs]


# ----------------------------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------------------------


def test_chunk_spans_cover_tail_at_line_boundaries_with_bounded_size_and_overlap() -> None:
    text = "  " + _filler_text(6000, seed=1) + "\n"
    spans = chunk_spans(text)
    assert spans and spans == chunk_spans(text)  # deterministic
    lead = 2
    # The first chunk starts on a line at or before HEAD_EMBEDDED_CHARS - overlap and covers that position.
    assert spans[0][0] <= HEAD_EMBEDDED_CHARS - CHUNK_OVERLAP_CHARS + lead < spans[0][1]
    assert spans[-1][1] == len(text.rstrip())  # reaches the end
    for start, end in spans:
        assert 0 < end - start <= CHUNK_MAX_CHARS
        assert start == 0 or text[start - 1] == "\n"  # line aligned
        assert text[start:end] == text[start:end].strip()
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert s1 < s2 <= e1 or not text[e1:s2].strip()  # no gap
        assert e1 - s2 <= CHUNK_OVERLAP_CHARS  # bounded overlap
        assert e2 > e1  # progress


def test_chunk_spans_threshold_long_lines_and_cap() -> None:
    assert chunk_spans("가" * CHUNK_MIN_DOC_CHARS) == []
    assert chunk_spans(" " * 3000 + "가" * 10) == []
    assert chunk_spans(None) == []

    # One huge line without newlines: split at sentence ends, then at whitespace; still bounded.
    sentence = "크낙스 공정은 빔트렉 패키징과 결합된다. "
    one_line = sentence * 200
    spans = chunk_spans(one_line)
    assert spans and all(e - s <= CHUNK_MAX_CHARS for s, e in spans)
    assert all(one_line[e - 1] in ".다" for s, e in spans[:-1])  # cut after a sentence end

    huge = _filler_text(200_000, seed=3)
    assert len(chunk_spans(huge)) == MAX_CHUNKS_PER_DOC


def test_chunk_hash_ignores_label_but_tracks_title_body_and_version(monkeypatch: pytest.MonkeyPatch) -> None:
    base = compute_chunk_hash(title="t", clean_content="body")
    assert compute_chunk_hash(title=" t ", clean_content="body") == base
    assert compute_chunk_hash(title="t2", clean_content="body") != base
    assert compute_chunk_hash(title="t", clean_content="body2") != base
    monkeypatch.setattr(chunks_module, "CHUNKER_VERSION", "other")
    assert compute_chunk_hash(title="t", clean_content="body") != base


# ----------------------------------------------------------------------------------------------
# Score fusion
# ----------------------------------------------------------------------------------------------


def test_fuse_chunk_scores_matches_brute_force_top_k() -> None:
    rng = np.random.default_rng(0)
    for trial in range(50):
        n_docs = 120
        doc_scores = {d: float(rng.uniform(-0.2, 0.8)) for d in range(n_docs)}
        chunked = rng.choice(n_docs, size=40, replace=False)
        matches = {int(d): ChunkMatch(int(d), 0, 0, 10, float(rng.uniform(-0.2, 0.9))) for d in chunked}
        chunk_best = ChunkBest.from_matches(matches.values())
        limit = int(rng.integers(1, 25))
        margin = float(rng.choice([0.0, 0.02, 0.1]))
        doc_top = sorted(doc_scores.items(), key=lambda kv: -kv[1])[:limit]
        hits, winners = fuse_chunk_scores(
            doc_top, chunk_best, lambda ids: {d: doc_scores[d] for d in ids}, limit=limit, margin=margin
        )
        combined = {
            d: max(s, matches[d].score - margin) if d in matches else s for d, s in doc_scores.items()
        }
        expected = sorted(combined.items(), key=lambda kv: -kv[1])[:limit]
        head, tail = hits[:limit], hits[limit:]
        assert [round(s, 9) for _, s in head] == [round(s, 9) for _, s in expected], trial
        assert {d for d, _ in head} == {d for d, _ in expected}
        # Document hits pushed below the cut by chunk-only entrants follow the fused top-k, in fused order.
        assert {d for d, _ in tail} == {d for d, _ in doc_top} - {d for d, _ in expected}
        assert [s for _, s in tail] == sorted((s for _, s in tail), reverse=True)
        assert all(round(s, 9) == round(combined[d], 9) for d, s in tail)
        assert len({d for d, _ in hits}) == len(hits)
        for d, s in hits:
            assert (d in winners) == (d in matches and matches[d].score - margin > doc_scores[d])
            assert d not in winners or winners[d] == matches[d]


def test_fuse_chunk_scores_keeps_input_without_chunk_wins() -> None:
    doc_hits = [(5, 0.9), (3, 0.7), (8, 0.7), (1, 0.2)]
    assert fuse_chunk_scores(doc_hits, ChunkBest.empty(), lambda ids: {}, limit=4) == (doc_hits, {})
    losing = ChunkBest.from_matches([ChunkMatch(3, 0, 0, 1, 0.65), ChunkMatch(1, 0, 0, 1, 0.1)])
    assert fuse_chunk_scores(doc_hits, losing, lambda ids: {}, limit=4) == (doc_hits, {})
    # A chunk-only document whose document embedding is missing competes with its chunk score.
    only = ChunkBest.from_matches([ChunkMatch(42, 2, 5, 9, 0.8)])
    hits, winners = fuse_chunk_scores(doc_hits[:3], only, lambda ids: {}, limit=3)
    assert hits[:3] == [(5, 0.9), (42, 0.8), (3, 0.7)] and set(winners) == {42}
    # ...and the document hit it pushed below the cut stays in the pool instead of being dropped.
    assert hits[3:] == [(8, 0.7)]


@pytest.mark.parametrize("cache", [True, False])
def test_chunk_only_entrant_widens_the_vector_pool_without_evicting_document_hits(tmp_path: Path, cache: bool) -> None:
    cfg, ids = _seed(tmp_path)
    retriever = _retriever(cfg, cache=cache)

    def pool() -> tuple[list[int], dict[int, ChunkMatch]]:
        with db_session(cfg.db_path, settings=cfg) as conn:
            hits, winners = retriever._vector_candidates(conn, QUESTION, [], [], 4, filters=SearchFilters())
        return [doc_id for doc_id, _ in hits], winners

    before, no_winners = pool()
    assert len(before) == 4 and ids["long"] not in before and not no_winners

    embed_pending_chunks(_embedder(cfg), cfg)
    after, winners = pool()
    # The long document enters through its chunk; the four document hits all keep a vector rank (one place lower).
    assert after == [ids["long"], *before] and set(winners) == {ids["long"]}


# ----------------------------------------------------------------------------------------------
# Retrieval + prompt
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cache", [True, False])
def test_long_doc_with_relevant_tail_is_found_only_through_its_chunk(tmp_path: Path, cache: bool) -> None:
    cfg, ids = _seed(tmp_path)
    retriever = _retriever(cfg, cache=cache)
    before = _retrieve(retriever)
    assert ids["long"] not in [d["id"] for d in before]  # head-only document vector misses it
    assert all(d["matched_chunk"] is None for d in before)

    calls = _Calls()
    stats = embed_pending_chunks(_embedder(cfg, calls), cfg)
    assert stats.embedded_docs == 2 and stats.embedded_chunks == len(chunk_spans(_long_tail_body())) + len(
        chunk_spans(_filler_text(2600, seed=9))
    )
    assert stats.api_calls == len(calls.batches) == 1 and not stats.has_more

    after = _retrieve(retriever)
    assert [d["id"] for d in after][0] == ids["long"]
    assert len({d["id"] for d in after}) == len(after)  # still one result per document
    top = after[0]
    match = top["matched_chunk"]
    assert match is not None and top["vector_score"] == round(match["score"], 4)
    with db_session(cfg.db_path, settings=cfg) as conn:
        body = conn.execute("SELECT clean_content FROM contents WHERE id = ?", (ids["long"],)).fetchone()[0]
    chunk_text = body[match["char_start"] : match["char_end"]]
    assert "크낙스 라인과 빔트렉 패키징" in chunk_text
    assert top["relevant_text"].startswith("...")

    docs, keywords = retriever.retrieve(QUESTION, top_k=3, candidate_pool=4)
    prompt = _build_user_prompt(QUESTION, docs, keywords)
    block = prompt.split("[1] ", 1)[1].split("\n\n[2] ", 1)[0]
    assert "본문(발췌): " in block and GAP_MARKER in block and EXCERPT_NOTE in prompt
    assert chunk_text in block  # the whole matched chunk reaches the LLM
    assert len(block.split("본문(발췌): ", 1)[1].replace(f"\n{GAP_MARKER}\n", "").replace(f"\n{TAIL_MARKER}", "")) <= (
        BODY_EXCERPT_CHARS
    )


def test_cache_and_sql_paths_agree_with_chunks(tmp_path: Path) -> None:
    cfg, _ = _seed(tmp_path)
    embed_pending_chunks(_embedder(cfg), cfg)
    for filters in (None, SearchFilters(source_type="telegram"), SearchFilters(date_from="2026-11-15")):
        cached = _retrieve(_retriever(cfg, cache=True), filters=filters)
        uncached = _retrieve(_retriever(cfg, cache=False), filters=filters)
        assert cached == uncached


def test_no_chunks_or_disabled_gives_identical_results_and_prompt(tmp_path: Path) -> None:
    cfg, _ = _seed(tmp_path)
    questions = [QUESTION, "크낙스 공정", "산들바람 노을빛", "장문 리포트"]

    def snapshot(c: Settings, cache: bool) -> list[tuple[list[dict[str, Any]], str]]:
        out = []
        retriever = _retriever(c, cache=cache)
        for q in questions:
            docs, keywords = retriever.retrieve(q, top_k=3, candidate_pool=4)
            out.append(([dataclasses.asdict(d) for d in docs], _build_user_prompt(q, docs, keywords)))
        return out

    # Baseline: chunk table empty (= every database right after deploying this change).
    baseline = snapshot(cfg, cache=True)
    assert snapshot(cfg, cache=False) == baseline
    off = replace(cfg, rag_chunks_enabled=False)
    assert snapshot(off, cache=True) == baseline

    embed_pending_chunks(_embedder(cfg), cfg)
    assert snapshot(off, cache=True) == baseline  # rows exist, feature off: byte-identical
    assert snapshot(off, cache=False) == baseline
    assert snapshot(cfg, cache=True) != baseline  # sanity: the rows do change the enabled path


def test_filters_apply_to_chunk_candidates(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    embed_pending_chunks(_embedder(cfg), cfg)
    for cache in (True, False):
        retriever = _retriever(cfg, cache=cache)
        news_only = _retrieve(retriever, filters=SearchFilters(source_type="news"))
        assert ids["long"] not in [d["id"] for d in news_only]
        assert all(d["source_type"] == "news" for d in news_only)
        old_only = _retrieve(retriever, filters=SearchFilters(date_to="2026-11-30"))
        assert ids["long"] not in [d["id"] for d in old_only]
        tele = _retrieve(retriever, filters=SearchFilters(telegram_channel="bumgore"))
        assert [d["id"] for d in tele] == [ids["long"]]


def test_vector_cache_loads_chunk_partition_and_reloads_after_chunk_writes(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    cache = VectorIndexCache(cfg.db_path, chunks_enabled=True)
    q = np.asarray(_hash_vector(QUESTION), dtype=np.float32)
    q /= np.linalg.norm(q)
    empty = cache.search_chunks(q)
    assert empty is not None and len(empty) == 0
    assert VectorIndexCache(cfg.db_path).search_chunks(q) is None  # disabled -> caller falls back / skips
    embed_pending_chunks(_embedder(cfg), cfg)
    found = cache.search_chunks(q)  # data_version changed -> reload
    assert found is not None
    best = found.to_dict()
    assert best is not None and set(best) == {ids["long"], ids["long_other"]}
    assert cache.stats.chunk_rows == len(chunk_spans(_long_tail_body())) + len(chunk_spans(_filler_text(2600, seed=9)))
    assert best[ids["long"]].score > 0.5 > best[ids["long_other"]].score


def test_span_excerpt_layout_and_fallbacks() -> None:
    text = "  " + _filler_text(3000, seed=4)
    spans = chunk_spans(text)
    start, end = spans[1]
    excerpt = span_excerpt(text, start, end)
    assert excerpt.excerpted
    head, rest = excerpt.text.split(f"\n{GAP_MARKER}\n")
    assert text.strip().startswith(head)
    assert rest.startswith(text[start:end])  # the span itself, from its first character
    assert len(head) + len(rest.replace(f"\n{TAIL_MARKER}", "")) <= BODY_EXCERPT_CHARS
    # Span inside the historical prefix, short texts and empty spans keep the plain prefix.
    assert span_excerpt(text, 10, 500).text == text.strip()[:BODY_EXCERPT_CHARS]
    assert not span_excerpt("짧은 글", 0, 3).excerpted
    assert not span_excerpt(text, 2000, 2000).excerpted
    assert not span_excerpt(text, 10**6, 10**6 + 5).excerpted  # stale offsets are clamped


# ----------------------------------------------------------------------------------------------
# Generation: incremental, limits, invalidation
# ----------------------------------------------------------------------------------------------


def test_embed_pending_chunks_is_incremental_and_reports_plan(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    plan = plan_pending_chunks(cfg)
    assert (plan.eligible_docs, plan.pending_docs, plan.up_to_date_docs, plan.stored_chunks) == (2, 2, 0, 0)
    assert plan.estimated_api_calls == 1 and plan.pending_chunks > 0 and plan.pending_input_chars > 0

    calls = _Calls()
    first = embed_pending_chunks(_embedder(cfg, calls), cfg)
    assert first.embedded_chunks == plan.pending_chunks and first.api_calls == 1
    assert all(t.startswith("[") and "\n" in t for t in calls.batches[0])  # "[label]\ntitle\nchunk"

    second_calls = _Calls()
    second = embed_pending_chunks(_embedder(cfg, second_calls), cfg)
    assert second.api_calls == 0 and second_calls.batches == [] and second.skipped_unchanged_docs == 2
    after = plan_pending_chunks(cfg)
    assert (after.pending_docs, after.up_to_date_docs, after.stored_chunks) == (0, 2, plan.pending_chunks)


def test_embed_pending_chunks_limits_budget_and_rate_limit(tmp_path: Path) -> None:
    cfg, _ = _seed(tmp_path)
    n_long = len(chunk_spans(_long_tail_body()))
    total = n_long + len(chunk_spans(_filler_text(2600, seed=9)))

    # max_chunks: whole documents only, the first one always fits.
    limited = embed_pending_chunks(_embedder(cfg), cfg, max_chunks=1)
    assert limited.embedded_docs == 1 and limited.has_more and limited.remaining_docs == 1
    assert limited.stopped_reason == "max_chunks"
    rest = embed_pending_chunks(_embedder(cfg), cfg)
    assert rest.embedded_docs == 1 and not rest.has_more and rest.remaining_docs == 0

    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("DELETE FROM content_chunks")
    # Time budget: one document per batch, clock jumps past the budget after the first batch.
    ticks = iter([0.0])  # start time, then every later reading is past the budget
    timed = embed_pending_chunks(
        _embedder(cfg), cfg, batch_size=1, time_budget_sec=10, clock=lambda: next(ticks, 100.0)
    )
    assert timed.stopped_reason == "time_budget" and timed.embedded_docs == 1 and timed.has_more

    class _RateLimited:
        def is_configured(self) -> bool:
            return True

        def embed_texts(self, texts: list[str], **_kw: Any) -> list[np.ndarray]:
            raise EmbeddingRateLimitError("429", retry_after_sec=33.0)

    limited_rate = embed_pending_chunks(_RateLimited(), cfg, fail_fast_on_rate_limit=True)
    assert limited_rate.stopped_reason == "rate_limited" and limited_rate.retry_after_sec == 33.0
    assert limited_rate.has_more and limited_rate.remaining_docs == 1
    assert limited_rate.remaining_chunks in (n_long, total - n_long)

    class _Broken(_RateLimited):
        def embed_texts(self, texts: list[str], **_kw: Any) -> list[np.ndarray]:
            raise RuntimeError("boom")

    broken = embed_pending_chunks(_Broken(), cfg)
    assert broken.error and broken.stopped_reason == "error" and not broken.has_more

    class _Unconfigured(_RateLimited):
        def is_configured(self) -> bool:
            return False

    assert embed_pending_chunks(_Unconfigured(), cfg).error


def test_body_change_deletes_chunks_and_title_change_reembeds(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    embed_pending_chunks(_embedder(cfg), cfg)

    def chunk_count(doc_id: int) -> int:
        with db_session(cfg.db_path, settings=cfg) as conn:
            return _chunk_rows(conn, doc_id)

    n_long = chunk_count(ids["long"])
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        # Same-value rewrite (upsert shape) keeps the chunks.
        conn.execute("UPDATE contents SET clean_content = clean_content, updated_at = 'x' WHERE id = ?", (ids["long"],))
        assert _chunk_rows(conn, ids["long"]) == n_long
        conn.execute("UPDATE contents SET clean_content = clean_content || '\n추가 문단' WHERE id = ?", (ids["long"],))
        conn.execute("UPDATE contents SET title = '새 제목' WHERE id = ?", (ids["long_other"],))
    assert chunk_count(ids["long"]) == 0  # trigger: offsets of the old body are gone at once
    assert chunk_count(ids["long_other"]) > 0  # title change: offsets still valid, served until re-embedded

    plan = plan_pending_chunks(cfg)
    assert plan.pending_docs == 2
    calls = _Calls()
    stats = embed_pending_chunks(_embedder(cfg, calls), cfg)
    assert stats.embedded_docs == 2
    assert any(t.split("\n")[1] == "새 제목" for t in calls.batches[0])
    with db_session(cfg.db_path, settings=cfg) as conn:
        hashes = {r[0] for r in conn.execute("SELECT DISTINCT chunk_hash FROM content_chunks WHERE content_id = ?",
                                              (ids["long_other"],))}
        row = conn.execute("SELECT title, clean_content FROM contents WHERE id = ?", (ids["long_other"],)).fetchone()
    assert hashes == {compute_chunk_hash(title=row[0], clean_content=row[1])}


def test_delete_cascade_shrink_and_orphan_cleanup(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    embed_pending_chunks(_embedder(cfg), cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("DELETE FROM contents WHERE id = ?", (ids["long"],))  # foreign_keys=ON -> CASCADE
        assert _chunk_rows(conn, ids["long"]) == 0
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("DELETE FROM contents WHERE id = ?", (ids["long_other"],))
        assert conn.execute("SELECT COUNT(*) FROM content_chunks").fetchone()[0] > 0  # orphaned rows
    stats = embed_pending_chunks(_embedder(cfg), cfg)
    assert stats.removed_rows > 0 and stats.api_calls == 0
    with db_session(cfg.db_path, settings=cfg) as conn:
        assert conn.execute("SELECT COUNT(*) FROM content_chunks").fetchone()[0] == 0


def test_document_edited_during_embedding_is_skipped(tmp_path: Path) -> None:
    cfg, ids = _seed(tmp_path)
    real = _Calls()

    def edit_then_embed(texts: list[str], task_type: str) -> list[list[float]]:
        with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
            conn.execute("UPDATE contents SET title = '편집됨' WHERE id = ?", (ids["long"],))
        return real(texts, task_type)

    stats = embed_pending_chunks(GeminiEmbedder(settings=cfg, embed_fn=edit_then_embed), cfg)
    assert stats.skipped_changed_docs == 1 and stats.embedded_docs == 1 and stats.has_more
    with db_session(cfg.db_path, settings=cfg) as conn:
        assert _chunk_rows(conn, ids["long"]) == 0


# ----------------------------------------------------------------------------------------------
# Cost control: CLI, sync, schema
# ----------------------------------------------------------------------------------------------


def test_cli_without_execute_only_prints_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    cfg, _ = _seed(tmp_path)
    before = cfg.db_path.stat().st_mtime_ns, cfg.db_path.stat().st_size

    def _forbidden(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("no embedder may be created without --execute")

    monkeypatch.setattr(chunks_module, "get_settings", lambda: cfg)
    monkeypatch.setattr("app.rag.embedder.GeminiEmbedder.__init__", _forbidden)
    assert chunks_module.main([]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"].startswith("plan") and out["pending_docs"] == 2 and out["estimated_api_calls"] == 1
    assert (cfg.db_path.stat().st_mtime_ns, cfg.db_path.stat().st_size) == before


def _write_long_telegram(cfg: Settings) -> None:
    day = cfg.telegram_local_data_dir / "20261001"
    day.mkdir(parents=True)
    text = "장문 시황 리포트\n" + _long_tail_body()
    (day / "telegram_bumgore_20261001.json").write_text(
        json.dumps(
            [{"id": 1, "date": "2026-10-01T23:15:18+00:00", "text": text, "views": 1, "forwards": 0,
              "url": "https://t.me/bumgore/1", "has_media": False, "media_type": None}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_sync_embeds_chunks_only_when_enabled(tmp_path: Path, enabled: bool) -> None:
    cfg = replace(
        _settings(tmp_path / "sync.db"),
        mcp_local_data_dir=tmp_path / "mcp",
        telegram_local_data_dir=tmp_path / "tele",
        rag_chunk_embed_on_sync=enabled,
    )
    cfg.mcp_local_data_dir.mkdir()
    _write_long_telegram(cfg)
    calls = _Calls()
    result = SyncService(cfg, embedder=_embedder(cfg, calls)).sync_local(embed=True)
    assert result.embedded_count == 1 and not result.errors
    with db_session(cfg.db_path, settings=cfg) as conn:
        stored = conn.execute("SELECT COUNT(*) FROM content_chunks").fetchone()[0]
    if enabled:
        assert result.chunk_embedded_count == stored > 0 and result.remaining_chunk_docs == 0
        assert len(calls.batches) == 2  # one document batch + one chunk batch
    else:
        assert result.chunk_embedded_count == stored == 0
        assert len(calls.batches) == 1  # document embedding only: deploying this adds no API call


def test_init_db_adds_chunk_schema_to_existing_db_once(tmp_path: Path) -> None:
    cfg = _settings(tmp_path / "legacy.db")
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("DROP TRIGGER trg_contents_chunks_au")
        conn.execute("DROP TABLE content_chunks")  # = database created before this change
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE name LIKE '%chunks%'")}
        assert {"content_chunks", "trg_contents_chunks_au"} <= names
        fk = conn.execute("PRAGMA foreign_key_list(content_chunks)").fetchall()
        assert [(r["table"], r["on_delete"]) for r in fk] == [("contents", "CASCADE")]
        assert database_fingerprint(conn).counts["content_chunks"] == 0
    state = (cfg.db_path.stat().st_mtime_ns, cfg.db_path.stat().st_size)
    init_db(cfg.db_path, settings=cfg)
    assert (cfg.db_path.stat().st_mtime_ns, cfg.db_path.stat().st_size) == state


def test_chunk_settings_parse_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("RAG_CHUNKS_ENABLED", "RAG_CHUNK_SCORE_MARGIN", "RAG_CHUNK_EMBED_ON_SYNC"):
        monkeypatch.delenv(key, raising=False)
    defaults = get_settings()
    assert (defaults.rag_chunks_enabled, defaults.rag_chunk_score_margin, defaults.rag_chunk_embed_on_sync) == (
        True,
        0.0,
        False,
    )
    monkeypatch.setenv("RAG_CHUNKS_ENABLED", "off")
    monkeypatch.setenv("RAG_CHUNK_SCORE_MARGIN", "0.02")
    monkeypatch.setenv("RAG_CHUNK_EMBED_ON_SYNC", "true")
    cfg = get_settings()
    assert (cfg.rag_chunks_enabled, cfg.rag_chunk_score_margin, cfg.rag_chunk_embed_on_sync) == (False, 0.02, True)
    monkeypatch.setenv("RAG_CHUNK_SCORE_MARGIN", "0.5")
    with pytest.raises(ValueError):
        get_settings()


def test_compact_database_preserves_chunk_rows(tmp_path: Path) -> None:
    from app.db.optimize_cli import compact_database

    cfg, ids = _seed(tmp_path)
    embed_pending_chunks(_embedder(cfg), cfg)
    with db_session(cfg.db_path, settings=cfg) as conn:
        before = conn.execute("SELECT * FROM content_chunks ORDER BY content_id, chunk_index").fetchall()
    report = compact_database(cfg.db_path, target_page_size=8192, force=True, settings=cfg)
    assert report.action == "compacted"
    with db_session(cfg.db_path, settings=cfg) as conn:
        after = conn.execute("SELECT * FROM content_chunks ORDER BY content_id, chunk_index").fetchall()
        assert database_fingerprint(conn).counts["content_chunks"] == len(before) > 0
    assert [tuple(r) for r in after] == [tuple(r) for r in before]
    assert _retrieve(_retriever(cfg))[0]["id"] == ids["long"]
