"""I2-1 in-memory vector index cache: filter parity with the SQL scan, change detection, concurrency."""

from __future__ import annotations

import os
import json
import time
import random
import sqlite3
import itertools
import threading
from typing import Any
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

from app.rag import vector_cache as vc_module
from app.config import Settings, get_settings
from app.rag.embedder import pack_embedding
from app.db.connection import init_db, db_session
from app.rag.retriever import HybridRetriever
from app.rag.vector_cache import VectorPartition, VectorIndexCache
from app.search.repository import SearchFilters, _build_source_where

DIM = 8

_NEWS_SOURCES = ["thelec", "etnews", "ZDNet", "hankyung"]
_TWITTER_SOURCES = ["elonmusk", "karpathy", "artificialanlys"]
_TELEGRAM_SOURCES = ["bumgore", "d_ticker"]
_CATEGORY_VARIANTS = [
    "[]",
    json.dumps(["반도체"], ensure_ascii=False),
    json.dumps(["AI", "반도체"], ensure_ascii=False),
    json.dumps(["AI"]),
    json.dumps(["Mobile", "ai"]),
    '"AI"',  # JSON scalar: json_each yields the scalar itself
    '["AI", 5, null, ["반도체"]]',  # non-text elements never equal text params
    '{"k": "반도체"}',  # json_each iterates object values
]
_SUMMARY_VARIANTS = [None, "", " ", "   ", "\t", "\n", " 요약 ", "summary text"]
_DATES = [
    "2026-10-01",
    "2026-10-31",
    "2026-11-01",
    "2026-11-14",
    "2026-11-15",
    "2026-11-15T10:00:00",
    "2026-11-30",
    "2026-12-05",
]


class _FixedEmbedder:
    """Minimal embedder double returning a fixed query vector."""

    def __init__(self, vector: np.ndarray) -> None:
        self.vector = np.asarray(vector, dtype=np.float32)

    def is_configured(self) -> bool:
        return True

    def embed_query(self, _question: str) -> np.ndarray:
        return self.vector


def _settings(db_path: Path) -> Settings:
    return replace(
        get_settings(),
        storage_mode="local",
        db_path=db_path,
        gemini_api_key=None,
        gemini_fallback_config_path=None,
        gemini_embedding_dim=DIM,
    )


def _unit(rng: np.random.Generator, dim: int = DIM) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _insert_content(conn: sqlite3.Connection, **fields: Any) -> int:
    n = fields.pop("n")
    row = {
        "canonical_url": f"https://example.com/{n}",
        "url": f"https://example.com/{n}",
        "external_id": str(n),
        "source_type": "news",
        "source": "thelec",
        "source_label": f"label-{n}",
        "source_group": "",
        "categories": "[]",
        "author": "",
        "published_date": "2026-11-01",
        "published_at": "2026-11-01T00:00:00Z",
        "title": f"title {n}",
        "summary": None,
        "clean_content": f"body {n}",
        "original_text": "",
        "image_urls": "[]",
        "metadata": "{}",
        "collected_ymd": "20261101",
        "created_at": "2026-12-08T00:00:00Z",
        "updated_at": "2026-12-08T00:00:00Z",
    }
    row.update(fields)
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    cur = conn.execute(f"INSERT INTO contents ({cols}) VALUES ({marks})", list(row.values()))
    return int(cur.lastrowid)


def _insert_embedding(conn: sqlite3.Connection, content_id: int, vector: np.ndarray, *, dims: int | None = None,
                      blob: bytes | None = None) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)
        VALUES (?, 'test-model', ?, 'h', ?, '2026-12-08T00:00:00Z')
        """,
        (content_id, dims if dims is not None else int(vector.size), blob if blob is not None else pack_embedding(vector)),
    )


def _seed(db_path: Path, *, n_rows: int = 240, seed: int = 7) -> Settings:
    cfg = _settings(db_path)
    init_db(db_path, settings=cfg)
    rng = np.random.default_rng(seed)
    pick = random.Random(seed)
    with db_session(db_path, settings=cfg, commit=True) as conn:
        for n in range(n_rows):
            source_type = ("news", "twitter", "telegram")[n % 3]
            source = pick.choice(
                {"news": _NEWS_SOURCES, "twitter": _TWITTER_SOURCES, "telegram": _TELEGRAM_SOURCES}[source_type]
            )
            cid = _insert_content(
                conn,
                n=n,
                source_type=source_type,
                source=source,
                categories=pick.choice(_CATEGORY_VARIANTS) if source_type == "news" else pick.choice(["[]", '["AI"]']),
                published_date=pick.choice(_DATES),
                summary=pick.choice(_SUMMARY_VARIANTS),
            )
            if n % 17 == 5:
                continue  # some documents have no embedding at all
            _insert_embedding(conn, cid, _unit(rng))

        # A second dimension partition, a corrupt-length blob, and documents with odd metadata.
        other = _insert_content(conn, n=10_001, source="etnews")
        _insert_embedding(conn, other, _unit(rng, 4))
        bad = _insert_content(conn, n=10_002, source="etnews")
        _insert_embedding(conn, bad, _unit(rng), blob=b"\x00" * 10)

    # An orphan embedding (foreign keys off) must be excluded exactly like the SQL JOIN does.
    raw = sqlite3.connect(db_path)
    raw.execute("PRAGMA foreign_keys = OFF")
    raw.execute(
        "INSERT INTO content_embeddings VALUES (999999, 'test-model', ?, 'h', ?, '2026-12-08T00:00:00Z')",
        (DIM, pack_embedding(_unit(rng))),
    )
    raw.commit()
    raw.close()
    return cfg


def _sql_hits(retriever: HybridRetriever, query: np.ndarray, filters: SearchFilters, limit: int) -> list[tuple[int, float]]:
    where, params = _build_source_where(filters, apply_source_type_filter=True)
    with db_session(retriever.db_path, settings=retriever.settings) as conn:
        return retriever._sql_vector_candidates(conn, query, where, params, limit)


def _assert_same_hits(cached: list[tuple[int, float]] | None, sql: list[tuple[int, float]], *, ordered: bool) -> None:
    assert cached is not None
    assert {i for i, _ in cached} == {i for i, _ in sql}
    if ordered:
        assert [i for i, _ in cached] == [i for i, _ in sql]
    sql_scores = dict(sql)
    for doc_id, score in cached:
        assert score == pytest.approx(sql_scores[doc_id], abs=1e-6)


def _age_db_files(db_path: Path, seconds: float = 60.0) -> None:
    past = time.time() - seconds
    for suffix in ("", "-wal"):
        path = Path(str(db_path) + suffix)
        if path.exists():
            os.utime(path, (past, past))


def _filter_combinations() -> list[SearchFilters]:
    axes = {
        "source_type": ["all", "news", "twitter", "telegram", "news,twitter", "telegram,bogus", "bogus", "NEWS"],
        "media": ["all", "thelec", "thelec,etnews", "ZDNet", "zdnet", "nosuch"],
        "twitter_user": ["all", "@elonmusk", "elonmusk, @karpathy", "nobody"],
        "telegram_channel": ["all", "bumgore", "@bumgore,d_ticker"],
        "category": ["all", "AI", "반도체,AI", "ai", "없음"],
        "date_from": [None, "", "2026-11-01", "2026-11-15", "2027"],
        "date_to": [None, "2026-11-15", "2026-11-15T23", "2026-10-31"],
        "has_summary": [False, True],
    }
    keys = list(axes)
    product = list(itertools.product(*(axes[k] for k in keys)))
    sampled = random.Random(2026).sample(product, 700)
    combos = [SearchFilters(**dict(zip(keys, values, strict=True))) for values in sampled]
    # Hand-picked corner cases on top of the random sample.
    combos += [
        SearchFilters(),
        SearchFilters(source_type="news,twitter,telegram"),
        SearchFilters(media="thelec", category="AI"),
        SearchFilters(category="AI", twitter_user="karpathy"),
        SearchFilters(source_type="twitter", media="thelec"),
        SearchFilters(telegram_channel="bumgore", has_summary=True, date_from="2026-11-01", date_to="2026-11-30"),
        SearchFilters(date_from="2026-11-15", date_to="2026-11-15"),
    ]
    return combos


# ----------------------------------------------------------------------------------------------
# Filter parity
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("storage_dtype", ["float32", "float16"])
def test_cache_matches_sql_scan_for_every_filter_combination(tmp_path: Path, storage_dtype: str) -> None:
    cfg = _seed(tmp_path / "parity.db")
    rng = np.random.default_rng(1)
    cache = VectorIndexCache(cfg.db_path, storage_dtype=storage_dtype, block_rows=7)  # tiny blocks: many chunks
    retriever = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(_unit(rng)), vector_cache=cache)
    uncached = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(_unit(rng)), cache_enabled=False)
    assert uncached.vector_cache.search(_unit(rng), limit=5) is None

    queries = [_unit(rng) for _ in range(3)]
    combos = _filter_combinations()
    non_empty = 0
    for i, filters in enumerate(combos):
        query = queries[i % len(queries)]
        full_sql = _sql_hits(uncached, query, filters, 10_000)
        full_cached = cache.search(query, filters=filters, limit=10_000)
        _assert_same_hits(full_cached, full_sql, ordered=False)
        top_sql = _sql_hits(uncached, query, filters, 10)
        _assert_same_hits(cache.search(query, filters=filters, limit=10), top_sql, ordered=True)
        non_empty += bool(full_sql)

    assert non_empty > len(combos) // 4  # the sample exercises real matches, not only empty sets
    index = cache.get_index()
    assert index is not None
    assert set(index.partitions) == {4, DIM}
    assert index.skipped_rows == 1  # the corrupt-length blob
    assert 999999 not in set(index.partition(DIM).ids.tolist())  # orphan embedding excluded by the JOIN
    assert cache.stats.builds == 1
    assert retriever.vector_cache is cache


def test_retrieve_end_to_end_identical_with_and_without_cache(tmp_path: Path) -> None:
    cfg = _seed(tmp_path / "e2e.db")
    query = _unit(np.random.default_rng(3))
    cached = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(query))
    uncached = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(query), cache_enabled=False)
    for filters in (
        None,
        SearchFilters(source_type="news", category="AI"),
        SearchFilters(telegram_channel="bumgore,d_ticker", has_summary=True),
        SearchFilters(date_from="2026-11-01", media="thelec"),
    ):
        a, kw_a = cached.retrieve("body title", filters=filters, top_k=8)
        b, kw_b = uncached.retrieve("body title", filters=filters, top_k=8)
        assert kw_a == kw_b
        assert [(d.id, d.vector_rank, d.fts_rank) for d in a] == [(d.id, d.vector_rank, d.fts_rank) for d in b]
        assert [d.vector_score for d in a] == [d.vector_score for d in b]
    assert cached.vector_cache.stats.builds == 1
    assert uncached.vector_cache.stats.builds == 0


def test_partition_helpers_for_similar_docs_and_mmr(tmp_path: Path) -> None:
    cfg = _seed(tmp_path / "helpers.db", n_rows=30)
    cache = VectorIndexCache(cfg.db_path)
    index = cache.get_index()
    assert index is not None
    part = index.partition(DIM)
    some_ids = part.ids[:3].tolist()

    vectors = cache.get_vectors(some_ids + [123456])
    assert vectors is not None and set(vectors) == set(some_ids)
    anchor = vectors[some_ids[0]]
    assert anchor.dtype == np.float32

    # F2-1: "documents similar to this one" with the stored vector and the anchor excluded.
    hits = cache.search(anchor, limit=5, exclude_ids=[some_ids[0]])
    assert hits is not None and some_ids[0] not in {i for i, _ in hits}
    self_hit = cache.search(anchor, limit=1)
    assert self_hit is not None and self_hit[0][0] == some_ids[0]
    assert self_hit[0][1] == pytest.approx(float(anchor @ anchor), abs=1e-6)

    assert part.rows_for([some_ids[1], -5]).tolist() == [1, -1]
    with pytest.raises(ValueError):
        part.scores(np.ones(DIM + 1, dtype=np.float32))
    assert part.matrix.flags.writeable is False
    assert cache.search(np.ones(16, dtype=np.float32), limit=3) == []  # no partition for that dim


def test_top_k_exclude_source_drops_only_that_source(tmp_path: Path) -> None:
    """F2-1: exclude_source=(source_type, source) removes exactly those rows; omitted, top_k is unchanged."""
    cfg = _seed(tmp_path / "exclude_source.db", n_rows=120)
    index = VectorIndexCache(cfg.db_path).get_index()
    assert index is not None
    part = index.partition(DIM)
    rng = np.random.default_rng(11)
    filters_cases = [None, SearchFilters(date_from="2026-11-01", date_to="2026-11-30"), SearchFilters(source_type="news")]
    def same_hits(a: list[tuple[int, float]], b: list[tuple[int, float]]) -> bool:
        # Row subsets are scored by a gathered matmul instead of one gemv: identical ids, scores within float32 noise.
        return [i for i, _ in a] == [i for i, _ in b] and np.allclose([s for _, s in a], [s for _, s in b], atol=1e-6)

    for query, filters in itertools.product([_unit(rng) for _ in range(3)], filters_cases):
        everything = part.top_k(query, 10_000, filters=filters)
        # Unchanged without exclude_source: same as an explicit None and as a brute-force ranking.
        assert part.top_k(query, 7, filters=filters) == part.top_k(query, 7, filters=filters, exclude_source=None)
        assert part.top_k(query, 7, filters=filters) == everything[:7]

        dropped = part.top_k(query, 10_000, filters=filters, exclude_source=("twitter", "elonmusk"))
        rows = part.rows_for([doc_id for doc_id, _ in everything])
        same = {doc_id for (doc_id, _), r in zip(everything, rows, strict=True)
                if part._source_type_vocab.values[part._source_type_codes[r]] == "twitter"
                and part._source_vocab.values[part._source_codes[r]] == "elonmusk"}
        assert same_hits([hit for hit in everything if hit[0] not in same], dropped)
        if filters is None:
            assert same  # the seed has elonmusk posts, so the exclusion is exercised

        # Same name under another source_type, unknown names and exclude_ids combine as expected.
        assert part.top_k(query, 50, filters=filters, exclude_source=("news", "elonmusk")) == everything[:50]
        assert part.top_k(query, 50, filters=filters, exclude_source=("twitter", "nobody")) == everything[:50]
        if everything:
            first = everything[0][0]
            both = part.top_k(query, 10_000, filters=filters, exclude_ids=[first], exclude_source=("twitter", "elonmusk"))
            assert same_hits(both, [hit for hit in dropped if hit[0] != first])

    assert part.source_mask("twitter", "elonmusk").sum() == sum(
        1 for i in range(part.size)
        if part._source_type_vocab.values[part._source_type_codes[i]] == "twitter"
        and part._source_vocab.values[part._source_codes[i]] == "elonmusk"
    )
    assert not part.source_mask("twitter", "ElonMusk").any()  # exact match, like the stored source column


# ----------------------------------------------------------------------------------------------
# Cache hits: no SQLite embedding reads
# ----------------------------------------------------------------------------------------------


def test_cache_hit_issues_no_content_embeddings_sql(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _seed(tmp_path / "hit.db", n_rows=60)
    statements: list[str] = []
    real_connect = sqlite3.connect

    def _tracing_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _tracing_connect)
    retriever = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(_unit(np.random.default_rng(5))))

    first, _ = retriever.retrieve("body", top_k=5)
    assert any("content_embeddings" in s for s in statements)  # initial load
    assert retriever.vector_cache.stats.builds == 1

    for filters in (None, SearchFilters(source_type="telegram"), SearchFilters(category="AI", has_summary=True)):
        statements.clear()
        docs, _ = retriever.retrieve("body", filters=filters, top_k=5)
        assert not [s for s in statements if "content_embeddings" in s]
    assert retriever.vector_cache.stats.builds == 1
    assert first and docs is not None

    # Once the files are old (non-racy), lookups take the zero-SQL fast path.
    _age_db_files(cfg.db_path)
    retriever.retrieve("body", top_k=5)  # verifies once (ctime changed) and re-arms the fast path
    before = retriever.vector_cache.stats
    statements.clear()
    retriever.vector_cache.search(_unit(np.random.default_rng(9)), limit=5)
    assert statements == []
    after = retriever.vector_cache.stats
    assert after.fast_hits == before.fast_hits + 1
    assert after.verified_hits == before.verified_hits
    assert after.builds == 1


def test_racy_window_rechecks_data_version_without_reloading(tmp_path: Path) -> None:
    cfg = _seed(tmp_path / "racy.db", n_rows=30)
    cache = VectorIndexCache(cfg.db_path)
    q = _unit(np.random.default_rng(11))
    first = cache.search(q, limit=5)
    for _ in range(5):  # within 2s of the seed writes: verified by PRAGMA data_version, never reloaded
        assert cache.search(q, limit=5) == first
    stats = cache.stats
    assert stats.builds == 1
    assert stats.verified_hits + stats.fast_hits == 5


# ----------------------------------------------------------------------------------------------
# Change detection (immediately after writes, inside the 2 s racy window)
# ----------------------------------------------------------------------------------------------


def _ids(hits: list[tuple[int, float]] | None) -> set[int]:
    assert hits is not None
    return {i for i, _ in hits}


def test_writes_are_reflected_immediately(tmp_path: Path) -> None:
    cfg = _seed(tmp_path / "writes.db", n_rows=45)
    cache = VectorIndexCache(cfg.db_path)
    rng = np.random.default_rng(21)
    target = _unit(rng)
    everything = SearchFilters()
    assert cache.search(target, filters=everything, limit=1000) is not None
    builds = cache.stats.builds

    # 1. New document + embedding.
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        new_id = _insert_content(conn, n=5000, source_type="telegram", source="newchan")
        _insert_embedding(conn, new_id, target)
    hits = cache.search(target, filters=SearchFilters(telegram_channel="newchan"), limit=5)
    assert hits is not None and hits[0][0] == new_id and hits[0][1] == pytest.approx(1.0, abs=1e-3)
    assert cache.stats.builds == builds + 1

    # 2. Re-embedding an existing document in place (same blob size).
    with db_session(cfg.db_path, settings=cfg) as conn:
        victim = int(conn.execute("SELECT content_id FROM content_embeddings WHERE content_id != ? AND dimensions = ? "
                                  "ORDER BY content_id LIMIT 1", (new_id, DIM)).fetchone()[0])
    other_target = _unit(rng)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE content_embeddings SET embedding = ? WHERE content_id = ?",
                     (pack_embedding(other_target), victim))
    top = cache.search(other_target, limit=1)
    assert top is not None and top[0][0] == victim

    # 3. DELETE of the document cascades to its embedding.
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("DELETE FROM contents WHERE id = ?", (new_id,))
    assert new_id not in _ids(cache.search(target, filters=everything, limit=1000))

    # 4. Metadata changes used by filters (categories / published_date / summary / source).
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            """UPDATE contents SET source_type = 'news', source = 'brandnew', categories = '["신규카테고리"]',
                   published_date = '2030-01-01', summary = '새 요약', source_label = '새 라벨' WHERE id = ?""",
            (victim,),
        )
    assert _ids(cache.search(target, filters=SearchFilters(category="신규카테고리"), limit=10)) == {victim}
    assert _ids(cache.search(target, filters=SearchFilters(date_from="2029-12-31"), limit=10)) == {victim}
    assert _ids(cache.search(target, filters=SearchFilters(media="brandnew", has_summary=True), limit=10)) == {victim}
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE contents SET summary = '   ' WHERE id = ?", (victim,))
    assert _ids(cache.search(target, filters=SearchFilters(media="brandnew", has_summary=True), limit=10)) == set()

    # source_label is display-only: retrieve() reads it fresh from contents.
    retriever = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(other_target), vector_cache=cache)
    docs, _ = retriever.retrieve("zzz", filters=SearchFilters(media="brandnew"), top_k=1)
    assert docs[0].id == victim and docs[0].source_label == "새 라벨"

    # Every lookup matches the uncached SQL scan at the end.
    uncached = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(target), cache_enabled=False)
    _assert_same_hits(cache.search(target, filters=everything, limit=1000), _sql_hits(uncached, target, everything, 1000),
                      ordered=False)


def test_same_fingerprint_writes_are_caught_by_data_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even if stat() cannot see a write (same size and mtime tick), a racy fingerprint is re-verified."""
    cfg = _seed(tmp_path / "frozen.db", n_rows=30)
    real_stat = vc_module._stat_signature
    frozen: dict[str, Any] = {}

    def _frozen_stat(path: str) -> Any:
        if path not in frozen:
            sig = real_stat(path)
            frozen[path] = None if sig is None else (sig[0], time.time_ns())  # recent mtime -> always racy
        return frozen[path]

    monkeypatch.setattr(vc_module, "_stat_signature", _frozen_stat)
    cache = VectorIndexCache(cfg.db_path)
    rng = np.random.default_rng(31)
    target = _unit(rng)
    cache.search(target, limit=3)
    with db_session(cfg.db_path, settings=cfg) as conn:
        victim = int(conn.execute("SELECT MIN(content_id) FROM content_embeddings WHERE dimensions = ?", (DIM,)).fetchone()[0])
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE content_embeddings SET embedding = ? WHERE content_id = ?", (pack_embedding(target), victim))
    hits = cache.search(target, limit=1)
    assert hits is not None and hits[0][0] == victim
    assert cache.stats.builds == 2

    cache.search(target, limit=1)  # no write in between: verified, not reloaded
    assert cache.stats.builds == 2 and cache.stats.verified_hits >= 1


def test_snapshot_file_replacement_reloads_and_never_touches_new_wal(tmp_path: Path) -> None:
    live = tmp_path / "live.db"
    _seed(live, n_rows=30, seed=1)
    cache = VectorIndexCache(live)
    target = _unit(np.random.default_rng(41))
    old_ids = _ids(cache.search(target, limit=1000))

    staged = tmp_path / "staged.db"
    staged_cfg = _settings(staged)
    init_db(staged, settings=staged_cfg)
    with db_session(staged, settings=staged_cfg, commit=True) as conn:
        only = _insert_content(conn, n=1, source_type="twitter", source="snapshot_user")
        _insert_embedding(conn, only, target)
    with db_session(staged, settings=staged_cfg) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # Mirror SnapshotManager.download_snapshot(): drop sidecars, then atomically swap the file.
    for suffix in ("-wal", "-shm"):
        Path(str(live) + suffix).unlink(missing_ok=True)
    os.replace(staged, live)

    hits = cache.search(target, limit=1000)
    assert _ids(hits) == {only} and _ids(hits) != old_ids

    # A long-lived writer on the new file keeps uncheckpointed frames in the new -wal. Closing the
    # cache (whose watcher used to hold the old inode) must not delete or checkpoint it.
    writer = sqlite3.connect(live)
    writer.execute("PRAGMA journal_mode = WAL")
    added = _insert_content(writer, n=2, source_type="twitter", source="snapshot_user")
    _insert_embedding(writer, added, _unit(np.random.default_rng(42)))
    writer.commit()
    assert _ids(cache.search(target, limit=1000)) == {only, added}
    cache.close()
    assert Path(str(live) + "-wal").exists()
    reader = sqlite3.connect(live)
    assert reader.execute("SELECT COUNT(*) FROM content_embeddings").fetchone()[0] == 2
    reader.close()
    writer.close()


# ----------------------------------------------------------------------------------------------
# Disabled / unusable cache and invalidation
# ----------------------------------------------------------------------------------------------


def test_memory_disabled_and_missing_db_fall_back_to_sql(tmp_path: Path) -> None:
    q = _unit(np.random.default_rng(51))
    assert VectorIndexCache(":memory:").search(q, limit=3) is None
    assert VectorIndexCache("file:whatever.db?mode=ro").search(q, limit=3) is None
    missing = VectorIndexCache(tmp_path / "missing.db")
    assert missing.search(q, limit=3) is None
    assert not (tmp_path / "missing.db").exists()  # the read-only watcher never creates files
    assert missing.stats.fallbacks == 1

    cfg = _seed(tmp_path / "fallback.db", n_rows=20)
    disabled = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(q), cache_enabled=False)
    docs, _ = disabled.retrieve("body", top_k=3)
    assert docs and disabled.vector_cache.enabled is False and disabled.vector_cache.stats.builds == 0

    # Schema-less DB file: load error is logged and the SQL path decides (as before the cache existed).
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    broken = VectorIndexCache(empty)
    assert broken.search(q, limit=3) is None
    assert broken.stats.errors


def test_invalidate_forces_reload_and_discards_in_flight_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _seed(tmp_path / "inval.db", n_rows=20)
    cache = VectorIndexCache(cfg.db_path)
    q = _unit(np.random.default_rng(61))
    expected = cache.search(q, limit=5)
    cache.invalidate()
    assert cache.search(q, limit=5) == expected
    assert cache.stats.builds == 2 and cache.stats.invalidations == 1

    real_load = vc_module.load_vector_index

    def _load_then_invalidate(conn: sqlite3.Connection, **kwargs: Any) -> Any:
        index = real_load(conn, **kwargs)
        cache.invalidate()  # e.g. POST /sync finished while this reload was running
        return index

    cache.invalidate()
    monkeypatch.setattr(vc_module, "load_vector_index", _load_then_invalidate)
    assert cache.search(q, limit=5) == expected  # caller still gets a fresh answer
    assert cache._state is None  # ...but it was not published
    monkeypatch.setattr(vc_module, "load_vector_index", real_load)
    builds = cache.stats.builds
    assert cache.search(q, limit=5) == expected
    assert cache.stats.builds == builds + 1


# ----------------------------------------------------------------------------------------------
# Concurrency
# ----------------------------------------------------------------------------------------------


def test_concurrent_misses_single_flight_build(tmp_path: Path) -> None:
    cfg = _seed(tmp_path / "threads.db", n_rows=120)
    cache = VectorIndexCache(cfg.db_path)
    q = _unit(np.random.default_rng(71))
    barrier = threading.Barrier(16)
    results: list[Any] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait()
            results.append(cache.search(q, filters=SearchFilters(source_type="news"), limit=10))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert cache.stats.builds == 1
    assert all(r == results[0] for r in results) and results[0]


def test_concurrent_reads_and_writes_stay_consistent(tmp_path: Path) -> None:
    cfg = _seed(tmp_path / "rw.db", n_rows=60)
    cache = VectorIndexCache(cfg.db_path)
    rng = np.random.default_rng(81)
    q = _unit(rng)
    stop = threading.Event()
    errors: list[BaseException] = []

    def _reader() -> None:
        try:
            while not stop.is_set():
                hits = cache.search(q, filters=SearchFilters(source_type="telegram,twitter"), limit=20)
                assert hits is not None
                scores = [s for _, s in hits]
                assert scores == sorted(scores, reverse=True)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    readers = [threading.Thread(target=_reader) for _ in range(4)]
    for t in readers:
        t.start()
    written: list[int] = []
    for n in range(8):
        with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
            cid = _insert_content(conn, n=7000 + n, source_type="telegram", source="burst")
            _insert_embedding(conn, cid, _unit(rng))
        written.append(cid)
    stop.set()
    for t in readers:
        t.join()
    assert not errors
    assert _ids(cache.search(q, filters=SearchFilters(telegram_channel="burst"), limit=100)) == set(written)
    uncached = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(q), cache_enabled=False)
    filters = SearchFilters(source_type="telegram,twitter")
    _assert_same_hits(cache.search(q, filters=filters, limit=1000), _sql_hits(uncached, q, filters, 1000), ordered=False)


# ----------------------------------------------------------------------------------------------
# F1-3: latest published_date of a partition
# ----------------------------------------------------------------------------------------------


def _dated_partition(dates: list[Any]) -> VectorPartition:
    n = len(dates)
    return VectorPartition(
        dim=2,
        ids=np.arange(1, n + 1, dtype=np.int64),
        matrix=np.zeros((n, 2), dtype=np.float32),
        source_types=["news"] * n,
        sources=["etnews"] * n,
        published_dates=dates,
        has_summary=[0] * n,
        categories=["[]"] * n,
        category_values={"[]": frozenset()},
    )


def test_max_date_is_the_latest_text_date_up_to_the_bound() -> None:  # F1-3 B24
    partition = _dated_partition(["2026-12-21", "2027-06-01", "2026-12-23", None, 20261224, b"2026-12-25", "2026-12-22"])
    assert partition.max_date() == "2027-06-01"
    assert partition.max_date("2026-12-24") == "2026-12-23"
    assert partition.max_date("2026-12-23") == "2026-12-23"  # inclusive
    assert partition.max_date("2026-12-22") == "2026-12-22"
    assert partition.max_date("2026-12-20") is None
    assert _dated_partition([]).max_date() is None
    assert _dated_partition([None]).max_date("2026-12-24") is None


def test_has_images_is_not_a_retrieval_filter(tmp_path: Path) -> None:  # F2-4
    cfg = _seed(tmp_path / "images.db")
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE contents SET image_urls = '[\"https://pbs.twimg.com/media/a.jpg\"]' WHERE id % 2 = 0")
    query = _unit(np.random.default_rng(5))
    cached = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(query))
    uncached = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(query), cache_enabled=False)
    for kwargs in ({}, {"source_type": "twitter"}, {"twitter_user": "karpathy", "date_from": "2026-11-01"}):
        plain, flagged = SearchFilters(**kwargs), SearchFilters(has_images=True, **kwargs)
        for retriever in (cached, uncached):
            a, _ = retriever.retrieve("body title", filters=plain, top_k=8)
            b, _ = retriever.retrieve("body title", filters=flagged, top_k=8)
            assert a and [(d.id, d.vector_rank, d.fts_rank) for d in a] == [(d.id, d.vector_rank, d.fts_rank) for d in b]
        index = cached.vector_cache.get_index()
        assert index is not None
        partition = index.partition(DIM)
        plain_mask, flagged_mask = partition.mask(plain), partition.mask(flagged)
        assert (plain_mask is None and flagged_mask is None) or np.array_equal(plain_mask, flagged_mask)
