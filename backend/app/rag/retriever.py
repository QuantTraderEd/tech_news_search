"""Hybrid retriever combining float16 embedding cosine similarity and dual-FTS5 BM25 via RRF.

Vector candidates come from the in-memory ``VectorIndexCache`` (I2-1); the per-request SQLite BLOB
scan remains as the fallback when the cache cannot be used (``:memory:`` DB, disabled, load error).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings, get_settings
from app.db.connection import db_session
from app.rag.embedder import GeminiEmbedder
from app.rag.vector_cache import VectorIndexCache
from app.search.repository import (
    SearchFilters,
    _build_source_where,
    _can_use_word_fts,
    _escape_fts_literal,
    extract_snippet,
)
from app.search.synonyms import parse_search_query

logger = logging.getLogger(__name__)

_TOKEN_SPLIT_RE = re.compile(r"[^\w가-힣$+\-#]+", re.UNICODE)

# Intent/filler terms that dilute keyword matching in natural-language questions.
_KOREAN_STOPWORDS = {
    "분석",
    "추이",
    "및",
    "글",
    "기사",
    "관련",
    "동향",
    "전망",
    "요약",
    "정리",
    "비교",
    "알려줘",
    "알려주세요",
    "설명해줘",
    "설명해주세요",
    "보여줘",
    "대해",
    "대한",
    "관한",
    "무엇",
    "어떻게",
    "왜",
    "최근",
    "요즘",
    "내용",
    "현황",
    "이슈",
    "트렌드",
    "소개",
    "리포트",
    "뉴스",
    "트윗",
    "텔레그램",
    "포스트",
    "해줘",
    "해주세요",
    "있나",
    "있어",
    "어떤",
}

_ENGLISH_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "about",
    "what",
    "how",
    "why",
    "analysis",
    "trend",
    "trends",
    "summary",
    "report",
    "news",
    "posts",
    "articles",
    "latest",
    "recent",
    "of",
    "in",
    "on",
    "to",
    "is",
    "are",
    "from",
    "by",
    "or",
}

# Longer particles checked first so "에서" strips before "에", "으로" before "로".
_KOREAN_PARTICLES = (
    "에서",
    "으로",
    "부터",
    "까지",
    "에게",
    "한테",
    "처럼",
    "보다",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "의",
    "에",
    "로",
    "와",
    "과",
    "도",
    "만",
)

_KOREAN_CHAR_RE = re.compile(r"^[가-힣]+$")


@dataclass
class RetrievedDoc:
    """Candidate document returned by HybridRetriever with provenance scores."""

    id: int
    source_type: str
    source: str
    source_label: str
    published_date: str
    published_at: str
    title: str
    url: str
    summary: str | None
    clean_content: str
    original_text: str
    relevant_text: str
    categories: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    rrf_score: float = 0.0
    vector_score: float | None = None
    fts_rank: int | None = None
    vector_rank: int | None = None


def _strip_korean_particle(token: str) -> str:
    if len(token) < 3 or not _KOREAN_CHAR_RE.match(token):
        return token
    for suffix in _KOREAN_PARTICLES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 2:
            return token[: -len(suffix)]
    return token


def extract_rag_keywords(question: str) -> tuple[list[str], list[str]]:
    """Extract core topic keywords and bilingual synonym expansions from a natural-language question."""
    raw_tokens = [tok.strip() for tok in _TOKEN_SPLIT_RE.split(question or "") if tok.strip()]

    core: list[str] = []
    seen: set[str] = set()
    for raw_tok in raw_tokens:
        tok = _strip_korean_particle(raw_tok)
        low = tok.lower()
        if not tok or low in _KOREAN_STOPWORDS or low in _ENGLISH_STOPWORDS:
            continue
        if len(tok) == 1 and not _KOREAN_CHAR_RE.match(tok):
            continue
        if low not in seen:
            seen.add(low)
            core.append(tok)

    # If stopword stripping removed everything, fall back to raw non-empty tokens.
    if not core:
        for raw_tok in raw_tokens:
            low = raw_tok.lower()
            if low not in seen:
                seen.add(low)
                core.append(raw_tok)

    parsed = parse_search_query(" ".join(core), expand_synonyms=True)
    return core, list(parsed.expanded_terms)


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except ValueError:
        pass
    return []


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    return {}


class HybridRetriever:
    """Combines float16 embedding cosine similarity with dual-FTS5 BM25 using RRF."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        db_path: Path | str | None = None,
        embedder: GeminiEmbedder | None = None,
        rrf_k: int = 60,
        cache_enabled: bool = True,
        vector_cache: VectorIndexCache | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path if db_path is not None else self.settings.db_path
        self.embedder = embedder or GeminiEmbedder(settings=self.settings)
        self.rrf_k = rrf_k
        self.vector_cache = vector_cache or VectorIndexCache(
            self.db_path,
            enabled=cache_enabled,
            busy_timeout_ms=self.settings.sqlite_busy_timeout_ms,
            mmap_size_bytes=self.settings.sqlite_mmap_size_bytes,
        )

    def invalidate_cache(self) -> None:
        """Drop the in-memory vector index so the next query reloads it from SQLite."""
        self.vector_cache.invalidate()

    def _fts_candidates(
        self,
        conn: Any,
        expanded_terms: list[str],
        filter_where: list[str],
        filter_params: list[Any],
        limit: int,
    ) -> list[int]:
        if not expanded_terms:
            return []

        tri_terms = [t for t in expanded_terms if len(t) >= 3]
        word_terms = [t for t in expanded_terms if 0 < len(t) < 3 and _can_use_word_fts(t)]

        tri_ids: list[int] = []
        word_ids: list[int] = []
        extra_where = (" AND " + " AND ".join(filter_where)) if filter_where else ""

        if tri_terms:
            expr = " OR ".join(_escape_fts_literal(t) for t in tri_terms)
            rows = conn.execute(
                f"""
                SELECT c.id
                FROM contents_fts
                JOIN contents c ON c.id = contents_fts.rowid
                WHERE contents_fts MATCH ? {extra_where}
                ORDER BY bm25(contents_fts, 10.0, 4.0, 1.5, 1.0) ASC, c.published_date DESC
                LIMIT ?
                """,
                [expr, *filter_params, limit],
            ).fetchall()
            tri_ids = [int(r["id"]) for r in rows]

        if word_terms:
            expr = " OR ".join(f"{_escape_fts_literal(t)}*" for t in word_terms)
            rows = conn.execute(
                f"""
                SELECT c.id
                FROM contents_fts_word
                JOIN contents c ON c.id = contents_fts_word.rowid
                WHERE contents_fts_word MATCH ? {extra_where}
                ORDER BY bm25(contents_fts_word, 10.0, 4.0, 1.5, 1.0) ASC, c.published_date DESC
                LIMIT ?
                """,
                [expr, *filter_params, limit],
            ).fetchall()
            word_ids = [int(r["id"]) for r in rows]

        if tri_ids and not word_ids:
            return tri_ids
        if word_ids and not tri_ids:
            return word_ids

        # Merge both FTS rankings with RRF so docs matching both short ("AI") and long ("모델") rank highest.
        scores: dict[int, float] = {}
        for rank, doc_id in enumerate(tri_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, doc_id in enumerate(word_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [doc_id for doc_id, _ in ranked[:limit]]

    def _vector_candidates(
        self,
        conn: Any,
        question: str,
        filter_where: list[str],
        filter_params: list[Any],
        limit: int,
        *,
        filters: SearchFilters | None = None,
    ) -> list[tuple[int, float]]:
        """Top-``limit`` ``(content_id, cosine)`` for the question embedding.

        With ``filters`` the in-memory vector index answers without SQLite I/O; ``filter_where`` /
        ``filter_params`` (the same filters rendered by ``_build_source_where``) drive the SQL fallback.
        """
        if not self.embedder.is_configured():
            return []

        try:
            query_vec = self.embedder.embed_query(question)
        except Exception as exc:
            logger.warning("Query embedding failed; falling back to FTS-only retrieval: %s", exc)
            return []

        dim = int(query_vec.size)
        if dim == 0 or float(np.linalg.norm(query_vec)) <= 1e-12:
            return []

        if filters is not None:
            hits = self.vector_cache.search(query_vec, filters=filters, limit=limit)
            if hits is not None:
                return hits
        return self._sql_vector_candidates(conn, query_vec, filter_where, filter_params, limit)

    def _sql_vector_candidates(
        self,
        conn: Any,
        query_vec: np.ndarray,
        filter_where: list[str],
        filter_params: list[Any],
        limit: int,
    ) -> list[tuple[int, float]]:
        """Uncached path: scan matching content_embeddings BLOBs from SQLite for this request."""
        dim = int(query_vec.size)
        where_parts = ["e.dimensions = ?"] + list(filter_where)
        params: list[Any] = [dim, *filter_params]
        where_sql = "WHERE " + " AND ".join(where_parts)

        rows = conn.execute(
            f"""
            SELECT e.content_id, e.embedding
            FROM content_embeddings e
            JOIN contents c ON c.id = e.content_id
            {where_sql}
            """,
            params,
        ).fetchall()

        if not rows:
            return []

        expected_bytes = dim * 2  # float16 = 2 bytes per dimension
        doc_ids: list[int] = []
        blobs: list[bytes] = []
        for row in rows:
            blob = row["embedding"]
            if blob is not None and len(blob) == expected_bytes:
                doc_ids.append(int(row["content_id"]))
                blobs.append(bytes(blob))

        if not doc_ids:
            return []

        matrix = np.frombuffer(b"".join(blobs), dtype=np.float16).reshape(len(doc_ids), dim).astype(np.float32)
        scores = matrix @ query_vec

        k = min(limit, len(doc_ids))
        if k < len(doc_ids):
            top_idx = np.argpartition(scores, -k)[-k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]

        return [(doc_ids[int(i)], float(scores[int(i)])) for i in top_idx]

    def retrieve(
        self,
        question: str,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 12,
        candidate_pool: int = 40,
        vector_weight: float = 1.15,
        fts_weight: float = 1.0,
    ) -> tuple[list[RetrievedDoc], list[str]]:
        """Retrieve Top-K relevant documents via hybrid Vector + FTS5 RRF fusion.

        Returns (retrieved_docs, expanded_keywords).
        """
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return [], []

        effective_filters = filters or SearchFilters()
        _, expanded_keywords = extract_rag_keywords(cleaned_q)
        filter_where, filter_params = _build_source_where(
            effective_filters, apply_source_type_filter=True
        )
        pool = max(int(candidate_pool), int(top_k) * 2)

        with db_session(self.db_path, settings=self.settings) as conn:
            vec_hits = self._vector_candidates(
                conn, cleaned_q, filter_where, filter_params, pool, filters=effective_filters
            )
            fts_ids = self._fts_candidates(conn, expanded_keywords, filter_where, filter_params, pool)

            if not vec_hits and not fts_ids:
                return [], expanded_keywords

            rrf_scores: dict[int, float] = {}
            vec_score_map: dict[int, float] = {}
            vec_rank_map: dict[int, int] = {}
            fts_rank_map: dict[int, int] = {}

            for rank, (doc_id, cos_score) in enumerate(vec_hits, start=1):
                vec_score_map[doc_id] = cos_score
                vec_rank_map[doc_id] = rank
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + vector_weight / (self.rrf_k + rank)

            for rank, doc_id in enumerate(fts_ids, start=1):
                fts_rank_map[doc_id] = rank
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + fts_weight / (self.rrf_k + rank)

            sorted_ids = [
                doc_id
                for doc_id, _ in sorted(
                    rrf_scores.items(),
                    key=lambda item: (item[1], vec_score_map.get(item[0], -1.0)),
                    reverse=True,
                )[: max(int(top_k), 1)]
            ]

            placeholders = ", ".join("?" for _ in sorted_ids)
            rows_by_id = {
                int(row["id"]): row
                for row in conn.execute(
                    f"""
                    SELECT
                        id, source_type, source, source_label, published_date, published_at,
                        title, url, summary, clean_content, original_text, categories, metadata
                    FROM contents
                    WHERE id IN ({placeholders})
                    """,
                    sorted_ids,
                ).fetchall()
            }

        terms_tuple = tuple(expanded_keywords)
        docs: list[RetrievedDoc] = []
        for doc_id in sorted_ids:
            row = rows_by_id.get(doc_id)
            if row is None:
                continue
            relevant_text = extract_snippet(
                row["clean_content"],
                original_text=row["original_text"],
                summary=row["summary"],
                terms=terms_tuple,
                window=320,
            )
            docs.append(
                RetrievedDoc(
                    id=doc_id,
                    source_type=row["source_type"],
                    source=row["source"],
                    source_label=row["source_label"],
                    published_date=row["published_date"],
                    published_at=row["published_at"],
                    title=row["title"],
                    url=row["url"],
                    summary=row["summary"],
                    clean_content=row["clean_content"],
                    original_text=row["original_text"],
                    relevant_text=relevant_text,
                    categories=_parse_json_list(row["categories"]),
                    metadata=_parse_json_dict(row["metadata"]),
                    rrf_score=round(rrf_scores[doc_id], 6),
                    vector_score=(
                        round(vec_score_map[doc_id], 4) if doc_id in vec_score_map else None
                    ),
                    fts_rank=fts_rank_map.get(doc_id),
                    vector_rank=vec_rank_map.get(doc_id),
                )
            )

        return docs, expanded_keywords
