"""Hybrid retriever combining float16 embedding cosine similarity and dual-FTS5 BM25 via RRF.

Vector candidates come from the in-memory ``VectorIndexCache`` (I2-1); the per-request SQLite BLOB
scan remains as the fallback when the cache cannot be used (``:memory:`` DB, disabled, load error).

After fusion the candidate pool is re-ranked in two stages before the final ``top_k`` cut:

1. Recency (I1-2): when the question carries time intent ("최근", "latest", the current month, ...) and the
   caller set no explicit date range, each RRF score is multiplied by a gentle publication-age factor.
2. Near-duplicate suppression (I1-3): a thresholded MMR pass defers candidates whose stored embedding is
   nearly identical (cosine >= threshold, published within a few days) to one already selected, so a
   story re-reported by several outlets does not fill most of the slots. Without near-duplicates the
   order is left untouched.

Before stage 2 a relevance floor (I1 follow-up) moves keyword-only candidates whose stored embedding is far less
similar to the question than the weakest vector candidate behind everything else, so a slot freed by a deferred
duplicate is not taken by a hit that only shares a generic word ("수주", "시장") with the question.

Long documents (I1-1 phase 2): when ``content_chunks`` holds chunk vectors of a document's tail, its vector score is
``max(document cosine, best chunk cosine - RAG_CHUNK_SCORE_MARGIN)``, so a report whose relevant part sits after the
embedded head can still become a (single) vector candidate. Without stored chunks nothing changes.
"""

from __future__ import annotations

import re
import json
import logging
import sqlite3
from typing import Any, Final
from pathlib import Path
from datetime import date, datetime, timezone, timedelta
from dataclasses import field, dataclass
from collections.abc import Callable, Sequence

import numpy as np

from app.config import Settings, get_settings
from app.rag.chunks import ChunkBest, ChunkMatch, fuse_chunk_scores, best_chunk_per_doc
from app.rag.embedder import GeminiEmbedder
from app.db.connection import db_session
from app.search.synonyms import parse_search_query
from app.rag.vector_cache import VectorIndexCache
from app.search.repository import (
    SearchFilters,
    extract_snippet,
    _can_use_word_fts,
    _build_source_where,
    _escape_fts_literal,
)

logger = logging.getLogger(__name__)

# Default of retrieve(query_vec=): embed the question here. None already means "no vector, keywords only".
EMBED_QUESTION: Final = object()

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
    # I1-2 time cues: detect_recency_intent() reads them from the raw question, keywords drop them.
    "최신",
    "요새",
    "근래",
    "근황",
    "현재",
    "지금",
    "오늘",
    "어제",
    "금일",
    "금주",
    "금월",
    "이번",
    "지난",
    "이번주",
    "이번달",
    "지난주",
    "지난달",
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
    # I1-2 time cues (see detect_recency_intent()).
    "recently",
    "currently",
    "nowadays",
    "today",
    "yesterday",
    "this",
    "week",
    "month",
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
    # Plain vector + FTS RRF fusion score (unchanged meaning; the recency factor is reported separately).
    rrf_score: float = 0.0
    vector_score: float | None = None
    fts_rank: int | None = None
    vector_rank: int | None = None
    # I1-2: multiplier applied to rrf_score for ranking (None when recency re-ranking did not run).
    recency_factor: float | None = None
    # I1-3: id of the already-selected near-duplicate when this doc only made it in as a deferred filler.
    duplicate_of: int | None = None
    # I1-1 phase 2: the stored chunk whose cosine beat the document embedding (None = document vector or FTS only).
    matched_chunk: ChunkMatch | None = None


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


# ----------------------------------------------------------------------------------------------
# I1-2: recency intent + decay
# ----------------------------------------------------------------------------------------------

# Publication dates are calendar dates in mixed source time zones; "today" is taken in KST, where users are.
_KST = timezone(timedelta(hours=9))

# Relative time cues. Korean cues match as substrings so particles ("최근의", "요즘은") still count.
_KO_RECENCY_RE = re.compile(
    r"최근|최신|요즘|요새|근래|근황|현황|현재|지금|오늘|어제|금일|금주|금월|이번\s*(?:주|달)|지난\s*(?:주|달)"
)
_EN_RECENCY_RE = re.compile(
    r"\b(?:latest|recent|recently|current|currently|nowadays|today|yesterday|right\s+now|"
    r"(?:this|last|past)\s+(?:week|month))\b",
    re.IGNORECASE,
)
# Spaced Korean time phrases whose bare second syllable ("주", "달") would otherwise survive as a keyword
# ("주*" prefix-matches most of the corpus). Particles may follow; "이번 주가" (= stock price) is left alone.
_TIME_PHRASE_KO_RE = re.compile(
    r"(?:이번|지난|금)\s+(?:주|달)(?:에|의|는|은|엔|부터|까지|동안|간)?(?![가-힣])"
)
# Explicit calendar periods count as time intent only when they resolve to the current or just-finished
# period ("12월" asked in December, "4Q26" in Q4 2026). Past periods ("3월", "1Q26") and future ones keep
# pure relevance ranking: boosting the newest documents would work against the question there.
_MONTH_RE = re.compile(r"(?<!\d)(?:(20\d{2})\s*년\s*)?(1[0-2]|0?[1-9])\s*월")
_QUARTER_KO_RE = re.compile(r"(?<!\d)(?:(20\d{2})\s*년\s*)?([1-4])\s*분기")
_QUARTER_EN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:FY)?(?:([1-4])Q|Q([1-4]))(?:\s*'?(20\d{2}|\d{2}))?(?![A-Za-z0-9])", re.IGNORECASE
)
# A period that ended at most this many days ago still reads as "recent".
_RECENT_PERIOD_GRACE_DAYS = 31


def kst_today() -> date:
    """Current calendar date in Korea Standard Time."""
    return datetime.now(_KST).date()


def _resolve_year(raw_year: str | None, period_start_month: int, today: date) -> int:
    if raw_year:
        year = int(raw_year)
        return year + 2000 if year < 100 else year
    # No year: the latest occurrence that has already started ("12월" asked in January = last December).
    return today.year if period_start_month <= today.month else today.year - 1


def _period_is_recent(start: date, end: date, today: date) -> bool:
    return start <= today and (today - end).days <= _RECENT_PERIOD_GRACE_DAYS


def _month_end(year: int, month: int) -> date:
    return date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)


def _explicit_period_cue(question: str, today: date) -> str | None:
    for match in _MONTH_RE.finditer(question):
        month = int(match.group(2))
        year = _resolve_year(match.group(1), month, today)
        if _period_is_recent(date(year, month, 1), _month_end(year, month), today):
            return match.group(0)
    quarter_matches: list[tuple[str, int, str | None]] = [
        (m.group(0), int(m.group(2)), m.group(1)) for m in _QUARTER_KO_RE.finditer(question)
    ]
    quarter_matches += [
        (m.group(0), int(m.group(1) or m.group(2)), m.group(3)) for m in _QUARTER_EN_RE.finditer(question)
    ]
    for text, quarter, raw_year in quarter_matches:
        first_month = quarter * 3 - 2
        year = _resolve_year(raw_year, first_month, today)
        if _period_is_recent(date(year, first_month, 1), _month_end(year, first_month + 2), today):
            return text
    return None


def detect_recency_intent(question: str, *, today: date | None = None) -> str | None:
    """Return the time cue that makes ``question`` ask for recent documents, or None.

    Runs on the raw question, before ``extract_rag_keywords`` drops these cues as stopwords.
    """
    text = question or ""
    for pattern in (_KO_RECENCY_RE, _EN_RECENCY_RE):
        match = pattern.search(text)
        if match:
            return match.group(0)
    return _explicit_period_cue(text, today or kst_today())


def strip_time_phrases(question: str) -> str:
    """Blank out multi-word time phrases before keyword extraction (single-word cues are stopwords)."""
    return _TIME_PHRASE_KO_RE.sub(" ", question or "")


def _parse_iso_date(raw: Any) -> date | None:
    if not isinstance(raw, str) or len(raw) < 10:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def recency_factors(
    published: dict[int, date | None],
    *,
    half_life_days: float,
    weight: float,
    today: date,
    eligible: set[int] | None = None,
) -> dict[int, float]:
    """Score multipliers ``(1 - weight) + weight / (1 + age / half_life)`` in ``[1 - weight, 1]``.

    Ages count from the newest candidate (capped at ``today``), so a stale snapshot or a topic whose latest
    coverage is weeks old still prefers its newest documents instead of flattening every bonus. Future
    dates count as age 0; unknown dates get the floor ``1 - weight``.

    With ``eligible`` only those ids can earn the bonus; the rest get the floor. The retriever passes the
    vector candidates: an FTS-only hit matched a single (often generic) keyword such as "가격", and letting
    the newest of those jump ahead would trade relevance for freshness.
    """
    known = [d for d in published.values() if d is not None]
    if not known:
        return {doc_id: 1.0 for doc_id in published}
    anchor = min(max(known), today)
    floor = 1.0 - weight
    factors: dict[int, float] = {}
    for doc_id, pub in published.items():
        if pub is None or (eligible is not None and doc_id not in eligible):
            factors[doc_id] = floor
            continue
        age = max((anchor - pub).days, 0)
        factors[doc_id] = floor + weight / (1.0 + age / half_life_days)
    return factors


# ----------------------------------------------------------------------------------------------
# I1-3: near-duplicate suppression (thresholded MMR)
# ----------------------------------------------------------------------------------------------


# Normalized titles shorter than this are too generic ("속보", "source:") to identify a reprint.
_MIN_DEDUP_TITLE_CHARS = 8
_TITLE_NORMALIZE_RE = re.compile(r"[^0-9a-z가-힣]+")


def normalize_title(title: str | None) -> str | None:
    """Lower-cased title without emoji, brackets, spaces or punctuation; None when too short to compare."""
    norm = _TITLE_NORMALIZE_RE.sub("", (title or "").lower())
    return norm if len(norm) >= _MIN_DEDUP_TITLE_CHARS else None


def select_diverse(
    ranked_ids: Sequence[int],
    vectors: dict[int, np.ndarray],
    published: dict[int, date | None],
    *,
    top_k: int,
    similarity: float,
    window_days: int,
    titles: dict[int, str | None] | None = None,
    title_similarity: float = 1.0,
) -> tuple[list[int], dict[int, int]]:
    """Greedy MMR with a step redundancy penalty: pick ``top_k`` ids in ranked order, deferring near-duplicates.

    A candidate is a near-duplicate of an already selected doc when their publication dates are at most
    ``window_days`` apart (the date guard keeps recurring same-template posts such as quarterly results or
    daily market wraps apart) and their stored (unit) embeddings have cosine >= ``similarity``, or cosine
    >= ``title_similarity`` with the same ``normalize_title`` of the raw ``titles`` (reposts of one article
    across channels often embed at only 0.90-0.94 because of channel prefixes or trimmed bodies). Deferred
    candidates only fill slots left over once the pool runs out of distinct ones, in their original order.
    Docs without a usable vector are never treated as duplicates, so with no near-duplicates the result is
    exactly ``ranked_ids[:top_k]``.

    Returns ``(selected_ids, duplicate_of)`` where ``duplicate_of`` maps each deferred id that still made it
    into the selection to the selected doc it duplicates.
    """
    k = max(int(top_k), 0)
    if k == 0:
        return [], {}

    # Compare only vectors that share the dominant dimension (mixed-model leftovers are rare).
    dims: dict[int, int] = {}
    for doc_id in ranked_ids:
        vec = vectors.get(doc_id)
        if vec is not None:
            dims[int(vec.shape[0])] = dims.get(int(vec.shape[0]), 0) + 1
    if not dims:
        return list(ranked_ids[:k]), {}
    dim = max(dims, key=lambda d: dims[d])

    # Selected docs that have a comparable vector, kept as a small dense matrix + day ordinals (NaN = unknown).
    sel_matrix = np.empty((k, dim), dtype=np.float32)
    sel_days = np.empty(k, dtype=np.float64)
    sel_ids: list[int] = []
    sel_titles: list[str | None] = []
    raw_titles = titles or {}
    norm_cache: dict[int, str | None] = {}

    def title_of(doc_id: int) -> str | None:  # normalize lazily: only visited candidates need it
        if doc_id not in norm_cache:
            norm_cache[doc_id] = normalize_title(raw_titles.get(doc_id))
        return norm_cache[doc_id]

    selected: list[int] = []
    deferred: list[tuple[int, int]] = []
    for doc_id in ranked_ids:
        if len(selected) >= k:
            break
        vec = vectors.get(doc_id)
        if vec is None or vec.shape[0] != dim:
            selected.append(doc_id)
            continue
        pub = published.get(doc_id)
        day = float(pub.toordinal()) if pub is not None else float("nan")
        n = len(sel_ids)
        if n and day == day:
            # einsum keeps these tiny products off multi-threaded BLAS: right after the full vector scan a
            # pool-wide Gram matmul cost 5-15 ms per request in measurements; this whole loop takes ~0.4 ms.
            sims = np.einsum("ij,j->i", sel_matrix[:n], vec)
            in_window = np.abs(sel_days[:n] - day) <= window_days  # NaN days compare False
            if in_window.any():
                is_dup = sims >= similarity
                title = title_of(doc_id) if raw_titles else None
                if title is not None:
                    same_title = np.fromiter((t == title for t in sel_titles), dtype=bool, count=n)
                    is_dup |= same_title & (sims >= title_similarity)
                is_dup &= in_window
                if is_dup.any():
                    best = int(np.argmax(np.where(is_dup, sims, -np.inf)))
                    deferred.append((doc_id, sel_ids[best]))
                    continue
        sel_matrix[n] = vec
        sel_days[n] = day
        sel_ids.append(doc_id)
        sel_titles.append(title_of(doc_id) if raw_titles else None)
        selected.append(doc_id)

    duplicate_of: dict[int, int] = {}
    for doc_id, dup_of in deferred[: k - len(selected)]:
        selected.append(doc_id)
        duplicate_of[doc_id] = dup_of
    return selected, duplicate_of


# ----------------------------------------------------------------------------------------------
# I1 follow-up: relevance floor for FTS-only candidates
# ----------------------------------------------------------------------------------------------


def below_relevance_floor(
    ranked_ids: Sequence[int],
    vectors: dict[int, np.ndarray],
    query_vec: np.ndarray,
    vector_scores: dict[int, float],
    *,
    margin: float,
) -> set[int]:
    """FTS-only candidates whose stored embedding is far less similar to the question than any vector candidate.

    The reference is the weakest vector candidate's score (the vector top-``pool`` cut). A candidate without a
    vector score (it matched keywords only, often a single generic one such as "수주" or "시장") falls below the
    floor when its stored-embedding cosine to the question is under ``reference - margin``. Vector candidates are
    never affected, and neither are docs without a comparable stored vector (no evidence either way). Uses the
    vectors already loaded for the re-rank, so it costs one small matrix-vector product and no SQL.
    """
    if not vector_scores or query_vec.size == 0:
        return set()
    floor = min(vector_scores.values()) - margin
    dim = int(query_vec.shape[0])
    ids = [
        doc_id
        for doc_id in ranked_ids
        if doc_id not in vector_scores and (vec := vectors.get(doc_id)) is not None and vec.shape[0] == dim
    ]
    if not ids:
        return set()
    # einsum keeps this tiny product off multi-threaded BLAS (see select_diverse).
    matrix = np.stack([vectors[doc_id] for doc_id in ids]).astype(np.float32, copy=False)
    cosines = np.einsum("ij,j->i", matrix, query_vec.astype(np.float32, copy=False))
    return {doc_id for doc_id, cos in zip(ids, cosines.tolist()) if cos < floor}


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
        today_fn: Callable[[], date] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path if db_path is not None else self.settings.db_path
        self.embedder = embedder or GeminiEmbedder(settings=self.settings)
        self.rrf_k = rrf_k
        self.today_fn = today_fn or kst_today
        self.vector_cache = vector_cache or VectorIndexCache(
            self.db_path,
            enabled=cache_enabled,
            busy_timeout_ms=self.settings.sqlite_busy_timeout_ms,
            mmap_size_bytes=self.settings.sqlite_mmap_size_bytes,
            chunks_enabled=self.settings.rag_chunks_enabled,
        )

    def invalidate_cache(self) -> None:
        """Drop the in-memory vector index so the next query reloads it from SQLite."""
        self.vector_cache.invalidate()

    def release_db_handles(self) -> None:
        """Drop the vector index and close its long-lived read-only watcher connection (I5-8).

        Called around a snapshot reload: on tmpfs (Cloud Run /tmp) a DB file replaced by os.replace() keeps its
        memory while any descriptor or mmap still points at it, and the watcher is the only handle that outlives
        a request. The cache stays usable; the next lookup reopens the watcher on the current file.
        """
        self.vector_cache.close()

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

        # I1-4 follow-up: whole-word dictionary terms ("Intel") must not match inside other words ("intelligence");
        # I1 follow-up: excluded forms of dictionary terms ("애플리케이션" for "애플", "dramatically" for "DRAM")
        # do not count either. Local import keeps this track's edit inside this function.
        from app.search.repository import word_prefix_guard, dictionary_term_guard

        # CROSS JOIN keeps the FTS table as the outer loop in both statements: SQLite never reorders the tables of a
        # CROSS JOIN. With a plain JOIN, a filter on exactly one outlet / account / channel plus a date bound is planned
        # with idx_contents_type_source_date as the outer loop, which re-runs the MATCH once per row of that source and
        # period: for a busy source from a few seconds with rarer terms to minutes with common ones ("AI").
        if tri_terms:
            expr = " OR ".join(_escape_fts_literal(t) for t in tri_terms)
            guard = dictionary_term_guard(conn, tri_terms)
            guard_where, guard_params = (f" AND {guard[0]}", guard[1]) if guard else ("", [])
            rows = conn.execute(
                f"""
                SELECT c.id
                FROM contents_fts
                CROSS JOIN contents c ON c.id = contents_fts.rowid
                WHERE contents_fts MATCH ?{guard_where} {extra_where}
                ORDER BY bm25(contents_fts, 10.0, 4.0, 1.5, 1.0) ASC, c.published_date DESC
                LIMIT ?
                """,
                [expr, *guard_params, *filter_params, limit],
            ).fetchall()
            tri_ids = [int(r["id"]) for r in rows]

        if word_terms:
            expr = " OR ".join(f"{_escape_fts_literal(t)}*" for t in word_terms)
            word_guard = word_prefix_guard(conn, word_terms)
            word_where, word_params = (f" AND {word_guard[0]}", word_guard[1]) if word_guard else ("", [])
            rows = conn.execute(
                f"""
                SELECT c.id
                FROM contents_fts_word
                CROSS JOIN contents c ON c.id = contents_fts_word.rowid
                WHERE contents_fts_word MATCH ?{word_where} {extra_where}
                ORDER BY bm25(contents_fts_word, 10.0, 4.0, 1.5, 1.0) ASC, c.published_date DESC
                LIMIT ?
                """,
                [expr, *word_params, *filter_params, limit],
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
    ) -> tuple[list[tuple[int, float]], dict[int, ChunkMatch]]:
        """Top-``limit`` ``(content_id, cosine)`` for the question embedding + the chunks that won their document.

        With ``filters`` the in-memory vector index answers without SQLite I/O; ``filter_where`` /
        ``filter_params`` (the same filters rendered by ``_build_source_where``) drive the SQL fallback.
        With stored chunk vectors (and ``rag_chunks_enabled``) a document scores ``max(doc, chunk - margin)``;
        otherwise the hits are exactly the document-embedding top-``limit`` and the chunk map is empty.
        """
        query_vec = self._embed_question(question)
        if query_vec is None:
            return [], {}
        return self._vector_candidates_for(
            conn, query_vec, filter_where, filter_params, limit, filters=filters
        )

    def _embed_question(self, question: str) -> np.ndarray | None:
        """The question embedding, or None (embedder not configured, API error, empty / zero vector)."""
        if not self.embedder.is_configured():
            return None

        try:
            query_vec = self.embedder.embed_query(question)
        except Exception as exc:
            logger.warning("Query embedding failed; falling back to FTS-only retrieval: %s", exc)
            return None

        if int(query_vec.size) == 0 or float(np.linalg.norm(query_vec)) <= 1e-12:
            return None
        return query_vec

    def embed_questions(self, texts: Sequence[str]) -> list[np.ndarray | None]:
        """Query embeddings of ``texts`` in input order from one API call, for ``retrieve(query_vec=)`` (F1-2).

        An entry is None where ``_embed_question`` would return None; an API error makes all of them None.
        """
        if not texts:
            return []
        if not self.embedder.is_configured():
            return [None] * len(texts)

        try:
            vectors = self.embedder.embed_texts(list(texts), task_type="RETRIEVAL_QUERY")
        except Exception as exc:
            logger.warning("Query embedding failed; falling back to FTS-only retrieval: %s", exc)
            return [None] * len(texts)

        return [None if int(v.size) == 0 or float(np.linalg.norm(v)) <= 1e-12 else v for v in vectors]

    def _vector_candidates_for(
        self,
        conn: Any,
        query_vec: np.ndarray,
        filter_where: list[str],
        filter_params: list[Any],
        limit: int,
        *,
        filters: SearchFilters | None = None,
    ) -> tuple[list[tuple[int, float]], dict[int, ChunkMatch]]:
        """``_vector_candidates`` for an already embedded question."""
        hits: list[tuple[int, float]] | None = None
        if filters is not None:
            hits = self.vector_cache.search(query_vec, filters=filters, limit=limit)
        if hits is None:
            hits = self._sql_vector_candidates(conn, query_vec, filter_where, filter_params, limit)
        if not self.settings.rag_chunks_enabled:
            return hits, {}

        chunk_best: ChunkBest | None = None
        if filters is not None:
            chunk_best = self.vector_cache.search_chunks(query_vec, filters=filters)
        if chunk_best is None:
            chunk_best = self._sql_chunk_best(conn, query_vec, filter_where, filter_params)
        return fuse_chunk_scores(
            hits,
            chunk_best,
            lambda ids: self._doc_scores(conn, query_vec, ids),
            limit=limit,
            margin=self.settings.rag_chunk_score_margin,
        )

    def _sql_chunk_best(
        self,
        conn: Any,
        query_vec: np.ndarray,
        filter_where: list[str],
        filter_params: list[Any],
    ) -> ChunkBest:
        """Uncached path: best stored chunk per filtered document, scanned from content_chunks."""
        dim = int(query_vec.size)
        where_sql = "WHERE " + " AND ".join(["ch.dimensions = ?", *filter_where])
        try:
            rows = conn.execute(
                f"""
                SELECT ch.content_id, ch.chunk_index, ch.char_start, ch.char_end, ch.embedding
                FROM content_chunks ch
                JOIN contents c ON c.id = ch.content_id
                {where_sql}
                ORDER BY ch.content_id, ch.chunk_index
                """,
                [dim, *filter_params],
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):  # database created before I1-1 phase 2 and opened without init_db()
                return ChunkBest.empty()
            raise
        expected_bytes = dim * 2
        valid = [row for row in rows if row["embedding"] is not None and len(row["embedding"]) == expected_bytes]
        if not valid:
            return ChunkBest.empty()
        matrix = np.frombuffer(b"".join(bytes(r["embedding"]) for r in valid), dtype=np.float16)
        scores = matrix.reshape(len(valid), dim).astype(np.float32) @ query_vec
        return best_chunk_per_doc(
            np.fromiter((int(r["content_id"]) for r in valid), dtype=np.int64, count=len(valid)),
            scores,
            np.fromiter((int(r["chunk_index"]) for r in valid), dtype=np.int64, count=len(valid)),
            np.fromiter((int(r["char_start"]) for r in valid), dtype=np.int64, count=len(valid)),
            np.fromiter((int(r["char_end"]) for r in valid), dtype=np.int64, count=len(valid)),
        )

    def _doc_scores(self, conn: Any, query_vec: np.ndarray, ids: Sequence[int]) -> dict[int, float]:
        """Document-embedding cosine of ``ids`` (chunk-only candidates) from stored vectors, no API call."""
        if not ids:
            return {}
        dim = int(query_vec.size)
        vectors = self._candidate_vectors(conn, ids)
        return {doc_id: float(vec @ query_vec) for doc_id, vec in vectors.items() if vec.shape[0] == dim}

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

    def _candidate_meta(
        self, conn: Any, ids: Sequence[int]
    ) -> tuple[dict[int, date | None], dict[int, str | None]]:
        """Publication dates and raw titles of the whole candidate pool (one keyed lookup)."""
        placeholders = ", ".join("?" for _ in ids)
        rows = conn.execute(
            f"SELECT id, published_date, title FROM contents WHERE id IN ({placeholders})", list(ids)
        ).fetchall()
        dates = {int(row["id"]): _parse_iso_date(row["published_date"]) for row in rows}
        titles = {int(row["id"]): row["title"] for row in rows}
        return {doc_id: dates.get(doc_id) for doc_id in ids}, titles

    def _candidate_vectors(self, conn: Any, ids: Sequence[int]) -> dict[int, np.ndarray]:
        """Stored embeddings of the candidate pool: in-memory index first, else a small keyed SQL read."""
        try:
            cached = self.vector_cache.get_vectors(ids)
        except Exception as exc:  # the cache is an optimisation; never fail retrieval over it
            logger.warning("Vector cache lookup failed; reading candidate embeddings from SQLite: %s", exc)
            cached = None
        if cached is not None:
            return cached
        placeholders = ", ".join("?" for _ in ids)
        rows = conn.execute(
            f"""
            SELECT content_id, dimensions, embedding
            FROM content_embeddings
            WHERE content_id IN ({placeholders})
            """,
            list(ids),
        ).fetchall()
        vectors: dict[int, np.ndarray] = {}
        for row in rows:
            blob, dim = row["embedding"], int(row["dimensions"] or 0)
            if blob is not None and dim > 0 and len(blob) == dim * 2:
                vectors[int(row["content_id"])] = np.frombuffer(bytes(blob), dtype=np.float16).astype(np.float32)
        return vectors

    def retrieve(
        self,
        question: str,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 12,
        candidate_pool: int = 40,
        vector_weight: float = 1.15,
        fts_weight: float = 1.0,
        recency: bool | None = None,
        dedup: bool | None = None,
        relevance_floor: bool | None = None,
        query_vec: Any = EMBED_QUESTION,
    ) -> tuple[list[RetrievedDoc], list[str]]:
        """Retrieve Top-K relevant documents via hybrid Vector + FTS5 RRF fusion.

        ``recency`` / ``dedup`` / ``relevance_floor`` override the ``RAG_RECENCY_ENABLED`` / ``RAG_DEDUP_ENABLED`` /
        ``RAG_RELEVANCE_FLOOR_ENABLED`` settings for this call (None = use settings). Recency additionally requires
        time intent in the question and no explicit ``date_from`` / ``date_to`` filter: an explicit range is the
        user's own time scope. The relevance floor needs a question embedding and at least one vector candidate; it
        never shrinks the result below ``top_k`` while the pool has enough candidates.

        ``query_vec`` replaces the question embedding with one from ``embed_questions`` (F1-2: no API call here);
        None searches by keywords only.

        Returns (retrieved_docs, expanded_keywords).
        """
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return [], []

        effective_filters = filters or SearchFilters()
        settings = self.settings
        recency_on = settings.rag_recency_enabled if recency is None else recency
        dedup_on = settings.rag_dedup_enabled if dedup is None else dedup
        floor_enabled = settings.rag_relevance_floor_enabled if relevance_floor is None else relevance_floor
        today = self.today_fn()
        # Detect time intent on the raw question: extract_rag_keywords() drops these cues as stopwords.
        recency_cue = (
            detect_recency_intent(cleaned_q, today=today)
            if recency_on
            and settings.rag_recency_weight > 0
            and not (effective_filters.date_from or effective_filters.date_to)
            else None
        )
        _, expanded_keywords = extract_rag_keywords(strip_time_phrases(cleaned_q))
        filter_where, filter_params = _build_source_where(
            effective_filters, apply_source_type_filter=True
        )
        pool = max(int(candidate_pool), int(top_k) * 2)

        with db_session(self.db_path, settings=self.settings) as conn:
            if query_vec is EMBED_QUESTION:
                query_vec = self._embed_question(cleaned_q)
            vec_hits, chunk_matches = (
                self._vector_candidates_for(
                    conn, query_vec, filter_where, filter_params, pool, filters=effective_filters
                )
                if query_vec is not None
                else ([], {})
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

            limit = max(int(top_k), 1)
            pool_ids = list(rrf_scores)
            published: dict[int, date | None] = {}
            titles: dict[int, str | None] = {}
            if recency_cue is not None or dedup_on:
                published, titles = self._candidate_meta(conn, pool_ids)

            factors: dict[int, float] = {}
            if recency_cue is not None:
                factors = recency_factors(
                    published,
                    half_life_days=settings.rag_recency_half_life_days,
                    weight=settings.rag_recency_weight,
                    today=today,
                    # FTS-only hits earn no freshness credit while vector evidence exists (FTS-only mode: all do).
                    eligible=set(vec_score_map) if vec_score_map else None,
                )
            ranked_ids = [
                doc_id
                for doc_id, _ in sorted(
                    rrf_scores.items(),
                    key=lambda item: (item[1] * factors.get(item[0], 1.0), vec_score_map.get(item[0], -1.0)),
                    reverse=True,
                )
            ]

            # Stored vectors of the pool, shared by the relevance floor and near-duplicate suppression.
            floor_on = (
                floor_enabled and query_vec is not None and bool(vec_score_map) and len(ranked_ids) > limit
            )
            pool_vectors: dict[int, np.ndarray] | None = (
                self._candidate_vectors(conn, ranked_ids)
                if floor_on or (dedup_on and len(ranked_ids) > 1)
                else None
            )

            # I1 follow-up: keyword-only hits far below the vector candidates' relevance only fill leftover slots.
            low_relevance: set[int] = set()
            if floor_on and pool_vectors is not None and query_vec is not None:
                low_relevance = below_relevance_floor(
                    ranked_ids,
                    pool_vectors,
                    query_vec,
                    vec_score_map,
                    margin=settings.rag_relevance_floor_margin,
                )
            primary_ids = [doc_id for doc_id in ranked_ids if doc_id not in low_relevance]

            duplicate_of: dict[int, int] = {}
            if dedup_on and len(ranked_ids) > 1 and pool_vectors is not None:
                sorted_ids, duplicate_of = select_diverse(
                    primary_ids,
                    pool_vectors,
                    published,
                    top_k=limit,
                    similarity=settings.rag_dedup_similarity,
                    window_days=settings.rag_dedup_window_days,
                    titles=titles,
                    title_similarity=settings.rag_dedup_title_similarity,
                )
            else:
                sorted_ids = primary_ids[:limit]
            if low_relevance and len(sorted_ids) < limit:
                sorted_ids += [doc_id for doc_id in ranked_ids if doc_id in low_relevance][: limit - len(sorted_ids)]
            if recency_cue is not None or duplicate_of or low_relevance:
                logger.debug(
                    "RAG re-rank: recency_cue=%r deferred_duplicates=%d below_relevance_floor=%d pool=%d",
                    recency_cue,
                    len(duplicate_of),
                    len(low_relevance),
                    len(ranked_ids),
                )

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
            docs.append(
                _row_to_doc(
                    row,
                    terms_tuple,
                    chunk_matches.get(doc_id),
                    rrf_score=round(rrf_scores[doc_id], 6),
                    vector_score=(
                        round(vec_score_map[doc_id], 4) if doc_id in vec_score_map else None
                    ),
                    fts_rank=fts_rank_map.get(doc_id),
                    vector_rank=vec_rank_map.get(doc_id),
                    recency_factor=(round(factors[doc_id], 4) if doc_id in factors else None),
                    duplicate_of=duplicate_of.get(doc_id),
                )
            )

        return docs, expanded_keywords

    def fetch_docs(self, ids: Sequence[int], keywords: Sequence[str]) -> dict[int, RetrievedDoc]:
        """Load documents by id (F1-1 follow-up turns: the conversation's earlier references), one query.

        Ids that no longer exist in ``contents`` are simply absent from the result. ``relevant_text`` is the snippet
        around ``keywords``; score fields stay at their defaults. An empty id list does not open the DB.
        """
        unique_ids = list(dict.fromkeys(int(doc_id) for doc_id in ids))
        if not unique_ids:
            return {}
        placeholders = ", ".join("?" for _ in unique_ids)
        with db_session(self.db_path, settings=self.settings) as conn:
            rows = conn.execute(
                f"""
                SELECT
                    {_DOC_COLUMNS}
                FROM contents
                WHERE id IN ({placeholders})
                """,
                unique_ids,
            ).fetchall()
        terms = tuple(keywords)
        return {int(row["id"]): _row_to_doc(row, terms, None) for row in rows}


_DOC_COLUMNS = (
    "id, source_type, source, source_label, published_date, published_at, "
    "title, url, summary, clean_content, original_text, categories, metadata"
)


def _row_to_doc(row: Any, terms: tuple[str, ...], chunk: ChunkMatch | None, **scores: Any) -> RetrievedDoc:
    """Build a RetrievedDoc from a ``contents`` row; ``relevant_text`` shows the matched chunk when there is one."""
    if chunk is not None:
        # The passage that matched the question, not the document head.
        snippet = extract_snippet((row["clean_content"] or "")[chunk.char_start : chunk.char_end], terms=terms, window=320)
        relevant_text = snippet if snippet.startswith("...") else f"...{snippet}"
    else:
        relevant_text = extract_snippet(
            row["clean_content"],
            original_text=row["original_text"],
            summary=row["summary"],
            terms=terms,
            window=320,
        )
    return RetrievedDoc(
        id=int(row["id"]),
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
        matched_chunk=chunk,
        **scores,
    )
