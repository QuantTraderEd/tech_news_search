"""Long-document chunk embeddings for hybrid RAG retrieval (I1-1 phase 2, ``content_chunks``).

The document embedding (``build_embedding_text``) only sees ``clean_content[:1500]``, so the tail of a long
report never takes part in vector search. For documents longer than ``CHUNK_MIN_DOC_CHARS`` this module splits
the part after the embedded head into line/sentence-aligned chunks, embeds each chunk once and stores the vectors
in ``content_chunks`` (offsets into ``clean_content`` + 768-dim float16 BLOB, no duplicated text).

Retrieval scores a document as ``max(document cosine, best chunk cosine - margin)`` (``fuse_chunk_scores``), so a
document stays one candidate however many chunks it has. A document that got in through a chunk carries the chunk
span to the prompt builder.

Cost control: nothing here runs on import, deploy or request. Chunk embeddings are generated only by
``embed_pending_chunks()``: the CLI (``python -m app.rag.chunks --execute``) or a sync with ``embed=true`` while
``RAG_CHUNK_EMBED_ON_SYNC=true``. Without ``--execute`` the CLI only prints the backfill plan (no API call).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import math
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

import numpy as np

from app.config import Settings, get_settings
from app.db.connection import db_session, init_db
from app.rag.embedder import EmbeddingRateLimitError, pack_embedding

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------
# Chunk geometry (code constants on purpose: changing any of them changes CHUNKER_VERSION and therefore every
# chunk hash, i.e. a paid re-embedding of all chunks on the next explicit run; see the I1-1 phase 2 plan §4).
# ----------------------------------------------------------------------------------------------

# Only documents whose stripped clean_content is longer than this get chunks.
CHUNK_MIN_DOC_CHARS = 2000
# build_embedding_text() keeps clean_content[:1500]: the document vector already covers that head.
HEAD_EMBEDDED_CHARS = 1500
# Chunks aim for this many characters and never exceed CHUNK_MAX_CHARS, so a chunk fits the prompt window that is
# left next to the 230~350-char head in the 1,100-char body budget (750~870 chars, see excerpt.py).
CHUNK_TARGET_CHARS = 600
CHUNK_MAX_CHARS = 750
# Trailing lines of a chunk (at most this many characters) are repeated at the start of the next one, and the
# first chunk starts this far before HEAD_EMBEDDED_CHARS, so a sentence cut at a boundary is seen whole once.
CHUNK_OVERLAP_CHARS = 120
# A remainder shorter than this is folded into the previous chunk when it still fits CHUNK_MAX_CHARS.
CHUNK_MIN_TAIL_CHARS = 150
# Upper bound per document (covers ~20K chars; only 2 of 56,256 documents are longer).
MAX_CHUNKS_PER_DOC = 32
CHUNKER_VERSION = (
    f"c1:{CHUNK_MIN_DOC_CHARS}:{HEAD_EMBEDDED_CHARS}:{CHUNK_TARGET_CHARS}:{CHUNK_MAX_CHARS}:"
    f"{CHUNK_OVERLAP_CHARS}:{CHUNK_MIN_TAIL_CHARS}:{MAX_CHUNKS_PER_DOC}"
)

# Rough on-disk size of one content_chunks row (1,536-byte float16 vector + keys/hash/model/timestamp).
APPROX_ROW_BYTES = 1700

_LINE_RE = re.compile(r"[^\n]+")
_SENTENCE_END_RE = re.compile(r"[.!?。]\s+")


# ----------------------------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------------------------


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _hard_split(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Split [start, end) into pieces of at most ``max_chars`` at the last whitespace (else a hard cut)."""
    pieces: list[tuple[int, int]] = []
    while end - start > max_chars:
        cut = start + max_chars
        ws = max(text.rfind(" ", start + max_chars // 2, cut), text.rfind("\t", start + max_chars // 2, cut))
        if ws > start:
            cut = ws
        s, e = _trim(text, start, cut)
        if e > s:
            pieces.append((s, e))
        start = cut
    s, e = _trim(text, start, end)
    if e > s:
        pieces.append((s, e))
    return pieces


def _units(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Non-blank lines as (start, end) spans; lines longer than ``max_chars`` are split at sentence ends."""
    units: list[tuple[int, int]] = []
    for line in _LINE_RE.finditer(text):
        start, end = _trim(text, line.start(), line.end())
        if end <= start:
            continue
        if end - start <= max_chars:
            units.append((start, end))
            continue
        piece_start = start
        for m in _SENTENCE_END_RE.finditer(text, start, end):
            if m.end() - piece_start >= CHUNK_TARGET_CHARS // 2:
                units.extend(_hard_split(text, piece_start, m.start() + 1, max_chars))
                piece_start = m.end()
        units.extend(_hard_split(text, piece_start, end, max_chars))
    return units


def chunk_spans(text: str | None) -> list[tuple[int, int]]:
    """Chunk ``(start, end)`` offsets into ``text`` (the raw clean_content) covering the part after the embedded head.

    Empty unless ``is_chunk_eligible(text)``. Chunks are packed from whole lines (long lines split at sentence ends,
    then at whitespace), aim at ``CHUNK_TARGET_CHARS``, never exceed ``CHUNK_MAX_CHARS`` and overlap by the trailing
    lines that fit in ``CHUNK_OVERLAP_CHARS``. At most ``MAX_CHUNKS_PER_DOC`` chunks are returned.
    """
    raw = text or ""
    if not is_chunk_eligible(raw):
        return []
    units = _units(raw, CHUNK_MAX_CHARS)
    first_offset = HEAD_EMBEDDED_CHARS - CHUNK_OVERLAP_CHARS + (len(raw) - len(raw.lstrip()))
    i = next((k for k, (_, end) in enumerate(units) if end > first_offset), len(units))

    spans: list[tuple[int, int]] = []
    while i < len(units) and len(spans) < MAX_CHUNKS_PER_DOC:
        start, end = units[i]
        j = i + 1
        while j < len(units) and end - start < CHUNK_TARGET_CHARS and units[j][1] - start <= CHUNK_MAX_CHARS:
            end = units[j][1]
            j += 1
        last_end = units[-1][1]
        if j < len(units) and last_end - end < CHUNK_MIN_TAIL_CHARS and last_end - start <= CHUNK_MAX_CHARS:
            end, j = last_end, len(units)
        spans.append((start, end))
        if j >= len(units):
            break
        # Step back over trailing units that fit in the overlap, but always advance past unit i and keep room for
        # unit j in the next chunk (otherwise it would only repeat the overlap).
        k = j
        while (
            k - 1 > i
            and end - units[k - 1][0] <= CHUNK_OVERLAP_CHARS
            and units[j][1] - units[k - 1][0] <= CHUNK_MAX_CHARS
        ):
            k -= 1
        i = k
    return spans


def is_chunk_eligible(clean_content: str | None) -> bool:
    return len((clean_content or "").strip()) > CHUNK_MIN_DOC_CHARS


def compute_chunk_hash(*, title: str | None, clean_content: str | None) -> str:
    """Change-detection hash stored with every chunk row of a document (label-independent, like I2-4)."""
    payload = "\x1f".join((CHUNKER_VERSION, (title or "").strip(), clean_content or ""))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_chunk_embedding_text(*, source_label: str, title: str, chunk_text: str) -> str:
    """Embedding input of one chunk: same ``[label]`` + title prefix as the document text, then the chunk."""
    parts: list[str] = []
    if source_label:
        parts.append(f"[{source_label}]")
    if title and title.strip():
        parts.append(title.strip())
    parts.append(chunk_text.strip())
    return "\n".join(parts)


# ----------------------------------------------------------------------------------------------
# Retrieval-side helpers (shared by the in-memory index and the SQL fallback)
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkMatch:
    """Best-scoring chunk of one document for a query vector."""

    content_id: int
    chunk_index: int
    char_start: int
    char_end: int
    score: float


class ChunkBest:
    """Best chunk of every scored document as parallel arrays sorted by content_id (no per-document objects).

    A query scores ~3K chunked documents; only the handful that can reach the candidate pool are turned into
    ``ChunkMatch`` objects (building all of them cost ~40 ms per query in measurements).
    """

    __slots__ = ("content_ids", "scores", "chunk_indexes", "starts", "ends")

    def __init__(
        self,
        content_ids: np.ndarray,
        scores: np.ndarray,
        chunk_indexes: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
    ) -> None:
        self.content_ids = np.asarray(content_ids, dtype=np.int64)
        self.scores = np.asarray(scores, dtype=np.float64)
        self.chunk_indexes = np.asarray(chunk_indexes, dtype=np.int64)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.ends = np.asarray(ends, dtype=np.int64)

    @classmethod
    def empty(cls) -> ChunkBest:
        z = np.zeros(0, dtype=np.int64)
        return cls(z, np.zeros(0), z, z, z)

    @classmethod
    def from_matches(cls, matches: Iterable[ChunkMatch]) -> ChunkBest:
        ordered = sorted(matches, key=lambda m: m.content_id)
        return cls(
            np.array([m.content_id for m in ordered], dtype=np.int64),
            np.array([m.score for m in ordered], dtype=np.float64),
            np.array([m.chunk_index for m in ordered], dtype=np.int64),
            np.array([m.char_start for m in ordered], dtype=np.int64),
            np.array([m.char_end for m in ordered], dtype=np.int64),
        )

    def __len__(self) -> int:
        return int(self.content_ids.shape[0])

    def positions(self, content_ids: Sequence[int]) -> np.ndarray:
        """Row of each content_id (-1 when the document has no scored chunk)."""
        wanted = np.asarray(list(content_ids), dtype=np.int64)
        if wanted.size == 0 or len(self) == 0:
            return np.full(wanted.shape[0], -1, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self.content_ids, wanted), len(self) - 1)
        return np.where(self.content_ids[pos] == wanted, pos, -1)

    def match_at(self, row: int) -> ChunkMatch:
        return ChunkMatch(
            content_id=int(self.content_ids[row]),
            chunk_index=int(self.chunk_indexes[row]),
            char_start=int(self.starts[row]),
            char_end=int(self.ends[row]),
            score=float(self.scores[row]),
        )

    def to_dict(self) -> dict[int, ChunkMatch]:
        return {int(self.content_ids[r]): self.match_at(r) for r in range(len(self))}


def best_chunk_per_doc(
    content_ids: np.ndarray,
    scores: np.ndarray,
    chunk_indexes: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> ChunkBest:
    """Highest-scoring chunk per content_id (ties keep the lower chunk_index when rows come in chunk order)."""
    n = int(scores.shape[0])
    if n == 0:
        return ChunkBest.empty()
    order = np.lexsort((-scores, content_ids))  # primary: content_id, secondary: score descending (stable)
    sorted_ids = content_ids[order]
    first = np.ones(n, dtype=bool)
    first[1:] = sorted_ids[1:] != sorted_ids[:-1]
    picks = order[first]
    return ChunkBest(content_ids[picks], scores[picks], chunk_indexes[picks], starts[picks], ends[picks])


def fuse_chunk_scores(
    doc_hits: Sequence[tuple[int, float]],
    chunk_best: ChunkBest,
    doc_scores: Callable[[list[int]], dict[int, float]],
    *,
    limit: int,
    margin: float = 0.0,
) -> tuple[list[tuple[int, float]], dict[int, ChunkMatch]]:
    """Merge document hits with per-document best chunks: ``score = max(doc cosine, chunk cosine - margin)``.

    ``doc_hits`` must be the exact document top-``limit`` (descending) among the filtered documents and
    ``chunk_best`` the best chunk of every filtered chunked document. Any document of the fused top-``limit`` then
    sits in ``doc_hits`` or in the chunk top-``limit``, so the head of the result is exact; ``doc_scores`` supplies
    the document cosine of chunk-only candidates (missing -> chunk score only). The sort is stable, so without chunk
    wins the order of ``doc_hits`` is kept.

    The result is the fused top-``limit`` followed by the ``doc_hits`` that fell below that cut (still in fused
    order), so every chunk-only entrant widens the candidate pool by one instead of pushing a document hit out of
    it: a pushed-out document would lose its whole vector rank in the RRF fusion although nothing about it changed.
    The result therefore holds between ``limit`` and ``2 * limit`` documents. Returns ``(hits, winners)`` where
    ``winners`` maps each returned document whose chunk beat its document score to that chunk.
    """
    if len(chunk_best) == 0:
        return list(doc_hits), {}
    k = max(int(limit), 0)
    effective = chunk_best.scores - margin
    if k < len(chunk_best):
        cand = np.argpartition(-effective, k - 1)[:k] if k > 0 else np.zeros(0, dtype=np.int64)
    else:
        cand = np.arange(len(chunk_best))
    cand = cand[np.lexsort((chunk_best.content_ids[cand], -effective[cand]))]  # score desc, then id
    doc_map = dict(doc_hits)
    missing = [int(chunk_best.content_ids[r]) for r in cand if int(chunk_best.content_ids[r]) not in doc_map]
    extra = doc_scores(missing) if missing else {}

    order = [d for d, _ in doc_hits] + missing
    rows = chunk_best.positions(order)
    fused: list[tuple[int, float, int]] = []  # (doc_id, score, winning chunk row or -1)
    for doc_id, row in zip(order, rows.tolist()):
        doc_score = doc_map.get(doc_id, extra.get(doc_id, -math.inf))
        if row >= 0 and float(effective[row]) > doc_score:
            fused.append((doc_id, float(effective[row]), row))
        else:
            fused.append((doc_id, doc_score, -1))
    fused.sort(key=lambda item: -item[1])
    top = [item for item in fused[:k] if item[1] > -math.inf]
    top += [item for item in fused[k:] if item[0] in doc_map]  # document hits below the cut stay in the pool
    winners = {doc_id: chunk_best.match_at(row) for doc_id, _, row in top if row >= 0}
    return [(doc_id, score) for doc_id, score, _ in top], winners


# ----------------------------------------------------------------------------------------------
# Incremental chunk embedding (explicit runs only)
# ----------------------------------------------------------------------------------------------


class ChunkTextEmbedder(Protocol):
    def is_configured(self) -> bool: ...

    def embed_texts(
        self, texts: list[str], *, task_type: str = ..., max_wait_seconds: float | None = ...
    ) -> list[np.ndarray]: ...


@dataclass
class ChunkEmbedStats:
    """Metrics of one ``embed_pending_chunks`` pass (fields mirror ``EmbedStats`` paging semantics)."""

    model: str
    dimensions: int
    eligible_docs: int = 0
    candidate_docs: int = 0
    candidate_chunks: int = 0
    embedded_docs: int = 0
    embedded_chunks: int = 0
    skipped_unchanged_docs: int = 0
    skipped_changed_docs: int = 0  # content changed while its chunks were being embedded (picked up next run)
    removed_rows: int = 0  # stale rows deleted without any API call (doc shrank / orphaned)
    api_calls: int = 0
    elapsed_ms: float = 0.0
    error: str | None = None
    has_more: bool = False
    remaining_docs: int = 0
    remaining_chunks: int = 0
    retry_after_sec: float | None = None
    stopped_reason: str = "completed"


@dataclass
class ChunkPlan:
    """Read-only backfill estimate (no API call)."""

    model: str
    dimensions: int
    batch_size: int
    eligible_docs: int = 0
    up_to_date_docs: int = 0
    pending_docs: int = 0
    pending_chunks: int = 0
    pending_input_chars: int = 0
    estimated_api_calls: int = 0
    stale_rows: int = 0
    stored_chunks: int = 0
    estimated_new_bytes: int = 0
    by_source_type: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class _PendingDoc:
    content_id: int
    source_type: str
    source_label: str
    title: str
    clean_content: str
    chunk_hash: str
    spans: list[tuple[int, int]]


_CANDIDATE_SQL = """
SELECT
    c.id, c.source_type, c.source_label, c.title, c.clean_content,
    s.n AS stored_n, s.h_min, s.h_max, s.ok AS stored_ok
FROM contents c
LEFT JOIN (
    SELECT content_id, COUNT(*) AS n, MIN(chunk_hash) AS h_min, MAX(chunk_hash) AS h_max,
           SUM(model = ? AND dimensions = ?) AS ok
    FROM content_chunks
    GROUP BY content_id
) s ON s.content_id = c.id
WHERE (LENGTH(c.clean_content) > ? OR s.content_id IS NOT NULL) {scope}
ORDER BY c.published_date DESC, c.id DESC
"""


def _scan_candidates(
    conn: Any, *, model: str, dim: int, scoped_type: str | None
) -> tuple[list[_PendingDoc], list[int], int, int]:
    """Return (pending docs newest first, ids whose rows are stale, eligible count, up-to-date count)."""
    params: list[Any] = [model, dim, CHUNK_MIN_DOC_CHARS]
    scope = ""
    if scoped_type:
        scope = "AND c.source_type = ?"
        params.append(scoped_type)
    pending: list[_PendingDoc] = []
    stale: list[int] = []
    eligible = up_to_date = 0
    for row in conn.execute(_CANDIDATE_SQL.format(scope=scope), params):
        content = row["clean_content"] or ""
        spans = chunk_spans(content)
        stored_n = int(row["stored_n"] or 0)
        if not spans:
            if stored_n:
                stale.append(int(row["id"]))
            continue
        eligible += 1
        chunk_hash = compute_chunk_hash(title=row["title"], clean_content=content)
        if (
            stored_n == len(spans)
            and row["h_min"] == chunk_hash
            and row["h_max"] == chunk_hash
            and int(row["stored_ok"] or 0) == stored_n
        ):
            up_to_date += 1
            continue
        pending.append(
            _PendingDoc(
                content_id=int(row["id"]),
                source_type=row["source_type"],
                source_label=row["source_label"] or "",
                title=row["title"] or "",
                clean_content=content,
                chunk_hash=chunk_hash,
                spans=spans,
            )
        )
    return pending, stale, eligible, up_to_date


def _delete_stale(conn: Any, stale_ids: Iterable[int]) -> int:
    removed = 0
    ids = list(stale_ids)
    for idx in range(0, len(ids), 500):
        part = ids[idx : idx + 500]
        placeholders = ", ".join("?" for _ in part)
        cur = conn.execute(f"DELETE FROM content_chunks WHERE content_id IN ({placeholders})", part)
        removed += max(cur.rowcount, 0)
    # Rows whose document vanished while foreign keys were off (ON DELETE CASCADE covers the normal path).
    removed += max(
        conn.execute("DELETE FROM content_chunks WHERE content_id NOT IN (SELECT id FROM contents)").rowcount, 0
    )
    return removed


def _texts(doc: _PendingDoc) -> list[str]:
    return [
        build_chunk_embedding_text(source_label=doc.source_label, title=doc.title, chunk_text=doc.clean_content[s:e])
        for s, e in doc.spans
    ]


def _group_docs(docs: Sequence[_PendingDoc], batch_size: int) -> list[list[_PendingDoc]]:
    """Whole documents per group, at most ``batch_size`` chunks each (a larger document forms its own group)."""
    groups: list[list[_PendingDoc]] = []
    current: list[_PendingDoc] = []
    count = 0
    for doc in docs:
        n = len(doc.spans)
        if current and count + n > batch_size:
            groups.append(current)
            current, count = [], 0
        current.append(doc)
        count += n
    if current:
        groups.append(current)
    return groups


def _api_calls_for(groups: Sequence[Sequence[_PendingDoc]], batch_size: int) -> int:
    return sum(math.ceil(sum(len(d.spans) for d in group) / batch_size) for group in groups)


def plan_pending_chunks(
    settings: Settings | None = None,
    db_path: Path | str | None = None,
    *,
    batch_size: int = 50,
    source_type: str | None = None,
) -> ChunkPlan:
    """Count what ``embed_pending_chunks`` would embed, read-only and without any API call."""
    cfg = settings or get_settings()
    target_db = db_path if db_path is not None else cfg.db_path
    batch_sz = max(1, min(int(batch_size), 100))
    plan = ChunkPlan(model=cfg.gemini_embedding_model, dimensions=cfg.gemini_embedding_dim, batch_size=batch_sz)
    scoped_type = source_type if (source_type and source_type != "all") else None
    with db_session(target_db, settings=cfg, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'content_chunks'"
        ).fetchone()
        if has_table is None:
            # Pre-I1-1-phase-2 database: every eligible document is pending (init_db() adds the table).
            conn.execute(
                "CREATE TEMP TABLE content_chunks (content_id INTEGER, chunk_hash TEXT, model TEXT, dimensions INTEGER)"
            )
        pending, stale, plan.eligible_docs, plan.up_to_date_docs = _scan_candidates(
            conn, model=plan.model, dim=plan.dimensions, scoped_type=scoped_type
        )
        plan.stored_chunks = int(conn.execute("SELECT COUNT(*) FROM content_chunks").fetchone()[0])
        if stale:
            placeholders = ", ".join("?" for _ in stale)
            stale_sql = f"SELECT COUNT(*) FROM content_chunks WHERE content_id IN ({placeholders})"
            plan.stale_rows = int(conn.execute(stale_sql, stale).fetchone()[0])
    plan.pending_docs = len(pending)
    plan.pending_chunks = sum(len(d.spans) for d in pending)
    plan.pending_input_chars = sum(len(t) for d in pending for t in _texts(d))
    plan.estimated_api_calls = _api_calls_for(_group_docs(pending, batch_sz), batch_sz)
    plan.estimated_new_bytes = plan.pending_chunks * APPROX_ROW_BYTES
    for doc in pending:
        bucket = plan.by_source_type.setdefault(doc.source_type, {"docs": 0, "chunks": 0})
        bucket["docs"] += 1
        bucket["chunks"] += len(doc.spans)
    return plan


def embed_pending_chunks(
    embedder: ChunkTextEmbedder,
    settings: Settings | None = None,
    db_path: Path | str | None = None,
    *,
    batch_size: int = 50,
    max_chunks: int | None = None,
    source_type: str | None = None,
    time_budget_sec: float | None = None,
    fail_fast_on_rate_limit: bool = False,
    clock: Callable[[], float] = time.perf_counter,
) -> ChunkEmbedStats:
    """Embed chunks of new/changed long documents (newest first), committing whole documents per batch.

    Mirrors ``GeminiEmbedder.embed_pending``: resumable (committed documents are skipped next time by their chunk
    hash), ``max_chunks`` caps the chunks embedded in this pass (the first document always fits), ``time_budget_sec``
    stops between batches, and with ``fail_fast_on_rate_limit`` a 429 returns ``retry_after_sec`` instead of sleeping.
    Stale rows (documents that shrank below the threshold, orphans) are removed first without any API call.
    """
    cfg = settings or get_settings()
    started = clock()
    target_db = db_path if db_path is not None else cfg.db_path
    init_db(target_db, settings=cfg)
    model, dim = cfg.gemini_embedding_model, cfg.gemini_embedding_dim
    stats = ChunkEmbedStats(model=model, dimensions=dim)

    def _finish() -> ChunkEmbedStats:
        stats.elapsed_ms = round((clock() - started) * 1000.0, 2)
        return stats

    if not embedder.is_configured():
        stats.error = "GEMINI_API_KEY is not configured; skipped chunk embedding."
        stats.stopped_reason = "error"
        return _finish()

    batch_sz = max(1, min(int(batch_size), 100))
    scoped_type = source_type if (source_type and source_type != "all") else None
    with db_session(target_db, settings=cfg, commit=False) as conn:
        pending, stale, stats.eligible_docs, stats.skipped_unchanged_docs = _scan_candidates(
            conn, model=model, dim=dim, scoped_type=scoped_type
        )
        with conn:
            stats.removed_rows = _delete_stale(conn, stale)
        stats.candidate_docs = len(pending)
        stats.candidate_chunks = sum(len(d.spans) for d in pending)

        selected: list[_PendingDoc] = []
        budget_chunks = 0
        for doc in pending:
            if max_chunks is not None and selected and budget_chunks + len(doc.spans) > max_chunks:
                break
            selected.append(doc)
            budget_chunks += len(doc.spans)
        if len(selected) < len(pending):
            stats.stopped_reason = "max_chunks"

        max_wait = 0.0 if fail_fast_on_rate_limit else None
        for group_no, group in enumerate(_group_docs(selected, batch_sz)):
            if group_no > 0 and time_budget_sec is not None and (clock() - started) >= time_budget_sec:
                stats.stopped_reason = "time_budget"
                break
            texts = [text for doc in group for text in _texts(doc)]
            vectors: list[np.ndarray] = []
            try:
                for offset in range(0, len(texts), batch_sz):
                    stats.api_calls += 1
                    vectors.extend(
                        embedder.embed_texts(
                            texts[offset : offset + batch_sz],
                            task_type="RETRIEVAL_DOCUMENT",
                            max_wait_seconds=max_wait,
                        )
                    )
                if len(vectors) != len(texts):
                    raise RuntimeError(f"chunk embedding count mismatch: sent {len(texts)}, got {len(vectors)}")
            except EmbeddingRateLimitError as exc:
                stats.retry_after_sec = round(exc.retry_after_sec, 1)
                stats.stopped_reason = "rate_limited"
                logger.info(
                    "Rate limit (429) during chunk embedding; pausing for client retry in %.1fs (%d chunks so far).",
                    stats.retry_after_sec,
                    stats.embedded_chunks,
                )
                break
            except Exception as exc:
                stats.error = f"{type(exc).__name__}: {exc}"
                stats.stopped_reason = "error"
                logger.error("Stopping chunk embedding run after batch failure: %s", stats.error)
                break

            now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            pos = 0
            with conn:
                for doc in group:
                    doc_vectors = vectors[pos : pos + len(doc.spans)]
                    pos += len(doc.spans)
                    current = conn.execute(
                        "SELECT title, clean_content FROM contents WHERE id = ?", (doc.content_id,)
                    ).fetchone()
                    if current is None or compute_chunk_hash(
                        title=current["title"], clean_content=current["clean_content"]
                    ) != doc.chunk_hash:
                        stats.skipped_changed_docs += 1  # edited meanwhile: the next run chunks the new text
                        continue
                    conn.execute("DELETE FROM content_chunks WHERE content_id = ?", (doc.content_id,))
                    conn.executemany(
                        """
                        INSERT INTO content_chunks (
                            content_id, chunk_index, char_start, char_end, chunk_hash,
                            model, dimensions, embedding, embedded_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (doc.content_id, idx, s, e, doc.chunk_hash, model, int(vec.size), pack_embedding(vec),
                             now_iso)
                            for idx, ((s, e), vec) in enumerate(zip(doc.spans, doc_vectors))
                        ],
                    )
                    stats.embedded_docs += 1
                    stats.embedded_chunks += len(doc.spans)

    # Documents skipped because they changed mid-run stay pending (the next run chunks their new text).
    stats.remaining_docs = max(stats.candidate_docs - stats.embedded_docs, 0)
    stats.remaining_chunks = max(stats.candidate_chunks - stats.embedded_chunks, 0) if stats.remaining_docs else 0
    stats.has_more = stats.remaining_docs > 0 and stats.stopped_reason != "error"
    return _finish()


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Print the chunk backfill plan, or with ``--execute`` embed pending chunks (paid Gemini API calls)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description=(
            "장문 문서 청크 임베딩(content_chunks) 백필. 기본은 계획(대상 문서·청크 수, 예상 API 호출 수)만 출력하고 "
            "API를 호출하지 않습니다. --execute 를 줘야 Gemini 임베딩 API를 호출합니다."
        )
    )
    parser.add_argument("--execute", action="store_true", help="실제로 Gemini 임베딩 API를 호출해 청크를 임베딩")
    parser.add_argument("--batch-size", type=int, default=50, help="API 1회당 청크 수 (1-100)")
    parser.add_argument("--max-chunks", type=int, default=None, help="이번 실행에서 임베딩할 최대 청크 수")
    parser.add_argument("--time-budget-sec", type=float, default=None, help="이 시간(초)이 지나면 배치 사이에서 멈춤")
    parser.add_argument(
        "--source-type", default="all", choices=("all", "news", "twitter", "telegram"), help="출처 유형 한정"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    if not args.execute:
        plan = plan_pending_chunks(settings, batch_size=args.batch_size, source_type=args.source_type)
        payload = {"mode": "plan (no API call)", "db_path": str(settings.db_path), **asdict(plan)}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    from app.rag.embedder import GeminiEmbedder

    stats = embed_pending_chunks(
        GeminiEmbedder(settings=settings),
        settings,
        batch_size=args.batch_size,
        max_chunks=args.max_chunks,
        source_type=args.source_type,
        time_budget_sec=args.time_budget_sec,
    )
    print(json.dumps(asdict(stats), ensure_ascii=False, indent=2))
    return 1 if stats.error else 0


if __name__ == "__main__":
    sys.exit(main())
